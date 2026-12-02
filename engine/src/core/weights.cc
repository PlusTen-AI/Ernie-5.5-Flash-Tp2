#include "core/weights.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstring>
#include <fstream>
#include <sstream>
#include <thread>

#include "core/log.h"

namespace PLUS_NS {

static std::vector<std::string> split(const std::string& s, char d) {
  std::vector<std::string> r;
  std::string x;
  std::istringstream is(s);
  while (std::getline(is, x, d)) r.push_back(x);
  if (!s.empty() && s.back() == d) r.emplace_back();
  return r;
}

size_t dtype_size(const std::string& dt) {
  if (dt == "BF16" || dt == "F16" || dt == "I16") return 2;
  if (dt == "F32" || dt == "I32" || dt == "U32") return 4;
  if (dt == "F64" || dt == "I64" || dt == "U64") return 8;
  return 1;  // U8, I8, F8_E4M3, BOOL
}

Weights::Weights(const std::string& model_dir, const std::string& table_tsv, int rank, int world)
    : dir_(model_dir), rank_(rank), world_(world) {
  if (world < 1 || rank < 0 || rank >= world) qlog::fail("weights", "rank %d of world %d", rank, world);
  std::ifstream f(table_tsv);
  if (!f) qlog::fail("weights", "no tensor table: %s", table_tsv.c_str());
  std::string line;
  std::getline(f, line);
  auto hdr = split(line, '\t');
  auto col = [&](const char* n) {
    for (size_t i = 0; i < hdr.size(); i++) if (hdr[i] == n) return int(i);
    qlog::fail("weights", "tensor table has no %s column", n);
  };
  int c_name = col("name"), c_file = col("file"), c_off = col("offset"), c_nb = col("nbytes"), c_dt = col("dtype"),
      c_sh = col("shape"), c_tp = col("tp"), c_bl = col("block"), c_pa = col("part");
  while (std::getline(f, line)) {
    auto v = split(line, '\t');
    if (v[c_tp] == "skip") continue;
    TensorInfo ti{v[c_file], v[c_dt], v[c_tp], v[c_bl], v[c_pa], std::stoull(v[c_off]), std::stoull(v[c_nb]), {}};
    if (v[c_sh] != "-") for (auto& d : split(v[c_sh], 'x')) ti.shape.push_back(std::stoll(d));
    if (ti.tp == "-") qlog::fail("weights", "tp column is empty — rebuild the table with tools/tensor_table.py");
    t_.emplace(v[c_name], std::move(ti));
  }
  for (auto& [n, ti] : t_) {
    if (fds_.count(ti.file)) continue;
    int fd = open((dir_ + "/" + ti.file).c_str(), O_RDONLY);
    if (fd < 0) qlog::fail("weights", "cannot open: %s", ti.file.c_str());
    fds_[ti.file] = fd;
  }
  drop_cache();  // start from an empty page cache for the shard files (left by earlier readers)
}

int load_threads() { return std::max(1, std::min<int>(16, std::thread::hardware_concurrency())); }

void Weights::drop_cache() const {
  for (auto& [f, fd] : fds_) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
}

Weights::~Weights() {
  for (auto& [k, fd] : fds_) close(fd);
}

const TensorInfo& Weights::info(const std::string& name) const {
  auto it = t_.find(name);
  if (it == t_.end()) qlog::fail("weights", "no such tensor: %s", name.c_str());
  return it->second;
}

std::vector<std::string> Weights::names() const {
  std::vector<std::string> v;
  v.reserve(t_.size());
  for (auto& [n, _] : t_) v.push_back(n);
  std::sort(v.begin(), v.end());
  return v;
}

namespace {
struct Field { int64_t rows; bool all; };
// heads:G:<n><r|s>,… → G and the fields
int64_t parse_heads(const std::string& name, const std::string& tp, std::vector<Field>* fl) {
  auto p = split(tp, ':');
  if (p.size() != 3) qlog::fail("weights", "%s: bad rule %s", name.c_str(), tp.c_str());
  for (auto& s : split(p[2], ',')) {
    if (s.size() < 2 || (s.back() != 'r' && s.back() != 's')) qlog::fail("weights", "%s: bad field %s", name.c_str(), s.c_str());
    fl->push_back({std::stoll(s.substr(0, s.size() - 1)), s.back() == 'r'});
  }
  return std::stoll(p[1]);
}
std::vector<int64_t> parse_rng(const std::string& name, const std::string& tp, int world) {  // world + 1 bounds
  std::vector<int64_t> b;
  for (auto& s : split(tp.substr(4), ',')) b.push_back(std::stoll(s));
  bool ok = b.size() == size_t(world) + 1;
  for (size_t i = 1; ok && i < b.size(); i++) ok = b[i - 1] <= b[i];
  if (!ok) qlog::fail("weights", "%s: bad rule %s (world %d)", name.c_str(), tp.c_str(), world);
  return b;
}
int split_dim(const std::string& tp) {  // d<k> / col / row → k, else −1
  if (tp == "col") return 0;
  if (tp == "row") return 1;
  if (tp.size() >= 2 && tp[0] == 'd' && std::isdigit(static_cast<unsigned char>(tp[1]))) return std::stoi(tp.substr(1));
  return -1;
}
std::vector<int64_t> parse_seg(const std::string& name, const std::string& tp, int world) {  // seg:n0,n1,… (each % W)
  std::vector<int64_t> n;
  for (auto& s : split(tp.substr(4), ',')) n.push_back(std::stoll(s));
  bool ok = !n.empty();
  for (auto x : n) ok = ok && x > 0 && x % world == 0;
  if (!ok) qlog::fail("weights", "%s: bad rule %s (world %d)", name.c_str(), tp.c_str(), world);
  return n;
}
bool is_csf(const std::string& tp) { return tp.rfind("csf:", 0) == 0; }

// The rules on one tensor of `shape` / `nbytes` (items of `isz` bytes): the stored tensor, or a decoded csf plane.
std::vector<Weights::Extent> rule_extents(const std::string& name, const std::string& tp,
                                          const std::vector<int64_t>& shape, uint64_t nbytes, uint64_t isz, int r, int W) {
  std::vector<Weights::Extent> e;
  if (tp == "rep") {
    e.push_back({0, nbytes, 0});
  } else if (tp.rfind("own:", 0) == 0) {
    if (std::stoi(tp.substr(4)) == r) e.push_back({0, nbytes, 0});
  } else if (int k = split_dim(tp); k >= 0) {
    if (k >= int(shape.size()) || shape[k] % W)
      qlog::fail("weights", "%s: %s on shape of rank %zu", name.c_str(), tp.c_str(), shape.size());
    uint64_t outer = 1, inner = isz;
    for (int i = 0; i < k; i++) outer *= shape[i];
    for (size_t i = k + 1; i < shape.size(); i++) inner *= shape[i];
    const uint64_t dk = shape[k], h = dk / W * inner;
    for (uint64_t o = 0; o < outer; o++) e.push_back({o * dk * inner + r * h, h, o * h});
  } else if (tp.rfind("heads:", 0) == 0) {
    std::vector<Field> fl;
    const int64_t G = parse_heads(name, tp, &fl);
    int64_t per = 0;
    for (auto& f : fl) per += f.rows;
    if (shape.size() != 2 || G * per != shape[0] || G % W)
      qlog::fail("weights", "%s: %s does not fit dim0 %lld", name.c_str(), tp.c_str(), (long long)shape[0]);
    const uint64_t rb = nbytes / shape[0];
    uint64_t dst = 0;
    int64_t foff = 0;
    for (auto& f : fl) {
      const int64_t g0 = f.all ? 0 : r * G / W, g1 = f.all ? G : (r + 1) * G / W;
      for (int64_t g = g0; g < g1; g++, dst += f.rows * rb) e.push_back({uint64_t(g * per + foff) * rb, f.rows * rb, dst});
      foff += f.rows;
    }
  } else if (tp.rfind("rng:", 0) == 0) {
    auto b = parse_rng(name, tp, W);
    if (shape.empty() || b[W] != shape[0]) qlog::fail("weights", "%s: %s ≠ dim0", name.c_str(), tp.c_str());
    const uint64_t rb = nbytes / shape[0];
    e.push_back({uint64_t(b[r]) * rb, uint64_t(b[r + 1] - b[r]) * rb, 0});
  } else if (tp.rfind("seg:", 0) == 0) {
    const auto n = parse_seg(name, tp, W);
    int64_t sum = 0;
    for (auto x : n) sum += x;
    if (shape.empty() || sum != shape[0])
      qlog::fail("weights", "%s: %s ≠ dim0 (sum %lld)", name.c_str(), tp.c_str(), (long long)sum);
    const uint64_t rb = nbytes / shape[0];
    uint64_t dst = 0;
    int64_t base = 0;
    for (auto x : n) {
      const int64_t h = x / W;
      e.push_back({uint64_t(base + r * h) * rb, uint64_t(h) * rb, dst});
      dst += uint64_t(h) * rb;
      base += x;
    }
  } else {
    qlog::fail("weights", "%s: unknown tp rule %s", name.c_str(), tp.c_str());
  }
  return e;
}

std::vector<int64_t> rule_shape(const std::string& name, const std::string& tp, std::vector<int64_t> s, int r, int W) {
  if (tp.rfind("own:", 0) == 0) {
    if (std::stoi(tp.substr(4)) != r) s.assign(1, 0);
  } else if (int k = split_dim(tp); k >= 0) {
    s[k] /= W;
  } else if (tp.rfind("heads:", 0) == 0) {
    std::vector<Field> fl;
    const int64_t G = parse_heads(name, tp, &fl);
    int64_t rows = 0;
    for (auto& f : fl) rows += f.rows * (f.all ? G : G / W);
    s[0] = rows;
  } else if (tp.rfind("rng:", 0) == 0) {
    auto b = parse_rng(name, tp, W);
    s[0] = b[r + 1] - b[r];
  } else if (tp.rfind("seg:", 0) == 0) {
    int64_t rows = 0;
    for (auto x : parse_seg(name, tp, W)) rows += x / W;
    s[0] = rows;
  }
  return s;
}

// csf: fixed u8 [G, 16 + 8C] (per row group: 16 base bytes, then 16 rows × C/2 bytes of 4-bit deltas, even column in
// the low nibble; scale = base + delta as a plain byte add on the E4M3 bit patterns) + exceptions u32 [E]
// ((byte << 24) | flat index, written over the plane) → E4M3 bytes [16G, C]
std::vector<uint8_t> csf_expand(const std::string& name, const uint8_t* fixed, int64_t groups, int64_t width,
                                const uint32_t* exc, int64_t n_exc) {
  const int64_t rows = 16 * groups, cols = (width - 16) / 8, half = cols / 2;
  std::vector<uint8_t> out(rows * cols);
  for (int64_t g = 0; g < groups; g++) {
    const uint8_t* fg = fixed + g * width;
    for (int i = 0; i < 16; i++) {
      const uint8_t base = fg[i];
      const uint8_t* p = fg + 16 + i * half;
      uint8_t* o = out.data() + (16 * g + i) * cols;
      for (int64_t j = 0; j < half; j++) {
        o[2 * j] = uint8_t(base + (p[j] & 15));
        o[2 * j + 1] = uint8_t(base + (p[j] >> 4));
      }
    }
  }
  for (int64_t e = 0; e < n_exc; e++) {
    const uint32_t at = exc[e] & 0xFFFFFF;
    if (at >= out.size()) qlog::fail("weights", "%s: csf exception at %u ≥ %zu", name.c_str(), at, out.size());
    out[at] = uint8_t(exc[e] >> 24);
  }
  return out;
}
std::string csf_pre(const std::string& name) { return name.substr(0, name.rfind('.')); }  // <x> of <x>.nvfp4_csf_*
}  // namespace

std::vector<int64_t> Weights::csf_dims(const std::string& name) const {
  const auto& fi = info(csf_pre(name) + ".nvfp4_csf_fixed");
  if (fi.shape.size() != 2 || fi.shape[1] < 16 || (fi.shape[1] - 16) % 16)
    qlog::fail("weights", "%s: not a csf fixed plane [G, 16 + 8C]", name.c_str());
  return {16 * fi.shape[0], (fi.shape[1] - 16) / 8};
}

std::vector<uint8_t> Weights::csf_plane(const std::string& name, uint64_t* read) const {
  const std::string pre = csf_pre(name);
  const auto d = csf_dims(name);
  const auto& fi = info(pre + ".nvfp4_csf_fixed");
  auto fx = raw(pre + ".nvfp4_csf_fixed");
  auto ex = raw(pre + ".nvfp4_csf_exceptions");
  if (read) *read += fx.size() + ex.size();
  auto dec = csf_expand(name, fx.data(), fi.shape[0], fi.shape[1], reinterpret_cast<const uint32_t*>(ex.data()),
                        int64_t(ex.size() / 4));
  if (int64_t(dec.size()) != d[0] * d[1]) qlog::fail("weights", "%s: csf plane size", name.c_str());
  return dec;
}

std::vector<Weights::Extent> Weights::extents(const std::string& name) const {
  const auto& ti = info(name);
  if (is_csf(ti.tp)) {
    const auto d = csf_dims(name);
    return rule_extents(name, ti.tp.substr(4), d, uint64_t(d[0] * d[1]), 1, rank_, world_);
  }
  return rule_extents(name, ti.tp, ti.shape, ti.nbytes, dtype_size(ti.dtype), rank_, world_);
}

std::vector<int64_t> Weights::local_shape(const std::string& name) const {
  const auto& ti = info(name);
  if (is_csf(ti.tp)) return rule_shape(name, ti.tp.substr(4), csf_dims(name), rank_, world_);
  return rule_shape(name, ti.tp, ti.shape, rank_, world_);
}

uint64_t Weights::local_bytes(const std::string& name) const {
  uint64_t n = 0;
  for (auto& x : extents(name)) n += x.len;
  return n;
}

int64_t Weights::row_base(const std::string& name) const {
  const auto& ti = info(name);
  return ti.tp.rfind("rng:", 0) == 0 ? parse_rng(name, ti.tp, world_)[rank_] : 0;
}

// ---- reading ------------------------------------------------------------------------------------------------------
// A unit is one pread of a file span: straight into the destination (`direct`), or into a thread-local buffer and
// then scattered (several small extents of a strided slice whose gaps are small: one read instead of many tiny ones).
namespace {
constexpr uint64_t kPiece = uint64_t(8) << 20;  // largest single pread
constexpr uint64_t kSmall = uint64_t(1) << 20;  // extents below this are grouped into spans
constexpr uint64_t kGap = uint64_t(64) << 10;   // largest hole read through inside a span (readahead reads it anyway)
struct Unit {
  int fd;
  uint64_t off, len;  // absolute file span
  uint8_t* direct;    // destination of the whole span, or null
  uint8_t* base;      // slice destination (scatter; csf: the job's dst)
  std::vector<Weights::Extent> ex;  // scatter: src relative to the span start, dst relative to base
  const std::string* csf = nullptr;  // a csf job: its tensor name (the pair read whole and decoded, then split)
};
void pread_full(int fd, uint8_t* dst, uint64_t len, uint64_t off, const std::string& file) {
  for (uint64_t done = 0; done < len;) {
    ssize_t r = pread(fd, dst + done, len - done, off + done);
    if (r <= 0) qlog::fail("weights", "read failed: %s @%llu", file.c_str(), (unsigned long long)(off + done));
    done += r;
  }
}
}  // namespace

uint64_t Weights::read_many(const std::vector<Job>& jobs) const {
  std::vector<Unit> units;
  std::vector<const std::string*> ufile;
  for (auto& j : jobs) {
    const auto& ti = info(j.name);
    if (is_csf(ti.tp)) {
      units.push_back({-1, 0, 0, nullptr, static_cast<uint8_t*>(j.dst), {}, &j.name});
      ufile.push_back(&ti.file);
      continue;
    }
    const int fd = fds_.at(ti.file);
    auto ex = extents(j.name);
    std::sort(ex.begin(), ex.end(), [](auto& a, auto& b) { return a.src < b.src; });
    uint8_t* dst = static_cast<uint8_t*>(j.dst);
    for (size_t i = 0; i < ex.size();) {
      if (ex[i].len >= kSmall) {  // big extent: direct pieces
        for (uint64_t a = 0; a < ex[i].len; a += kPiece) {
          const uint64_t n = std::min(kPiece, ex[i].len - a);
          units.push_back({fd, ti.offset + ex[i].src + a, n, dst + ex[i].dst + a, nullptr, {}});
          ufile.push_back(&ti.file);
        }
        i++;
        continue;
      }
      size_t k = i + 1;  // group small extents while the span stays ≤ kPiece and the holes small
      while (k < ex.size() && ex[k].len < kSmall && ex[k].src >= ex[k - 1].src + ex[k - 1].len &&
             ex[k].src - (ex[k - 1].src + ex[k - 1].len) <= kGap && ex[k].src + ex[k].len - ex[i].src <= kPiece)
        k++;
      const uint64_t s0 = ex[i].src, s1 = ex[k - 1].src + ex[k - 1].len;
      if (k == i + 1) {
        units.push_back({fd, ti.offset + s0, s1 - s0, dst + ex[i].dst, nullptr, {}});
      } else {
        Unit u{fd, ti.offset + s0, s1 - s0, nullptr, dst, {}};
        for (size_t m = i; m < k; m++) u.ex.push_back({ex[m].src - s0, ex[m].len, ex[m].dst});
        units.push_back(std::move(u));
      }
      ufile.push_back(&ti.file);
      i = k;
    }
  }
  std::atomic<size_t> next{0};
  std::atomic<uint64_t> bytes{0};
  auto work = [&] {
    std::vector<uint8_t> buf;
    for (size_t i; (i = next.fetch_add(1)) < units.size();) {
      const Unit& u = units[i];
      if (u.csf) {
        uint64_t n = 0;
        const auto dec = csf_plane(*u.csf, &n);
        for (auto& x : extents(*u.csf)) std::memcpy(u.base + x.dst, dec.data() + x.src, x.len);
        bytes += n;
        continue;
      }
      if (u.direct) {
        pread_full(u.fd, u.direct, u.len, u.off, *ufile[i]);
      } else {
        buf.resize(u.len);
        pread_full(u.fd, buf.data(), u.len, u.off, *ufile[i]);
        for (auto& x : u.ex) std::memcpy(u.base + x.dst, buf.data() + x.src, x.len);
      }
      // drop what was just read from the page cache (no root needed): on GB10 the GPU driver allocates from free
      // pages, and tens of GB of cached shard pages can stall cudaMalloc
      posix_fadvise(u.fd, u.off, u.len, POSIX_FADV_DONTNEED);
      bytes += u.len;
    }
  };
  const int nt = int(std::min<size_t>(load_threads(), units.size()));
  if (nt < 2) {
    work();
  } else {
    std::vector<std::thread> th;
    for (int i = 0; i < nt; i++) th.emplace_back(work);
    for (auto& x : th) x.join();
  }
  return bytes;
}

void Weights::read(const std::string& name, void* dst) const { read_many({{name, dst}}); }

std::vector<uint8_t> Weights::raw(const std::string& name) const {
  const auto& ti = info(name);
  std::vector<uint8_t> b(ti.nbytes);
  const int fd = fds_.at(ti.file);
  pread_full(fd, b.data(), ti.nbytes, ti.offset, ti.file);
  posix_fadvise(fd, ti.offset, ti.nbytes, POSIX_FADV_DONTNEED);
  return b;
}

std::vector<uint8_t> Weights::slice(const std::string& name, std::vector<int64_t>* shape_out) const {
  std::vector<uint8_t> out(local_bytes(name));
  if (!out.empty()) read(name, out.data());
  if (shape_out) *shape_out = local_shape(name);
  return out;
}

}  // namespace PLUS_NS

#include "core/weights.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <malloc.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/sendfile.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>

#include "core/log.h"
#include "core/names.h"

namespace PLUS_NS {

// ---- spans over the link (cluster.weights_on "head" / "worker": one node of the pair holds the checkpoint) ---------
// The rank with the files serves (file, offset, length) spans of its tables' files over TCP on its CX7 address
// (XX_WEIGHTS_SERVE=ip:port, from its first Weights until the process ends); the rank without them reads every span
// there (XX_WEIGHTS_FROM=ip:port) instead of from a local file — the same bytes, the same extents, the same layout, so
// what lands in memory does not change. A request: SpanReq + the file's path as the engine sees it (both ranks mount the
// checkpoint at the same container path); the answer: SpanResp + its bytes (sendfile).
// Loading time: both ranks load layer by layer at about the same pace, and much of what one reads the other reads too
// (strided slices are read through their gaps, replicated tensors whole), so on the node with the files a span's pages
// stay cached while the next kWindow bytes are read there (its own loading and what it sends), then leave, oldest
// first — the second read comes from memory and its disk is read about once. Only loading uses any of this: 1 s after
// the last read the server drops the files' pages and 2 s after it the reader closes its connections (the server's
// threads for them end); what stays waits in accept / on a condition with no timeout (no CPU, nothing on the step path).
namespace {
constexpr uint32_t kSpanMagic = 0x31505350u;  // "PSP1"
struct SpanReq { uint32_t magic, path_len; uint64_t off, len; };
struct SpanResp { uint32_t magic; int32_t err; uint64_t len; };
enum : int32_t { kSpanOk = 0, kSpanUnknown = 1, kSpanOpen = 2, kSpanRange = 3 };
constexpr uint64_t kWindow = uint64_t(16) << 30;  // bytes a span's pages stay cached for on the node with the files

bool send_all(int s, const void* p, size_t n) {
  const char* c = static_cast<const char*>(p);
  while (n) {
    const ssize_t r = ::send(s, c, n, MSG_NOSIGNAL);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    c += r, n -= size_t(r);
  }
  return true;
}
bool recv_all(int s, void* p, size_t n) {
  char* c = static_cast<char*>(p);
  while (n) {
    const ssize_t r = ::recv(s, c, n, 0);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    c += r, n -= size_t(r);
  }
  return true;
}
sockaddr_in span_addr(const std::string& hp, const char* var) {
  sockaddr_in a{};
  a.sin_family = AF_INET;
  const size_t c = hp.rfind(':');
  int port = 0;
  try {
    port = c == std::string::npos ? 0 : std::stoi(hp.substr(c + 1));
  } catch (...) {
  }
  if (port <= 0 || port > 65535 || inet_pton(AF_INET, hp.substr(0, c).c_str(), &a.sin_addr) != 1)
    qlog::fail("weights", "%s=%s: not ip:port", var, hp.c_str());
  a.sin_port = htons(uint16_t(port));
  return a;
}

class SpanServer {
 public:
  static SpanServer* running() { return inst(); }  // this process's server (null: this node is not the one serving)
  static SpanServer& at(const std::string& addr) {  // started by the first call; never destroyed (threads to the end)
    static std::mutex m;
    std::lock_guard<std::mutex> g(m);
    if (!inst()) inst() = new SpanServer(addr);
    return *inst();
  }
  void add(const std::string& dir, const std::vector<std::string>& files) {  // a Weights' files become readable
    std::lock_guard<std::mutex> g(mu_);
    for (auto& f : files) files_.emplace(dir + "/" + f, -1);
    cv_.notify_all();
  }
  // A span this rank's loading just read from `path`: its pages stay in the window (the other rank may read them too).
  void keep(const std::string& path, uint64_t off, uint64_t len) {
    std::vector<Span> out;
    {
      std::lock_guard<std::mutex> g(mu_);
      int& f = files_[path];
      if (f < 0) f = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
      if (f >= 0) out = keep_locked(f, off, len);
    }
    drop(out);
  }
  void drop_all() {  // every file's pages out of the page cache, the window emptied
    std::lock_guard<std::mutex> g(mu_);
    drop_locked();
  }

 private:
  static SpanServer*& inst() {
    static SpanServer* s = nullptr;
    return s;
  }
  explicit SpanServer(const std::string& addr) {
    const sockaddr_in a = span_addr(addr, PLUS_ENV("WEIGHTS_SERVE"));
    const int ls = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    const int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (ls < 0 || ::bind(ls, reinterpret_cast<const sockaddr*>(&a), sizeof a) || ::listen(ls, 64))
      qlog::fail("weights", "cannot listen on %s for the other rank's reads: %s (cluster.weights_port in use?)",
                 addr.c_str(), std::strerror(errno));
    qlog::info("weights", "checkpoint here · the other rank reads its part from %s (cluster.weights_on)", addr.c_str());
    // 1 s after the last read here (its own loading or a span sent): the files' pages dropped whole (the window and the
    // readahead past the spans); then it waits for the next read with no timeout (no CPU)
    std::thread([this] {
      std::unique_lock<std::mutex> g(mu_);
      for (;;) {
        cv_.wait(g, [&] { return reads_ != dropped_; });
        const uint64_t n = reads_;
        if (cv_.wait_for(g, std::chrono::seconds(1), [&] { return reads_ != n; })) continue;
        drop_locked();
        dropped_ = n;
      }
    }).detach();
    std::thread([this, ls] {
      for (;;) {
        const int c = ::accept4(ls, nullptr, nullptr, SOCK_CLOEXEC);
        if (c >= 0) {
          std::thread([this, c] { serve(c); }).detach();
        } else if (errno != EINTR && errno != ECONNABORTED) {
          return;
        }
      }
    }).detach();
  }
  struct Span { int fd; uint64_t off, len; };
  // the span into the window; → the spans that leave it (their pages dropped by the caller, outside the lock)
  std::vector<Span> keep_locked(int fd, uint64_t off, uint64_t len) {
    std::vector<Span> out;
    win_.push_back({fd, off, len});
    win_bytes_ += len;
    while (win_bytes_ > kWindow) {
      out.push_back(win_.front());
      win_bytes_ -= win_.front().len;
      win_.pop_front();
    }
    reads_++;
    cv_.notify_all();
    return out;
  }
  static void drop(const std::vector<Span>& v) {
    for (auto& w : v) posix_fadvise(w.fd, off_t(w.off), off_t(w.len), POSIX_FADV_DONTNEED);
  }
  void drop_locked() {
    for (auto& [p, fd] : files_)
      if (fd >= 0) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    win_.clear();
    win_bytes_ = 0;
  }
  // The file's descriptor and size; a path not (yet) in a table here waits for it a while (the other rank may get
  // ahead of this one's loading), then kSpanUnknown.
  int32_t open_file(const std::string& path, int* fd, uint64_t* size) {
    std::unique_lock<std::mutex> g(mu_);
    if (!cv_.wait_for(g, std::chrono::minutes(30), [&] { return files_.count(path) != 0; })) return kSpanUnknown;
    int& f = files_[path];
    if (f < 0) f = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    struct stat st{};
    if (f < 0 || fstat(f, &st)) return kSpanOpen;
    *fd = f, *size = uint64_t(st.st_size);
    return kSpanOk;
  }
  void serve(int c) {
    const int one = 1;
    setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    std::string path;
    for (SpanReq q; recv_all(c, &q, sizeof q);) {
      if (q.magic != kSpanMagic || q.path_len == 0 || q.path_len > 4096) break;
      path.resize(q.path_len);
      if (!recv_all(c, path.data(), q.path_len)) break;
      int fd = -1;
      uint64_t size = 0, len = q.len;
      int32_t err = open_file(path, &fd, &size);
      if (!err && (q.off > size || len > size - q.off)) err = kSpanRange;
      const SpanResp r{kSpanMagic, err, err ? 0 : len};
      if (!send_all(c, &r, sizeof r)) break;
      if (err) continue;
      off_t o = off_t(q.off);
      for (uint64_t left = len; left;) {
        const ssize_t s = ::sendfile(c, fd, &o, size_t(std::min<uint64_t>(left, uint64_t(1) << 30)));
        if (s < 0 && errno == EINTR) continue;
        if (s <= 0) goto done;  // (the reader sees the span cut short and stops)
        left -= uint64_t(s);
      }
      std::vector<Span> out;
      {
        std::lock_guard<std::mutex> g(mu_);
        out = keep_locked(fd, q.off, len);
      }
      drop(out);
    }
  done:
    ::close(c);
  }
  std::mutex mu_;
  std::condition_variable cv_;
  std::unordered_map<std::string, int> files_;  // readable path → descriptor (−1 until the first read)
  std::deque<Span> win_;                        // spans read here whose pages stay cached, oldest first
  uint64_t win_bytes_ = 0;
  uint64_t reads_ = 0, dropped_ = 0;  // spans read here or sent; the count at the last whole-file drop
};

class SpanClient {
 public:
  static SpanClient& at(const std::string& addr) {
    static SpanClient* s = new SpanClient(addr);
    return *s;
  }
  void fetch(const std::string& path, uint64_t off, uint64_t len, uint8_t* dst) {
    const int c = get();
    const SpanReq q{kSpanMagic, uint32_t(path.size()), off, len};
    SpanResp r{};
    if (!send_all(c, &q, sizeof q) || !send_all(c, path.data(), path.size()) || !recv_all(c, &r, sizeof r) ||
        r.magic != kSpanMagic)
      qlog::fail("weights", "%s: the read from %s broke off (the other rank stopped?)", path.c_str(), addr_.c_str());
    if (r.err || r.len != len)
      qlog::fail("weights", "%s @%llu+%llu on %s: %s", path.c_str(), (unsigned long long)off, (unsigned long long)len,
                 addr_.c_str(),
                 r.err == kSpanUnknown ? "not in a tensor table there (the same checkpoint and table on both?)"
                 : r.err == kSpanOpen  ? "cannot open it there"
                                       : "beyond the file there (another checkpoint at that path?)");
    if (!recv_all(c, dst, len))
      qlog::fail("weights", "%s: the read from %s broke off (the other rank stopped?)", path.c_str(), addr_.c_str());
    {
      std::lock_guard<std::mutex> g(mu_);
      idle_.push_back(c);
      used_++;
    }
    cv_.notify_all();
  }

 private:
  explicit SpanClient(const std::string& addr) : addr_(addr), sa_(span_addr(addr, PLUS_ENV("WEIGHTS_FROM"))) {
    // 2 s after the last read: the connections closed (the other side's threads end with them); a later read
    // connects again. Then it waits for the next read with no timeout (no CPU)
    std::thread([this] {
      std::unique_lock<std::mutex> g(mu_);
      for (;;) {
        cv_.wait(g, [&] { return used_ != closed_at_; });
        const uint64_t n = used_;
        if (cv_.wait_for(g, std::chrono::seconds(2), [&] { return used_ != n; })) continue;
        for (int c : idle_) ::close(c);
        idle_.clear();
        closed_at_ = n;
      }
    }).detach();
  }
  int get() {  // an idle connection, else a new one (one per loading thread)
    {
      std::lock_guard<std::mutex> g(mu_);
      if (!idle_.empty()) {
        const int c = idle_.back();
        idle_.pop_back();
        return c;
      }
    }
    // the first connection waits for the other rank (it may still be building the engine); later ones briefly
    const auto t0 = std::chrono::steady_clock::now();
    auto said = t0;
    for (;;) {
      const int c = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
      if (c >= 0 && ::connect(c, reinterpret_cast<const sockaddr*>(&sa_), sizeof sa_) == 0) {
        const int one = 1;
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        if (!reached_.exchange(true))
          qlog::info("weights", "no checkpoint here · reading this rank's part from %s (cluster.weights_on)", addr_.c_str());
        return c;
      }
      const int e = errno;
      if (c >= 0) ::close(c);
      const auto now = std::chrono::steady_clock::now();
      if (now - t0 > (reached_ ? std::chrono::seconds(20) : std::chrono::seconds(1800)))
        qlog::fail("weights", "cannot reach %s for the checkpoint: %s", addr_.c_str(), std::strerror(e));
      if (!reached_ && now - said > std::chrono::seconds(60)) {
        said = now;
        qlog::info("weights", "waiting for the rank with the checkpoint at %s", addr_.c_str());
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
  }
  const std::string addr_;
  const sockaddr_in sa_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::vector<int> idle_;
  uint64_t used_ = 0, closed_at_ = 0;  // reads done; the count when the idle connections were last closed
  std::atomic<bool> reached_{false};
};
const char* link_from() {
  const char* e = std::getenv(PLUS_ENV("WEIGHTS_FROM"));
  return e && *e ? e : nullptr;
}
}  // namespace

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
  std::vector<std::string> skipped;  // files of rows the loader skips (served too: e.g. a tower the server reads itself)
  while (std::getline(f, line)) {
    auto v = split(line, '\t');
    if (v[c_tp] == "skip") {
      skipped.push_back(v[c_file]);
      continue;
    }
    TensorInfo ti{v[c_file], v[c_dt], v[c_tp], v[c_bl], v[c_pa], std::stoull(v[c_off]), std::stoull(v[c_nb]), {}};
    if (v[c_sh] != "-") for (auto& d : split(v[c_sh], 'x')) ti.shape.push_back(std::stoll(d));
    if (ti.tp == "-") qlog::fail("weights", "tp column is empty — rebuild the table with tools/tensor_table.py");
    t_.emplace(v[c_name], std::move(ti));
  }
  if (const char* e = link_from()) {  // no checkpoint here: spans over the link
    from_ = e;
    return;
  }
  for (auto& [n, ti] : t_) {
    if (fds_.count(ti.file)) continue;
    int fd = open((dir_ + "/" + ti.file).c_str(), O_RDONLY);
    if (fd < 0) qlog::fail("weights", "cannot open: %s", ti.file.c_str());
    fds_[ti.file] = fd;
  }
  if (const char* e = std::getenv(PLUS_ENV("WEIGHTS_SERVE")); e && *e) {  // and the other rank reads from here
    std::vector<std::string> files = skipped;
    for (auto& [f, fd] : fds_) files.push_back(f);
    SpanServer::at(e).add(dir_, files);
  }
  drop_cache();  // start from an empty page cache for the shard files (left by earlier readers)
}

int load_threads() { return std::max(1, std::min<int>(16, std::thread::hardware_concurrency())); }

void Weights::drop_cache() const {
  for (auto& [f, fd] : fds_) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
  if (SpanServer* sv = SpanServer::running()) sv->drop_all();  // (and the pages kept for the other rank)
}

Weights::~Weights() {
  for (auto& [k, fd] : fds_) close(fd);
}

void weights_done(std::unique_ptr<Weights>& w) {
  if (w) w->drop_cache();
  w.reset();
  malloc_trim(0);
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
// seg:… → 0 (dim 0), seg<k>:… → k (k ≥ 1), else −1
int seg_dim(const std::string& tp) {
  if (tp.rfind("seg", 0) != 0) return -1;
  const size_t c = tp.find(':');
  if (c == 3) return 0;
  if (c == std::string::npos || c > 5) return -1;
  for (size_t i = 3; i < c; i++)
    if (!std::isdigit(static_cast<unsigned char>(tp[i]))) return -1;
  return std::stoi(tp.substr(3, c - 3));
}
// seg:n0,n1,… / seg<k>:n0,n1,… (each % W)
std::vector<int64_t> parse_seg(const std::string& name, const std::string& tp, int world) {
  std::vector<int64_t> n;
  for (auto& s : split(tp.substr(tp.find(':') + 1), ',')) n.push_back(std::stoll(s));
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
  } else if (int k = seg_dim(tp); k > 0) {  // seg<k>: the same along dim k, for every index of the dims before it
    const auto n = parse_seg(name, tp, W);
    int64_t sum = 0;
    for (auto x : n) sum += x;
    if (k >= int(shape.size()) || sum != shape[k])
      qlog::fail("weights", "%s: %s ≠ dim%d (sum %lld)", name.c_str(), tp.c_str(), k, (long long)sum);
    uint64_t outer = 1, inner = isz;
    for (int i = 0; i < k; i++) outer *= shape[i];
    for (size_t i = k + 1; i < shape.size(); i++) inner *= shape[i];
    const uint64_t dk = shape[k];
    uint64_t dst = 0;
    for (uint64_t o = 0; o < outer; o++) {
      int64_t base = 0;
      for (auto x : n) {
        const uint64_t h = uint64_t(x / W);
        e.push_back({(o * dk + base + r * h) * inner, h * inner, dst});
        dst += h * inner;
        base += x;
      }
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
  } else if (int k = seg_dim(tp); k > 0 && k < int(s.size())) {
    int64_t n = 0;
    for (auto x : parse_seg(name, tp, W)) n += x / W;
    s[k] = n;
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

void Weights::span(const std::string& file, uint8_t* dst, uint64_t len, uint64_t off) const {
  if (!from_.empty()) return SpanClient::at(from_).fetch(dir_ + "/" + file, off, len, dst);
  const int fd = fds_.at(file);
  pread_full(fd, dst, len, off, file);
  // drop what was just read from the page cache (no root needed: tens of GB of cached shard pages crowd the memory the
  // engine allocates next) — on the node serving the other rank a while later, its window (that rank reads it too)
  if (SpanServer* sv = SpanServer::running()) sv->keep(dir_ + "/" + file, off, len);
  else posix_fadvise(fd, off, len, POSIX_FADV_DONTNEED);
}

uint64_t Weights::read_many(const std::vector<Job>& jobs) const {
  std::vector<Unit> units;
  std::vector<const std::string*> ufile;
  for (auto& j : jobs) {
    const auto& ti = info(j.name);
    if (is_csf(ti.tp)) {
      units.push_back({0, 0, nullptr, static_cast<uint8_t*>(j.dst), {}, &j.name});
      ufile.push_back(&ti.file);
      continue;
    }
    auto ex = extents(j.name);
    std::sort(ex.begin(), ex.end(), [](auto& a, auto& b) { return a.src < b.src; });
    uint8_t* dst = static_cast<uint8_t*>(j.dst);
    for (size_t i = 0; i < ex.size();) {
      if (ex[i].len >= kSmall) {  // big extent: direct pieces
        for (uint64_t a = 0; a < ex[i].len; a += kPiece) {
          const uint64_t n = std::min(kPiece, ex[i].len - a);
          units.push_back({ti.offset + ex[i].src + a, n, dst + ex[i].dst + a, nullptr, {}});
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
        units.push_back({ti.offset + s0, s1 - s0, dst + ex[i].dst, nullptr, {}});
      } else {
        Unit u{ti.offset + s0, s1 - s0, nullptr, dst, {}};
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
        span(*ufile[i], u.direct, u.len, u.off);
      } else {
        buf.resize(u.len);
        span(*ufile[i], buf.data(), u.len, u.off);
        for (auto& x : u.ex) std::memcpy(u.base + x.dst, buf.data() + x.src, x.len);
      }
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
  span(ti.file, b.data(), ti.nbytes, ti.offset);
  return b;
}

std::vector<uint8_t> Weights::slice(const std::string& name, std::vector<int64_t>* shape_out) const {
  std::vector<uint8_t> out(local_bytes(name));
  if (!out.empty()) read(name, out.data());
  if (shape_out) *shape_out = local_shape(name);
  return out;
}

bool weights_from_link() { return link_from() != nullptr; }

void weights_read(const std::string& path, void* dst, uint64_t len, uint64_t off) {
  if (const char* e = link_from()) return SpanClient::at(e).fetch(path, off, len, static_cast<uint8_t*>(dst));
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) qlog::fail("weights", "cannot open: %s", path.c_str());
  pread_full(fd, static_cast<uint8_t*>(dst), len, off, path);
  ::close(fd);
}

}  // namespace PLUS_NS

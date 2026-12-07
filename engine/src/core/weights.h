// weights.h — tensor table (tools/tensor_table.py writes it) + this rank's slice of each tensor, read into host-visible
// memory. Placement rules (the table's `tp` column, TP = world W (2 unless the engine passes more), rank r):
//   rep             every rank holds the whole tensor
//   own:k           only rank k holds it (the others get 0 bytes)
//   d<k>            dim k split in W: rank r keeps index range [r·n/W, (r+1)·n/W) of dim k (all other dims whole);
//                   col = d0, row = d1 (plain [out, in] weights). MODEL: a multi-tensor format's parts say here which dim
//                   each split cuts (tools/tensor_table.py format_tp writes them).
//   heads:G:<n><r|s>,…   dim0 = G groups (heads) × the fields' rows, group-major; each field kept for every group (r)
//                   or for this rank's 1/W of the groups (s). Output field-major: field 0 of each kept group, then
//                   field 1 … (e.g. heads:32:192r,256s, W 2 → field 0 of all 32 groups, then field 1 of this rank's 16)
//   rng:b0,…,bW     dim0 rows [b_r, b_r+1) on rank r (W + 1 bounds; e.g. a table whose rows split by heads)
//   seg:n0,n1,…     dim0 = segments of n0, n1, … rows in this order (Σ = dim0), each split as d0 (rank r keeps rows
//                   [r·n/W, (r+1)·n/W) of each); output segment by segment (e.g. a fused [q | k | v] projection)
//   seg<k>:n0,n1,…  the same along dim k ≥ 1, for every index of the dims before it (all dims after it whole); e.g.
//                   seg1:512,64,64 = an EXL3 trellis [in/16, out/16, w] whose output tiles are [q | k | v]
//   csf:<rule>      an NVFP4 block-scale plane in the "csf" encoding (weight_scale_encoding "csf": <x>.nvfp4_csf_fixed
//                   u8 [N/16, 16 + 8C] — per 16 rows 16 base bytes, then a 4-bit delta per scale — and
//                   <x>.nvfp4_csf_exceptions u32 [E] — (byte << 24) | flat index, overriding), decoded at load to the
//                   plain E4M3 scales [N, C]; <rule> (any rule above) splits the decoded plane. Both tensors' rows carry
//                   the rule; either name reads the decoded plane (local_shape / extents / slice are the decoded one's).
//   skip            not in the table for the loader
// Where the bytes come from: this node's files (the checkpoint folder), or — XX_WEIGHTS_FROM=ip:port, set by the
// launcher when cluster.weights_on puts the checkpoint on the other node only — that node's (its engine serves the spans
// of its tables' files there, XX_WEIGHTS_SERVE; weights.cc). Every read below is the same either way.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace PLUS_NS {

struct TensorInfo {
  std::string file, dtype, tp, block, part;
  uint64_t offset = 0, nbytes = 0;
  std::vector<int64_t> shape;
};

class Weights {
 public:
  Weights(const std::string& model_dir, const std::string& table_tsv, int rank, int world = 2);
  ~Weights();
  bool has(const std::string& name) const { return t_.count(name) != 0; }
  const TensorInfo& info(const std::string& name) const;
  // This rank's local shape and byte count of `name` (no read).
  std::vector<int64_t> local_shape(const std::string& name) const;
  uint64_t local_bytes(const std::string& name) const;
  // First dim0 row of this rank's slice in the whole tensor (rng: a or b; 0 for every other rule).
  int64_t row_base(const std::string& name) const;
  // Read this rank's bytes of `name` (row-major, local_bytes() of them) into dst — any memory the CPU can write
  // (pageable, cudaMallocHost, managed). Thread-safe.
  void read(const std::string& name, void* dst) const;
  // The way to load many tensors: all slices at once on load_threads() threads, in pieces ≤ 8 MiB (small tensors in
  // parallel, big ones split). Returns the bytes read from the files (≥ the bytes kept: strided slices read their span).
  struct Job { std::string name; void* dst; };
  uint64_t read_many(const std::vector<Job>& jobs) const;
  // This rank's bytes of `name` (row-major; csf: of the decoded plane). `shape` gets the local shape.
  std::vector<uint8_t> slice(const std::string& name, std::vector<int64_t>* shape = nullptr) const;
  // Whole tensor as stored (no split, no decode).
  std::vector<uint8_t> raw(const std::string& name) const;
  int rank() const { return rank_; }
  int world() const { return world_; }
  void drop_cache() const;  // posix_fadvise(DONTNEED) on every shard file (no root): GB10's driver wants free pages
  size_t count() const { return t_.size(); }
  std::vector<std::string> names() const;

  // One contiguous piece of a slice: `len` bytes at `src` (offset in the tensor; csf: in the decoded plane) → `dst`
  // (offset in the slice).
  struct Extent { uint64_t src, len, dst; };
  std::vector<Extent> extents(const std::string& name) const;

 private:
  // csf: the decoded E4M3 plane [16G, C] of `name`'s pair (row-major; `read` += the bytes read from the files) and its dims
  std::vector<uint8_t> csf_plane(const std::string& name, uint64_t* read = nullptr) const;
  std::vector<int64_t> csf_dims(const std::string& name) const;
  // len bytes of `file` at off → dst: pread from this node (then out of the page cache), or over the link (from_)
  void span(const std::string& file, uint8_t* dst, uint64_t len, uint64_t off) const;
  std::string dir_;
  int rank_, world_ = 2;
  std::unordered_map<std::string, TensorInfo> t_;
  std::unordered_map<std::string, int> fds_;  // (empty when from_ is set)
  std::string from_;                          // XX_WEIGHTS_FROM: the node with the checkpoint, ip:port
};

// The load's end (after the last read): the shard files' readahead pages dropped (drop_cache), the files closed and the
// table freed (w is null after), and the loaders' freed host buffers (per-thread malloc arenas) given back to the
// system (malloc_trim) — GB10: device allocations come out of the same memory.
void weights_done(std::unique_ptr<Weights>& w);

// Threads for loading (reads, host-side layout): the CPU's, at most 16. One stream reads NVMe at ~1.5 GB/s, 16 at ~5.
int load_threads();

// A checkpoint file an engine reads itself instead of through a table (e.g. HY4's Engram rows): true when this node
// has no checkpoint (XX_WEIGHTS_FROM, cluster.weights_on), and then weights_read gets len bytes at off of `path` (the
// checkpoint folder + the file's name, as the engine sees it) from the node with the files. Thread-safe.
bool weights_from_link();
void weights_read(const std::string& path, void* dst, uint64_t len, uint64_t off);

size_t dtype_size(const std::string& dt);

}  // namespace PLUS_NS

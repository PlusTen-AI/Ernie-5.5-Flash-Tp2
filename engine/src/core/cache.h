// cache.h — the sequence caches by kind, on top of kv_pool (P125) — what every engine wrote by hand for its own caches
// (kv_ensure / kv_need / reset, P146's checkpoint copies, a recurrent state's commit), declared once:
//   positional rows   bytes per token per layer (e.g. latent attention rows) — or pooled: one row per `ratio` tokens
//                     (e.g. a sparse-attention indexer's compressed keys); one VMM array per (kind, layer, slot), mapped
//                     from the pool as a sequence grows (+ `slack` positions: kernels may read a tile past a row's own
//                     position), unmapped at reset / restore; kernels see slot s's rows contiguous at base + s·stride
//                     (PosView), or — `page_rows` — through a page table (PageView: page g of slot s at
//                     table[s·pages + g], fixed at ready: the VMM ranges never move), the rows of a page at its
//                     base + r·row (or the kernel's own page layout); `split` W (= world): page g lives on rank g % W
//                     only (a position split: each rank maps its pages, ⌈pages / W⌉ on every rank so the pool counts
//                     the same)
//   ring rows         `ring_rows` rows a layer a slot addressed by position mod ring_rows (a sliding window's keys; the
//                     kernels take the modulo — RingView), from the pool as the slot grows: rows [0, min(positions +
//                     slack, ring_rows)) mapped, back at reset. A layer's ring of a chunk or more: one VMM array per
//                     (kind, layer, slot), as a positional kind's; smaller: the kind's layers of a slot packed in one
//                     array (layer L at L · its ring bytes), mapped whole from the slot's first reservation. Without the
//                     pool: allocated whole at ready(), zeroed
//   workspaces        fixed buffers reserved at ready() (load), whatever the patch state: bytes a row × rows, one per
//                     stream that runs the kernel (e.g. a 1M-key prefill score workspace, a residual mixer's rows) —
//                     before the pool takes the room left
//   state blobs       fixed bytes per sequence per layer (a linear-attention state S, a short-conv tail), cudaMalloc'd at
//                     ready() (a kind's layers in one allocation: layer L right after layer L − 1's slots); for
//                     speculative rows either `spec_rows` pages more a slot — a verify writes the state after its row j
//                     into page after(s, j), commit(keep) makes the page after the kept rows live (no copy; rollback =
//                     keep 0) — or a record area (rec_rows × rec_bytes a slot: the verify's per-row records, commit
//                     stores how many to replay; the model's kernel replays them at the state's next use)
// Prefix checkpoints (P146, server ckpt_*): a checkpoint at history position q holds what is not one row per position —
// every state blob's live page, every pooled kind's open row (q % ratio ≠ 0: the row holding positions ⌊q/ratio⌋·ratio
// … q − 1, rewritten later by the continuation; a paged kind: that row's whole page, whatever its layout; a split kind
// counts it on both ranks, its owner copies it) and every ring kind's rows [0, min(q, ring_rows)) (a state: after a
// wrap the low rows hold later positions, so a ring is copied, never shared) — in pool chunks. The checkpoints live in
// one set of buffers all slots share (server.checkpoints; which slot holds which is the server's choice, least recently
// used first): a buffer holds one checkpoint of one slot (its holder). restore puts one back into its holder and gives
// back the positional and ring chunks past q (+ slack) and the holder's checkpoints past q; share gives an emptied slot
// another slot's checkpoint — the positional chunks below q are the holder's own memory mapped again (KvPool::share, a
// prefix cache's shared blocks: nothing read or copied), only the chunks q's rows fall in are copied; its rings get new
// chunks (q's rows + slack) filled from the checkpoint. Same rows, same bytes: the same bits as reading the prompt
// from 0. Shared chunks are never written: every write at positions ≥ q lands at or past span(q)'s lo, a
// slot's shares end below it, and a restore to a point below a shared chunk first makes the chunks it rewrites its own
// (copies of the ones that hold positions below q; the later ones given back).
// Pool accounting (server kvguard): need(tokens) — chunks one sequence of that many positions maps (its rings too);
// held(slot) — its positional and ring chunks (shared ones too); sole(slot) — the ones no other slot maps (what reset
// gives back); ckpt_need(q) / ckpt_held(slot) — a checkpoint's; share_maps(q) / share_copies(q) — what a share at q maps
// without new memory / copies or maps new (its rings) — a restore below a shared point copies at most that. reserve()
// throws KvFull ("KV pool full: …") before anything changed when the pool has too few. The same counts on both ranks
// (split kinds count pages as bytes() does). Without a pool (P125 off) the positional and ring arrays are allocated
// whole at ready() and checkpoints are off.
// Unmapping synchronises the streams given to streams() first (no queued kernel still reads the chunks).
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/kv_pool.h"

namespace PLUS_NS {

struct KvFull : std::runtime_error {
  int slot;
  KvFull(int s, const std::string& m) : std::runtime_error(m), slot(s) {}
};

// ---- what kernels receive -------------------------------------------------------------------------------------------
struct PosView {  // positional (pooled) rows of one layer: slot s, position p → its row
  uint8_t* base = nullptr;
  long long stride = 0;  // bytes between two slots' arrays
  int row = 0, ratio = 1;
  __host__ __device__ uint8_t* at(int s, long long p) const { return base + s * stride + (p / ratio) * row; }
};
struct PageView {  // paged rows of one layer: slot s, position p → entry e = p / ratio, page g = e / page_rows
  const uint8_t* const* table = nullptr;  // device [slots][pages]: page g's base (null: another rank's page, split)
  int pages = 0, page_rows = 0, row = 0, ratio = 1, split = 1, rank = 0;
  long long page_bytes = 0;
  __host__ __device__ bool own(long long p) const { return ((p / ratio) / page_rows) % split == rank; }
#ifdef __CUDACC__
  __device__ const uint8_t* page(int s, int g) const { return table[s * pages + g]; }
  __device__ const uint8_t* at(int s, long long p) const {
    const long long e = p / ratio;
    return table[s * pages + int(e / page_rows)] + (e % page_rows) * row;
  }
#endif
};
struct StateView {  // fixed state of one layer: slot s's page j at base + s·stride + j·bytes; live[s]: the state's page
  uint8_t* base = nullptr;
  long long stride = 0, bytes = 0;
  int pages = 1;
  const int* live = nullptr;  // device [slots] (all layers of the kind share it)
  __host__ __device__ uint8_t* page(int s, int j) const { return base + s * stride + j * bytes; }
#ifdef __CUDACC__
  __device__ uint8_t* cur(int s) const { return page(s, live[s]); }
  // a verify step: the state after its row j (j = 0: the first row) — the page commit(keep = j + 1) makes live
  __device__ uint8_t* after(int s, int j) const { return page(s, (live[s] + 1 + j) % pages); }
#endif
};
struct RingView {  // ring rows of one layer: slot s, position p → row p mod rows at base + s·stride + row·row bytes
  uint8_t* base = nullptr;
  long long stride = 0;  // bytes between two slots' rings
  int rows = 0, row = 0;
  __host__ __device__ uint8_t* at(int s, long long p) const { return base + s * stride + (p % rows) * row; }
};
struct RecView {  // record mode: slot s's record j at base + s·stride + j·bytes; keep[s]: records to replay (device)
  uint8_t* base = nullptr;
  long long stride = 0, bytes = 0;
  int rows = 0;
  const int* keep = nullptr;
  __host__ __device__ uint8_t* at(int s, int j) const { return base + s * stride + j * bytes; }
};

class Caches {
 public:
  // slots, positions a slot holds at most (the context), slack positions mapped past a reservation, the pool (null:
  // P125 off), this rank and the ranks (split kinds)
  Caches(int slots, long max_pos, long slack, KvPool* pool, int rank = 0, int world = 2);
  ~Caches();
  Caches(const Caches&) = delete;
  Caches& operator=(const Caches&) = delete;
  // kinds (before ready): → kind id; `layers` = how many layers have it (views by the kind's own layer index)
  // page_rows: rows a page (0: no page table); split = world: pages go round the ranks (1: every rank holds all);
  // stride_rows (> 0): the slot stride a whole number of rows — with the pool a whole number of stride_rows rows (a
  // chunk multiple) — for kernels that index slot · rows a slot · row bytes (two kinds by one row count)
  int pos_kind(const std::string& name, size_t row_bytes, int layers, int ratio = 1, int page_rows = 0, int split = 1,
               long stride_rows = 0);
  int workspace(const std::string& name, size_t bytes_per_row, long rows, int streams = 1);
  int state_kind(const std::string& name, size_t bytes, int layers, int spec_rows = 0, size_t rec_bytes = 0,
                 int rec_rows = 0);
  // ring rows: ring_rows rows of row_bytes a layer a slot, position p at row p mod ring_rows (a window's keys: a row is
  // rewritten before a later position reads it — nothing rolls back)
  int ring_kind(const std::string& name, size_t row_bytes, int layers, long ring_rows);
  void ready(cudaStream_t s);                        // address ranges / allocations, states zeroed
  void streams(std::vector<cudaStream_t> s) { st_ = std::move(s); }
  PosView pos(int kind, int layer) const;    // (a split kind: this rank's local rows — at(s, local entry))
  PageView pages(int kind, int layer) const;  // (a paged kind)
  uint8_t* row_at(int kind, int layer, int slot, long pos) const;  // host: the row of a position (null: the peer's)
  uint8_t* ws(int id, int sid = 0) const;
  size_t ws_bytes() const;  // all workspaces
  StateView state(int kind, int layer) const;
  RingView ring(int kind, int layer) const;
  RecView rec(int kind, int layer) const;
  int slots() const { return S_; }

  // P125 pool accounting
  bool pooled() const { return pool_ != nullptr; }
  size_t need(long tokens) const;
  size_t held(int slot) const;
  size_t sole(int slot) const;
  size_t free_chunks() const { return pool_ ? pool_->free_chunks() : 0; }
  size_t total_chunks() const { return pool_ ? pool_->total_chunks() : 0; }
  long cover(int slot) const { return cover_.at(slot); }  // positions mapped
  // positions < end[b] of slot[b] mapped (+ slack); KvFull before anything changed when the pool has too few
  void reserve(const std::vector<int>& slot, const std::vector<long>& end, cudaStream_t s);
  // the slot starts over: positional chunks back (shared ones stay with the other slots), states zeroed (live page 0,
  // no records), its checkpoints dropped
  void reset(int slot, cudaStream_t s);

  // speculative rows: per slot the rows kept of its last verify (≥ 1: the state after row keep − 1 becomes live;
  // 0: unchanged) — page kinds flip their live page, record kinds store keep for the replay
  void commit(const std::vector<int>& slot, const std::vector<int>& keep, cudaStream_t s);
  int live(int kind, int slot) const { return k_.at(kind).hlive.at(slot); }
  int rec_pending(int kind, int slot) const { return k_.at(kind).hkeep.at(slot); }
  void rec_applied(int kind, const std::vector<int>& slot);  // the model's kernel replayed (and zeroed) them
  // record kinds: replay the pending records of these slots now (the model's; before a checkpoint is taken)
  std::function<void(const std::vector<int>& slots, cudaStream_t s)> flush;

  // P146 prefix checkpoints (needs the pool and the patch): n buffers all slots share
  bool ckpt_on() const;
  void ckpt_init(int n, cudaStream_t s);  // every buffer emptied (the count is fixed by the first call)
  int ckpt_buffers() const { return int(ck_.size()); }
  size_t ckpt_need(long q) const;
  size_t ckpt_held(int slot) const;       // chunks of the slot's checkpoints
  size_t ckpt_chunks(int id) const;       // chunks buffer id has mapped
  // slot's state at history q into buffer id, over whatever it held (its chunks kept when they hold this one; else given
  // back first) → false: the pool has too few chunks (the buffer is then empty)
  bool ckpt_save(int slot, int id, long q, cudaStream_t s);
  // slot back to its checkpoint in buffer id → q, the slot's new history; −1: going back below a shared chunk needs
  // copies the pool has no chunks for, with what the restore gives back first (nothing changed)
  long ckpt_restore(int slot, int id, long hist, cudaStream_t s);
  // empty slot dst (reset) continues from another slot's checkpoint in buffer id (its holder's history src_hist) → q;
  // −1: the pool has too few chunks for the copies (nothing changed)
  long ckpt_share(int dst, int id, long src_hist, cudaStream_t s);
  void ckpt_drop(int id);
  long ckpt_pos(int id) const { return ck_.at(id).pos; }    // −1: empty
  int ckpt_slot(int id) const { return ck_.at(id).slot; }   // its holder (−1: empty)
  // device bytes of state kind `kind`'s layer `layer` inside buffer id (its live page as ckpt_save copied it) — for a
  // model that writes a saved checkpoint's state itself (e.g. a state taken inside a step, at a row before its end);
  // null: the buffer is empty or the kind is not a state kind. Valid until the buffer is saved over, dropped or freed.
  uint8_t* ckpt_state(int id, int kind, int layer) const;
  size_t share_maps(long q) const;
  size_t share_copies(long q) const;

 private:
  struct Kind {
    std::string name;
    bool state;
    size_t row;  // pos: bytes a row · state: bytes a page
    int layers, ratio = 1, pages = 1, rec_rows = 0;
    size_t rec_bytes = 0;
    int page_rows = 0, split = 1, npages = 0;  // paged kinds: rows a page, split, pages a slot (the table's width)
    long stride_rows = 0;
    long ring = 0;     // ring kinds: rows a layer a slot (0: not a ring)
    bool pack = false;  // ring kinds: a slot's layers in one pool array (a layer's ring < a chunk)
    size_t lb = 0;     // ring kinds: a layer's ring bytes (packed: layer L at L · lb)
    std::vector<const uint8_t**> table;       // paged kinds: device [slots][npages] per layer
    std::vector<int> arr;          // pos (pool): per layer the first array of its slot group
    std::vector<uint8_t*> mem;     // pos (no pool) / state: per layer
    std::vector<uint8_t*> recm;    // record areas per layer
    long long stride = 0, rstride = 0;
    int* dlive = nullptr;          // state: device [slots]
    int* dkeep = nullptr;          // record kinds: device [slots]
    std::vector<int> hlive, hkeep;
  };
  struct Ws {
    std::string name;
    size_t bytes;
    int streams;
    uint8_t* p = nullptr;
  };
  struct Ck {
    int id = -1;  // its pool array (address range; −1: nothing to keep, every kind positional)
    long pos = -1;
    int slot = -1;
  };
  int S_;
  long max_pos_, slack_;
  KvPool* pool_;
  int rank_, world_;
  std::vector<Ws> ws_;
  bool ready_ = false;
  std::vector<Kind> k_;
  std::vector<long> cover_;
  std::vector<Ck> ck_;
  size_t ck_max_ = 0;
  std::vector<cudaStream_t> st_;
  long covered(long tokens) const { return std::min(max_pos_ + slack_, tokens + slack_); }
  size_t bytes(const Kind& k, long tokens) const;  // (one array's: a layer's, or a packed ring's slot)
  static int arrays(const Kind& k) { return k.pack ? 1 : k.layers; }  // pool arrays a slot
  static size_t ring_rows_bytes(const Kind& k, long q) { return size_t(std::min(q, k.ring)) * k.row; }  // [0, q) a layer
  size_t open_bytes(const Kind& k) const { return k.page_rows ? size_t(k.page_rows) * k.row : k.row; }
  uint8_t* base(const Kind& k, int layer) const;
  uint8_t* open_at(const Kind& k, int layer, int slot, long q) const;  // the open row's (page's) bytes; null: the peer's
  size_t ckpt_bytes(long q) const;
  // a positional kind's bytes (this rank's array) at point q: [0, lo) holds positions < q only and no write at a
  // position ≥ q touches it; [lo, hi) holds positions < q and is written later; past hi only positions ≥ q — the same
  // on both ranks (a split kind: ⌊g0 / 2⌋ local pages below q's page g0, ⌈pages / 2⌉ up to hi, as bytes() counts)
  void span(const Kind& k, long q, size_t& lo, size_t& hi) const;
  void ck_free(Ck& e);  // the buffer empty, its chunks back
  void sync();
  void move(int slot, long q, uint8_t* ck, bool save, cudaStream_t s);
  void upload(Kind& k, cudaStream_t s);
};

}  // namespace PLUS_NS

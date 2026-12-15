# Engine design — ERNIE 5.5 Flash on two GB10 (TP = 2)

The model's math is [model.md](model.md). This page is how the engine computes it.

## Precision: the checkpoint's own, natively

| tensors | stored | how they run |
|---|---|---|
| attention / dense / shared / latent projections | FP8 e4m3, 128×128 power-of-two scales | `kernels/gemm` (the GEMM library's e8b): activation → e4m3 with 1×128 UE8M0 scales (the reference's rule), `mma.sync kind::mxf8f6f4.block_scale` e4m3 × e4m3, the 128-block scale as UE8M0 per 32 (exact) |
| routed experts | MXFP4 (e2m1 + UE8M0 per 32) | `kernels/moe/moe.cu`: W4A8 — activations MXFP8 (e4m3, UE8M0 per 32), `kind::mxf8f6f4` e2m1 × e4m3; in memory the weight scales are 2-bit offsets on a per-row base (P1200: a 16-row tile's 16 bases, then 4 B a k32 step instead of 16; a layer with a row whose scales differ by more than 3 keeps the bytes), expanded to the same UE8M0 byte before the MMA |
| DSA indexer | MXFP4 query and keys | `kernels/attn/dsa.cu`: `kind::mxf8f6f4` e2m1 × e2m1 |
| KV caches | HCA: e4m3 (UE8M0 per 64) + bf16 rope · DSA: e4m3 (pow2 per 128) + bf16 rope | attention dequantizes rows to bf16 (exact) and runs bf16 tensor cores, fp32 softmax |
| embedding, lm_head, routers, compressor, indexer wk / weights_proj | bf16 | bf16 tensor cores (`kernels/linear`) |
| mHC mixers | fp32 | `kernels/mhc`: fp32 FMAs on CUDA cores in one fixed order (64 chunks), post fused with the next pre |

Every kernel is deterministic and batch-invariant: a row's result is the same chain of operations whatever M is or
whatever else is in the step (fixed K splits, fixed attention key chunks of 256, no float atomics). Decode steps and
speculative rounds therefore give the same bits for the same token, and so do chunked prefill and cache reuse.

**Step kind and the prefill rule.** Every step carries its kind, set by its caller (`Engine::step(…, prefill)`,
`core/step_kind.h`): a prompt chunk is prefill; a decode step, a verify step and a draft pass are decode. Kernels choose
by the kind, never by M alone: a 1-row prompt chunk after a checkpoint restore still takes the prefill kernels, and a
128-row verify of 16 sequences takes the decode kernels. Since 0.6.0 a prefill kernel may accumulate in its own order
instead of the decode kernels' (P2014: HCA prefill attention as one online softmax over a row's keys in 16-key tiles,
no 256-key chunks or merge). It keeps the reference's rounding points, determinism, batch and chunk-size invariance
within prefill and the MoE combine's slot order, and is judged by the reference gate at the noise floor (`gate.py
--pf`: the rule's patches off and on against the reference) instead of bitwise against decode. Decode, verify and draft
rows keep their bits (patch_check), so speculative rounds stay plain decoding.

## TP = 2

The server calls the engine through the common layer's fixed interface ([iface.md](iface.md): `init(cfg)` → the
engine's facts; every step names its kind, and the binding's table picks the kernels — prompt chunks, a prompt's last
rows and injected tokens prefill, decode and verify steps decode). The common layer also runs more than two nodes as a
ring (`cluster.world` > 2); this engine is built for two (`server/model.py` WORLDS). `engine/src/model/layer.cc` holds
the step as two op tables on the common frame (core/program): decode, verify and drafts in one, prefill lanes with the
sequence-parallel residual in the other.

Heads, output groups and FFN intermediates are split; whatever feeds both halves is replicated
([tools/tensor_table.py](../tools/tensor_table.py) is the placement):

- **HCA**: q / kv down projections, compressor, KV caches replicated (one shared KV row, MQA); heads 32 + 32, wo_a
  groups 4 + 4, o_proj row-split. Collectives: VHA's rank-16 term (fp32 all-reduce of Σ U·o), o_proj partial sums.
- **DSA**: q_a / kv_a and the indexer's projections replicated; the MLA latent rows (656 B) and indexer keys (68 B)
  **split by position** — token t lives on rank `(t >> 8) & 1` (256-token pages alternate) at local row
  `((t >> 9) << 8) | (t & 255)` ([kernels/attn/dsa.h](../engine/src/kernels/attn/dsa.h)); nothing is replicated.
  Selection: each rank scores its own candidates with all 64 indexer heads and keeps its top 2048 (the same select
  kernels on its local rows), their logits go to the peer (an all-gather of 16 KiB a row), and both ranks merge the
  two lists to the same global top 2048 — by logit, then the lower position: exactly the set and order of one select
  over the whole cache — plus the window; each rank keeps its share as local rows in position order. In prefill the
  select writes those records as it lists its keys (P2107: the logits it compared, no second pass) and a lane's
  records travel under the previous lane's attention (P4101: lane j + 1 selects before lane j attends). Attention: each
  rank attends with all 64 heads over its share; the partials are merged exactly. Decode / verify / draft steps: q576
  of this rank's 32 heads rides the candidates' all-gather, the fp32 partial of the peer's heads (m, l, unnormalized o:
  the chunk merge's terms without the sink) goes to the peer, and dsa_merge_lat merges the two ranks as one more level
  of the chunk merge (rank order, the sink last) → W_UV, VHA and o_proj on this rank's 32 heads as before (2 more
  collectives a layer). Prefill chunks (the prefill rule, gate `--pf`): q of all 64 heads from q_b and W_UK whole on
  each rank, each rank's partial (o / l bf16, lse) through W_UV of all 64 heads, and the merge in V space — with P703
  the peer's rows of V and lse go to their owner (32 KiB + 256 B a row) and are merged there before the output side;
  without it the peer's 32 heads of every row are exchanged. MLA heads 32 + 32 for W_UV / VHA / o_proj (row-split);
  in prefill the VHA + gate kernel writes o_proj's FP8 input itself (P1018).
- **MoE**: routers and fc1 / fc2 latent projections replicated; every routed expert's intermediate split 1024 + 1024
  (balanced: each rank reads half of each selected expert); shared expert split. One bf16 all-reduce of
  [latent partial 2048 ‖ shared partial 4096] (both rounded to bf16 first, as vLLM's two bf16 all-reduces), then
  latent_norm → fc2 on both ranks, bf16 + bf16.
- **Dense FFN** (layer 0): intermediate split, down row-split.
- **lm_head** split by vocabulary rows; logits all-gathered. mHC runs replicated on identical inputs.
- **Prefill** (8192-row chunks as lanes): the residual stream sequence-parallel (P261: per-row work on each rank's own
  rows, all-gather in / reduce-scatter out), attention output to the row owners by one o all-to-all (P703), whose peer
  half lands straight in the owner's NIC-registered receive buffer (P707). The last layer of a chunk computes in full
  only the rows read after the step — the logit rows and DSpark's context rows; the others write their KV and indexer
  keys only (P4102; prompt log-probabilities finish the layer first).

Per rank: 70.7 GiB of weights in memory (73.7 GiB before P1200's 2-bit expert scales; +0.14 GiB for the split prefill: the peer's q_b rows and kv_b heads). Caches per
token on one rank: DSA 6 × 724 B / 2 (split by position) + HCA 37 × 584 B / 128 (replicated, + window and compressor
state per slot) — 2,341 B a token (0.6.0, both replicated: 4,513 B), so a 1M-token slot is ~2.3 GB. The HCA
compressed entries (7 % of those bytes) stay replicated: split by position each of the 37 layers would add two
collectives (q of all heads, the partials) and a merge — measured with those added to a verify step: +2.6 ms at c = 1
(+4.5 %), +7.8 ms at c = 4 (+6.3 %).

## Phases

1. **Runs and answers correctly** — every kernel in its native format, NCCL collectives, plain scheduling. One gate:
   the engine against the reference forward ([tools/ref/ernie_ref.py](../tools/ref/ernie_ref.py), written from
   vLLM-ERNIE's code) layer by layer, prefill and the cached decode path ([engine/tests/gate.py](../engine/tests/gate.py)).
   Then the server (the common serving layer, ERNIE's protocol from the checkpoint).
2. **Speed** — measured first, then: DSpark drafts, RDMA all-reduce on both rails, overlap, PDL, larger GEMM / MoE
   tiles, FP4 indexer at the mxf4nvf4 rate, the indexer's exact threshold pre-filter.

## DSpark speculative decoding (`engine/src/model/dspark.cc`)

- **Draft**: placed like the target (`tools/tensor_table.py`: stages split as target layers, `markov_w2` by vocabulary
  rows like `lm_head`, the rest replicated), every GEMM in the native kernels. Context rows: every target step writes,
  for each sequence's last ≤ 128 rows, the draft's context KV (feature_projection → each stage's kv) into a per-slot
  ring of 256 rows by position — plain steps and speculative rounds mix freely, and rows of rejected positions are
  rewritten before any draft reads them. Greedy drafts: each rank's vocabulary-half argmax, exchanged by one small
  all-reduce per Markov step; sampled drafts: full rows gathered and drawn by `sample_rows` (kept as the q rows).
- **Verify**: one target step over `[last, d_1 … d_k]` of every sequence (all logits), the accept on both ranks
  (`spec_accept`, P016 for T > 0; greedy: the target's argmax). Every kernel is batch-invariant, so a kept row's logits
  are bitwise plain decoding's. Rollback: the HCA window ring (by position % 128) rows of the rejected rows are saved
  before the step and put back; when the block closes a compressor group and the closing row is rejected, the state
  rows the new group overwrote come back and the kept rows' state is written from the step's stashed projections.
  Positional caches (DSA latent / indexer keys on their owner, compressed entries) need nothing.
- **Verify length**: fixed (`depth`), gated by the draft's confidence head (P803 conf_gate: verify draft j while
  Π_{i≤j} σ(conf_i) ≥ gate), or (the default, `[decode] verify = "cost"`, P805 verify_joint) chosen for the whole round:
  rows added one at a time (the largest next confidence product of any sequence) while each raises the expected tokens
  per ms of the round's measured cost by sequences and rows, ending at the first that does not; never past the round's
  cap (P804 cap_verify). Both rules are stopping times: draft j is verified or not by the confidences up to j, which
  read only the drafts before it. A rule that looks past j (the best total over all lengths, P805 before 1.4.1) decides
  draft j by its own value — conf j + 1 reads it — and biases sampled output (DSpark, arXiv 2607.05147, App. A).
- **Serving** (`server/scheduler.py`, the common scheduler; `[decode]` in serve.toml / serve.model.toml): the decode
  step is one round over every decoding sequence with its own sampling settings; a prompt's last chunk is a plain
  step whose logits row gives the first token (`spec_begin`, then its drafts). Each sequence's cap — max_tokens, the
  thinking budget's and the loop guard's first possible forced token, a draft that is an end token, the one-call stop
  token or (tool_choice forcing) `</think>` — puts anything the server changes or ends on the round's last token (not
  yet run), so a slot's history is exactly plain decoding's and prefix reuse works as before.
- **Copy drafts** (P168, `[decode] copy`, `server/copy_draft.py` on rank 0): while one request decodes alone and its
  reply's tail repeats ≥ `copy_match` tokens of its history (an index of 4-token runs, the longest backward match), the
  round verifies the tokens that followed there — 7, then doubling while taken whole, up to `copy_rows` − 1 — instead
  of DSpark's drafts. Every row is drawn exactly as plain decoding draws that position (greedy argmax, or the request's
  sampling with the position's own counter) and a copied token is kept while the draw equals it, so the reply is plain
  decoding's; wide steps are bitwise one-row steps (batch invariance; checked to 64 rows, 140K context). With
  `[decode] copy_shared` (on) a round of several requests copies too (`spec_round_copy`): each request whose reply
  repeats its history verifies its copy — by the same rule, cut to logit rows / requests − 1 tokens — in place of its
  drafts in that round, accepted as a greedy draft (one-hot q): greedy requests keep plain decoding's tokens, sampled
  ones its distribution.
- **Prefix checkpoints** (P146, `[server] checkpoints`): before every prompt's last row (which then runs as a 1-row
  prompt chunk), at the start of its last message, 1,024 tokens before its end and every `checkpoint_every` prefill
  tokens, what cannot step back — each HCA layer's 128-row window ring, the compressor's open group, the draft's
  context rows — is copied into KV-pool chunks (2.9–21 MiB each; the positional rows stay where they are, the DSA rows
  each on its own rank), `server.checkpoints` (32) of them shared by all slots, least recently used first out; a
  prompt that leaves the history part-way restores the longest checkpoint below the common prefix and reads only the
  rest (bitwise a full prefill's). A checkpoint that falls inside a prefill step is saved there by the engine
  (`[server] checkpoint_inside`, `fill_ckpt`, at a multiple of 128) instead of ending the step. `decode.draft = false`
  serves plain decoding.
- **Prompts read together** (`[server] prefill_pack`): the fills of waiting prompts share one call of several
  sequences and their last rows one step; a prompt row's bits do not depend on what shares the step (the prefill rule),
  so each prompt gets the first token, drafts and caches it gets alone. Prompts arriving together are read together
  (`[server] prefill_gather_ms`, 30): while the HTTP front is still making the prompt of a request that came in, no
  prompt's first read starts — at most 30 ms after the first waiting prompt came — so a burst's first prompt is not
  read alone with the others behind it, and a packed last step's first drafts come from one draft pass (`spec_draft`)
  instead of one each; on an idle server a prompt's first read also waits until 40 ms after it came
  (`[server] prefill_gather_idle_ms`). Prompts that need several chunks are read fewest rows left first, one that has
  waited while 4 chunks of others' rows were read going first (`[server] prefill_shortest`), and while others decode a
  prompt is read in pieces of 4,096 rows with one round after each (`[server] decode_chunk`, `decode_rounds`); only the
  calls and their order change.


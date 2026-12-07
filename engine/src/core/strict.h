// strict.h — P807 strict_think: a model's "strict thinking" sampling rule as host state per slot, model-free (no CUDA:
// tests/test_strict.cpp runs it on the host). The rule (Ergo's official servers: vLLM models/ergo/strict_thinking.py,
// SGLang enable_strict_thinking): while a reply's reasoning block is open — the prompt ended with `open` and `close`
// has not come since — every id of the model's special set but `close` is masked to −inf before a draw, and `close`
// too for the first reply token (no empty block). Off unless the model sets the rule (Spec::strict_set): an engine
// that never sets it runs exactly as before.
//
// The state of a slot is the one after its last input row (what that row's logits predict from):
//   kOff    no block open: no rule, the prompt did not end with `open`, or `close` was an input since
//   kOpen   inside the block
//   kFirst  inside the block, nothing in it yet: the row whose input is the prompt's last token (`open`)
// A row's mask is the state after its own input token x: after(st, x) = kOff if st is kOff or x is `close`, else kOpen —
// the prompt's last row is the one exception (prompt_end). Every rank holds the same state: it is decided from the
// steps' input ids (mirrored arguments) and the sampled tokens (the same draws on every rank), never from a rank's
// own values.
//   kind PROMPT (a prompt chunk that is not its last)  kOff (the prompt's last chunk decides)
//   kind LAST (a prompt's last rows)                   prompt_end: its last id == open ? kFirst : kOff
//   kind INJECT / DECODE (forced tokens, plain rows)   after() over the rows' ids in order
//   kind VERIFY (tests' verify steps)                  unchanged (core/spec's rounds keep the state themselves)
//   a speculative round (core/spec)                    rows [last, d_1 … d_k]: row j's mode = after() over its inputs up
//                                                      to and including its own (a draft `close` closes the block for
//                                                      the rows after it); the kept rows' last mode = the new state
// The state needs no checkpoint: a request's decoding always starts from a LAST step (the server restores below the
// prompt's end, so at least its last row runs), which sets it from the prompt alone — as vLLM decides `closed` from the
// prompt's last token. A token the server puts in place of the last one (a forced `close`: core/spec spec_last) is
// not an input yet: the next row has it as input, so it closes the block there.
#pragma once
#include <algorithm>
#include <vector>

#include "core/iface.h"

namespace PLUS_NS {

class Strict {
 public:
  enum : int { kOff = 0, kOpen = 1, kFirst = 2 };
  int open = -1, close = -1;
  std::vector<int> ids;  // the special set without `close`, sorted, unique (masked in modes kOpen and kFirst)

  // the rule: open / close ids, the model's special set (close among them or not); slots: the slots the state covers
  void set(int open_id, int close_id, const std::vector<int>& special, int slots) {
    open = open_id, close = close_id;
    ids.clear();
    for (int v : special)
      if (v != close_id && v >= 0) ids.push_back(v);
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    st_.assign(size_t(std::max(slots, 0)), int8_t(kOff));
  }
  bool on() const { return close >= 0; }
  int state(int slot) const { return on() && slot >= 0 && size_t(slot) < st_.size() ? st_[size_t(slot)] : kOff; }
  void set_state(int slot, int st) {
    if (on() && slot >= 0 && size_t(slot) < st_.size()) st_[size_t(slot)] = int8_t(st);
  }

  // the state after input x
  int after(int st, int x) const { return st == kOff || x == close ? int(kOff) : int(kOpen); }
  // a sequence's rows with inputs x[0 … n) from state st: out[j] = the mode of row j (the state after x[0 … j]); the
  // state after all of them returned (st for n = 0)
  int rows(int st, const int* x, int n, int* out) const {
    for (int j = 0; j < n; j++) st = after(st, x[j]), out[j] = st;
    return st;
  }

  // the rows of a step (iface kinds): per sequence b its slot[b] and input ids[ss[b] … ss[b + 1]) — the state moves
  // as the table above
  void step(int kind, const int* ids_in, const int* slot, const int* ss, int B) {
    if (!on()) return;
    for (int b = 0; b < B; b++) {
      const int s = slot[b], r0 = ss[b], r1 = ss[b + 1];
      if (s < 0 || size_t(s) >= st_.size() || r1 <= r0) continue;
      int8_t& st = st_[size_t(s)];
      if (kind == kPrompt) st = kOff;
      else if (kind == kLast) st = int8_t(ids_in[r1 - 1] == open ? kFirst : kOff);
      else if (kind == kInject || kind == kDecode)
        for (int r = r0; r < r1; r++) st = int8_t(after(st, ids_in[r]));
    }
  }

 private:
  std::vector<int8_t> st_;
};

}  // namespace PLUS_NS

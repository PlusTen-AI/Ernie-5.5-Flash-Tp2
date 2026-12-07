// test_strict.cpp — P807 strict_think's state (core/strict.h) on the host (no GPU, no CUDA toolkit needed):
//   c++ -std=c++17 -O2 -DPLUS_NS=plus -I engine/src engine/tests/test_strict.cpp -o /tmp/tst && /tmp/tst
// Every row's mode as the engine's calls move the state (binding strict_step on LAST / INJECT / DECODE / PROMPT rows,
// core/spec's rounds: row modes from [last, drafts], the kept rows' last mode the new state) == vLLM's rule computed
// directly from the request's tokens (models/ergo/strict_thinking.py mask_strict_thinking: closed = the prompt's last
// token is not `open` or `close` is among the committed output; a row thinks while no draft `close` came at local
// positions 1 … its own; empty = thinking and pos + 1 == prompt_len). Scenes: the first token (close masked), a close
// sampled in a plain step, a draft close inside a verify step (rows after it unmasked), a close the server forced in
// place of the last token, forced tokens (INJECT) after a closed / an open block, a thinking-off prompt, a new prompt
// on the slot after a checkpoint restore (its LAST decides, whatever the slot held), plain decoding (run DECODE);
// then 20,000 random requests over a small alphabet (open, close, other specials, text) with random drafts, accepts,
// forced tokens and injects. Exit 0 = all passed.
#include "core/strict.h"

#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace PLUS_NS;

static int bad = 0;
#define CHECK(c, ...)                                     \
  do {                                                    \
    if (!(c)) {                                           \
      if (bad++ < 20) {                                   \
        std::printf("FAIL %s:%d  ", __FILE__, __LINE__);  \
        std::printf(__VA_ARGS__);                         \
        std::printf("\n");                                \
      }                                                   \
    }                                                     \
  } while (0)

namespace {
constexpr int kOpenId = 8, kCloseId = 9;  // Ergo's <ctrl1> / <ctrl2>

// vLLM's rule from the request's tokens: P the prompt, O the committed output (O.back() = the row-0 input of a step
// after the prompt), D the step's drafts; → each row's mode (0 none, 1 specials, 2 specials + close)
std::vector<int> vllm_rows(const std::vector<int>& P, const std::vector<int>& O, const std::vector<int>& D) {
  bool closed = P.back() != kOpenId;
  for (int t : O) closed |= t == kCloseId;
  std::vector<int> m;
  if (O.empty()) {  // the prompt's last row (prefill): pos + 1 == prompt_len
    m.push_back(closed ? 0 : 2);
    return m;
  }
  int seen = 0;
  for (size_t j = 0; j <= D.size(); j++) {
    if (j > 0 && D[j - 1] == kCloseId) seen++;  // input_ids[j] == end_id and local_pos > 0
    m.push_back(!closed && seen == 0 ? 1 : 0);
  }
  return m;
}

// the engine's side of one slot: the binding's strict_step calls and Spec's round rule
struct Eng {
  Strict s;
  int slot = 3;
  Eng() { s.set(kOpenId, kCloseId, {0, 1, 2, 3, 7, 8, 9, 10, 11, 247, 248}, 8); }
  void step(int kind, const std::vector<int>& ids) {
    const int sl[1] = {slot}, ss[2] = {0, int(ids.size())};
    s.step(kind, ids.data(), sl, ss, 1);
  }
  int first() const { return s.state(slot); }  // Spec::first's mode
  // a round: rows [last, D…] → their modes; keep = rows kept (≥ 1) → the new state
  std::vector<int> round(int last, const std::vector<int>& D, int keep) {
    std::vector<int> x{last};
    x.insert(x.end(), D.begin(), D.end());
    std::vector<int> m(x.size());
    s.rows(s.state(slot), x.data(), int(x.size()), m.data());
    s.set_state(slot, m[size_t(keep - 1)]);
    return m;
  }
};

std::string str(const std::vector<int>& v) {
  std::string o;
  for (int x : v) o += std::to_string(x) + " ";
  return o;
}
}  // namespace

int main() {
  {  // the rule's lists
    Strict s;
    CHECK(!s.on() && s.state(0) == Strict::kOff, "off by default");
    s.set(8, 9, {9, 3, 3, 1, 248, 0}, 4);
    CHECK(s.ids == (std::vector<int>{0, 1, 3, 248}), "ids sorted, unique, close out: %s", str(s.ids).c_str());
    const int sl[1] = {7}, ss[2] = {0, 1}, id[1] = {8};
    s.step(kLast, id, sl, ss, 1);  // a slot outside the table: ignored
    CHECK(s.state(7) == Strict::kOff, "slot out of range");
  }
  {  // scenes
    Eng e;
    const std::vector<int> P{2, 7, 50, 60, kOpenId};
    e.step(kLast, P);
    CHECK(e.first() == 2, "prompt ending with open: the first token masks close too");
    CHECK(vllm_rows(P, {}, {}) == std::vector<int>{2}, "vllm first");
    // first token 100, then a verify of drafts [101, close, 3, 102]: rows [100, 101, close, 3, 102]
    auto m = e.round(100, {101, kCloseId, 3, 102}, 5);
    CHECK(m == (std::vector<int>{1, 1, 0, 0, 0}), "draft close closes the rows after it: %s", str(m).c_str());
    CHECK(m == vllm_rows(P, {100}, {101, kCloseId, 3, 102}), "vllm verify");
    CHECK(e.s.state(e.slot) == 0, "kept past the close: closed");
    // the same verify, only the first two rows kept (the close draft rejected)
    Eng f;
    f.step(kLast, P);
    m = f.round(100, {101, kCloseId, 3}, 2);
    CHECK(m == (std::vector<int>{1, 1, 0, 0}) && f.s.state(f.slot) == 1, "close rejected: still open");
    // a close sampled as the next token → the next round's row 0 has it as input
    m = f.round(kCloseId, {5, 6}, 3);
    CHECK(m == (std::vector<int>{0, 0, 0}) && f.s.state(f.slot) == 0, "close sampled: closed");
    // a close the server forced in place of the last token (spec_last): the next row has it as input
    Eng g;
    g.step(kLast, P);
    m = g.round(100, {101}, 2);  // emitted 101 + next (say 102): the server puts close in place of 102
    m = g.round(kCloseId, {1}, 2);
    CHECK(m == (std::vector<int>{0, 0}), "forced close: closed at its row");
    // forced tokens after the close (tool call opening): INJECT [last] + T, then the first draw from its last row
    g.step(kInject, {kCloseId, 10, 400});
    CHECK(g.first() == 0, "inject after a closed block: off");
    // forced tokens while open (no close among them): still open, not first
    Eng h;
    h.step(kLast, P);
    h.round(100, {}, 1);
    h.step(kInject, {101, 10, 400});
    CHECK(h.first() == 1, "inject inside an open block: open, close not masked");
    // thinking off: the prompt ends with <ctrl1><ctrl2>
    Eng k;
    k.step(kLast, {2, 7, kOpenId, kCloseId});
    CHECK(k.first() == 0, "thinking off: nothing masked");
    // a checkpoint restore: the next request's LAST decides, whatever the slot held
    k.step(kPrompt, {2, 7, 50});
    k.step(kLast, {kOpenId});
    CHECK(k.first() == 2, "restore + last row open: first");
    h.step(kLast, {5, 6});
    CHECK(h.first() == 0, "restore + a prompt not ending with open: off");
    // plain decoding: run(LAST) then run(DECODE) rows of the last token
    Eng d;
    d.step(kLast, P);
    CHECK(d.first() == 2, "plain: first");
    d.step(kDecode, {100});
    CHECK(d.first() == 1, "plain: open");
    d.step(kDecode, {kCloseId});
    CHECK(d.first() == 0, "plain: closed");
    d.step(kDecode, {kOpenId});
    CHECK(d.first() == 0, "plain: an open token after the close does not reopen (vLLM)");
    // VERIFY steps of tests leave the state
    d.step(kLast, P);
    d.step(kVerify, {kCloseId});
    CHECK(d.first() == 2, "verify kind: unchanged");
  }
  {  // random requests vs vLLM's rule
    std::mt19937 rng(12345);
    const int alpha[] = {kOpenId, kCloseId, 3, 248, 100, 101, 102, 103, 104};
    auto tok = [&] { return alpha[rng() % 9]; };
    long rows = 0, masked = 0;
    for (int it = 0; it < 20000; it++) {
      Eng e;
      e.slot = int(rng() % 8);
      std::vector<int> P;
      const int np = 1 + int(rng() % 4);
      for (int i = 0; i < np; i++) P.push_back(tok());
      if (rng() % 2) P.back() = kOpenId;
      if (rng() % 3 == 0) e.step(kPrompt, {1, 2, 3});  // an earlier chunk
      e.step(kLast, P);
      std::vector<int> O;
      {
        const auto want = vllm_rows(P, O, {});
        CHECK(e.first() == want[0], "it %d first %d vs %d", it, e.first(), want[0]);
      }
      int last = rng() % 4 ? tok() : 100;
      if (e.first() == 2 && last == kCloseId) last = 100;  // (the first token cannot be close)
      O.push_back(last);
      const bool plain = rng() % 4 == 0;
      for (int r = 0; r < 12; r++) {
        if (rng() % 10 == 0) {  // forced in place of the last token
          last = rng() % 2 ? kCloseId : tok();
          O.back() = last;
        }
        if (rng() % 12 == 0) {  // forced tokens after the last one (INJECT), the first draw after them
          std::vector<int> T{last};
          const int nt = 1 + int(rng() % 3);
          for (int i = 0; i < nt; i++) T.push_back(tok()), O.push_back(T.back());
          e.step(kInject, T);
          // the next row's input is T's last token, already an input: the draw's mode is the state; vLLM's row 0 input
          // = O.back() (T's last)
          const auto want = vllm_rows(P, O, {});
          CHECK(e.first() == want[0], "it %d inject %d vs %d", it, e.first(), want[0]);
          last = tok();
          O.push_back(last);
          continue;
        }
        if (plain) {  // run(DECODE): the row's input is last
          e.step(kDecode, {last});
          const auto want = vllm_rows(P, O, {});
          CHECK(e.first() == want[0], "it %d plain %d vs %d", it, e.first(), want[0]);
          rows++, masked += e.first() != 0;
          last = tok();
          O.push_back(last);
          continue;
        }
        std::vector<int> D;
        const int nd = int(rng() % 9);
        for (int i = 0; i < nd; i++) D.push_back(tok());
        const int acc = nd ? int(rng() % (nd + 1)) : 0;
        const auto m = e.round(last, D, acc + 1);
        const auto want = vllm_rows(P, O, D);
        CHECK(m == want, "it %d round %d: %s vs %s", it, r, str(m).c_str(), str(want).c_str());
        rows += long(m.size());
        for (int x : m) masked += x != 0;
        for (int i = 0; i < acc; i++) O.push_back(D[size_t(i)]);
        last = tok();
        O.push_back(last);
      }
    }
    std::printf("[strict] random: %ld rows, %ld masked, every mode == vLLM's rule\n", rows, masked);
  }
  if (bad) {
    std::printf("[strict] FAILED: %d checks\n", bad);
    return 1;
  }
  std::printf("[strict] all passed\n");
  return 0;
}

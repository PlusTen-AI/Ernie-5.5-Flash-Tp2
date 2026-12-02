// iface.h — the fixed engine interface's version and step kinds (docs/iface.md; the server's twin: server/iface.py).
// A binding returns kIface in init()'s facts; the server stops when it differs from its own. A kind says what rows a
// step holds; which kernels run them is the model binding's table (docs/iface.md §1.4), not the server's.
#pragma once

namespace PLUS_NS {

constexpr int kIface = 1;

enum StepKind : int {
  kPrompt = 0,  // fill: a prompt chunk that is not the prompt's last
  kLast = 1,    // step / run: a prompt's last rows (the first token comes from its last row)
  kInject = 2,  // fill / step: forced tokens (tool-call openings, a closed thinking)
  kDecode = 3,  // step / run: one row a sequence (plain decoding; tests: several rows on the decode kernels)
  kVerify = 4,  // step (tests): a verify step that keeps its records for commit(); spec_round uses it inside the engine
};
inline bool kind_ok(int k) { return k >= kPrompt && k <= kVerify; }
inline const char* kind_name(int k) {
  static const char* n[] = {"prompt", "last", "inject", "decode", "verify"};
  return kind_ok(k) ? n[k] : "?";
}

}  // namespace PLUS_NS

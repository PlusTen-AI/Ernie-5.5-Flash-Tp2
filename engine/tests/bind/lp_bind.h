// lp_bind.h — the optional iface call prompt_lp (docs/iface.md §1.2; kernels/lp/lp.h) in a model's binding
// (tests/bind/engine.cpp): lpb::def(m, [](int row0, const std::vector<int>& targets, int top) { return
// g_e->prompt_lp(row0, targets, top); }) — the engine's hook returns kernels/lp's LpOut; Python gets (lp [n], rank [n],
// ids [n · top], lps [n · top]). The GIL is released around the call (a collective: every rank makes it).
#pragma once
#include <torch/extension.h>

#include <tuple>
#include <utility>
#include <vector>

#include "kernels/lp/lp.h"

namespace PLUS_NS {
namespace lpb {

template <class F>
void def(py::module_& m, F f) {
  m.def("prompt_lp", [f](int row0, const std::vector<int>& targets, int top) {
    LpOut o = f(row0, targets, top);
    return std::make_tuple(std::move(o.lp), std::move(o.rank), std::move(o.ids), std::move(o.lps));
  }, py::arg("row0"), py::arg("targets"), py::arg("top"), py::call_guard<py::gil_scoped_release>());
}

}  // namespace lpb
}  // namespace PLUS_NS

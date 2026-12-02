// iface_bind.h — iface 1 pieces every model binding (tests/bind/engine.cpp) uses: init's cfg read from the Python
// dict (docs/iface.md §1.2), the facts dict, the kind check. Read the dict with the GIL held; release it around the GPU
// work (init: `py::gil_scoped_release` after read_cfg).
#pragma once
#include <torch/extension.h>

#include <map>
#include <string>

#include "core/iface.h"
#include "core/log.h"

namespace PLUS_NS {
namespace ifb {

struct Cfg {
  std::string model, table, head_ip, links;
  int rank = 0, world = 2, port = 0, slots = 1, max_rows = 1, logit_rows = 1;
  long ctx = 0;
  bool pool = false;
  bool draft = false;       // cfg.draft is not None: the drafter is declared at init
  std::string draft_kind;   // cfg.draft.kind (server/model.py DRAFTER)
  int draft_n = 0;          // cfg.draft.n (drafts a round)
  std::map<std::string, std::string> extra;  // cfg.extra, every value as str()
  std::string get(const std::string& k, const std::string& def = "") const {
    auto it = extra.find(k);
    return it == extra.end() ? def : it->second;
  }
};

inline Cfg read_cfg(const py::dict& d) {
  auto need = [&](const char* k) -> py::handle {
    if (!d.contains(k)) qlog::fail("init", "cfg without %s (iface %d: server/iface.py cfg)", k, kIface);
    return d[k];
  };
  Cfg c;
  c.model = need("model").cast<std::string>(), c.table = need("table").cast<std::string>();
  c.rank = need("rank").cast<int>(), c.world = need("world").cast<int>();
  c.head_ip = need("head_ip").cast<std::string>(), c.port = need("port").cast<int>();
  c.slots = need("slots").cast<int>(), c.ctx = need("ctx").cast<long>();
  c.max_rows = need("max_rows").cast<int>(), c.logit_rows = need("logit_rows").cast<int>();
  c.pool = need("pool").cast<bool>();
  c.links = d.contains("links") ? d["links"].cast<std::string>() : std::string();
  py::handle dr = need("draft");
  if (!dr.is_none()) {
    py::dict dd = py::reinterpret_borrow<py::dict>(dr);
    c.draft = true, c.draft_kind = dd["kind"].cast<std::string>(), c.draft_n = dd["n"].cast<int>();
  }
  if (d.contains("extra"))
    for (auto kv : py::reinterpret_borrow<py::dict>(d["extra"]))
      c.extra[py::str(kv.first).cast<std::string>()] = py::str(kv.second).cast<std::string>();
  if (c.rank < 0 || c.rank >= c.world) qlog::fail("init", "rank %d of world %d", c.rank, c.world);
  return c;
}

// init's facts (docs/iface.md §1.2); a binding adds its own keys to the returned dict
inline py::dict facts(int world, int vocab, int verify_rows, int drafts) {
  py::dict f;
  f["iface"] = kIface, f["world"] = world, f["vocab"] = vocab, f["verify_rows"] = verify_rows, f["drafts"] = drafts;
  return f;
}

// a call's kind must be one of `ok` (bit k = kind k)
inline void check_kind(int kind, unsigned ok, const char* call) {
  if (!kind_ok(kind) || !((ok >> kind) & 1u)) qlog::fail(call, "kind %d (%s) not taken here", kind, kind_name(kind));
}
constexpr unsigned kFillKinds = (1u << kPrompt) | (1u << kInject);
constexpr unsigned kStepKinds = (1u << kPrompt) | (1u << kLast) | (1u << kInject) | (1u << kDecode) | (1u << kVerify);
constexpr unsigned kRunKinds = (1u << kLast) | (1u << kDecode);

}  // namespace ifb
}  // namespace PLUS_NS

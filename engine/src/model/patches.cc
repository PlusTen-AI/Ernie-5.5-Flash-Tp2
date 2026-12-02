#include "model/patches.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <sstream>

#include "core/log.h"
#include "core/names.h"

namespace PLUS_NS::patch {

namespace {
struct Entry {
  int num;
  const char* name;
  bool on;
};

// a renamed patch's earlier name → its name (patches.def PLUS_PATCH_ALIAS)
const std::map<std::string, std::string>& aliases() {
  static const std::map<std::string, std::string> a = {
#define PLUS_PATCH(num, name, def, what)
#define PLUS_PATCH_ALIAS(old, name) {#old, #name},
#include "model/patches.def"
#undef PLUS_PATCH
#undef PLUS_PATCH_ALIAS
  };
  return a;
}

// the entry of a name (or of an old name); nullptr: unknown
Entry* find(std::map<int, Entry>& m, const std::string& name) {
  for (auto& [k, e] : m)
    if (name == e.name) return &e;
  auto it = aliases().find(name);
  if (it != aliases().end())
    for (auto& [k, e] : m)
      if (it->second == e.name) return &e;
  return nullptr;
}

std::map<int, Entry>& table() {
  static std::map<int, Entry> t = [] {
    std::map<int, Entry> m;
#define PLUS_PATCH(num, name, def, what) m[num] = Entry{num, #name, def};
#define PLUS_PATCH_ALIAS(old, name)
#include "model/patches.def"
#undef PLUS_PATCH
#undef PLUS_PATCH_ALIAS
    if (const char* env = std::getenv(PLUS_ENV("PATCHES"))) {
      std::istringstream is(env);
      std::string tok;
      while (std::getline(is, tok, ',')) {
        if (tok.empty()) continue;
        bool v = tok[0] != '-';
        std::string n = (tok[0] == '+' || tok[0] == '-') ? tok.substr(1) : tok;
        Entry* e = find(m, n);
        if (!e) qlog::fail("patch", "unknown patch: %s (" PLUS_ENV("PATCHES") ")", n.c_str());
        e->on = v;
      }
    }
    return m;
  }();
  return t;
}
}  // namespace

bool on(Id id) {
  auto& t = table();
  auto it = t.find(int(id));
  return it != t.end() && it->second.on;
}

void set(Id id, bool v) {
  auto& t = table();
  auto it = t.find(int(id));
  if (it == t.end()) qlog::fail("patch", "unknown patch number %d", int(id));
  it->second.on = v;
}

void set(const std::string& name, bool v) {
  Entry* e = find(table(), name);
  if (!e) qlog::fail("patch", "unknown patch: %s", name.c_str());
  e->on = v;
}

bool on(const std::string& name) {
  Entry* e = find(table(), name);
  if (!e) qlog::fail("patch", "unknown patch: %s", name.c_str());
  return e && e->on;
}

long hash() {
  unsigned long h = 1469598103934665603ull;
  for (auto& [k, e] : table()) h = (h ^ unsigned(2 * e.num + e.on)) * 1099511628211ull;
  return long(h);
}

std::string active() {
  std::string s;
  char buf[96];
  for (auto& [k, e] : table())
    if (e.on) {
      std::snprintf(buf, sizeof buf, "%sP%03d %s", s.empty() ? "" : ", ", e.num, e.name);
      s += buf;
    }
  return s.empty() ? "none" : s;
}

}  // namespace PLUS_NS::patch

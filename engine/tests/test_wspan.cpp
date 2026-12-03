// test_wspan.cpp — cluster.weights_on's spans over the link (core/weights.cc), on the host CPU (no GPU, no CUDA):
//   c++ -std=c++17 -O2 -DPLUS_NS=plus -DPLUS_ENVP=PT -I engine/src engine/tests/test_wspan.cpp engine/src/core/weights.cc \
//       -lpthread -o /tmp/tw
//   node with the checkpoint:  /tmp/tw serve   <dir> <table> <ip:port>          (serves until killed)
//   a node with it too:        /tmp/tw compare <dir> <table> <ip:port> <rank> [world]
// compare reads every tensor's slice of that rank twice — from this node's files and over the link — and checks the two
// byte for byte (read_many, the loader's own path; raw() too for the csf pairs and one tensor in 64), then prints the
// bytes and the time of each. Exit 0 = every byte the same.
#include <unistd.h>

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "core/names.h"
#include "core/weights.h"

using namespace PLUS_NS;

static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
  if (argc >= 5 && !std::strcmp(argv[1], "serve")) {
    setenv(PLUS_ENV("WEIGHTS_SERVE"), argv[4], 1);
    Weights w(argv[2], argv[3], 0);
    std::printf("serving %zu tensors of %s on %s\n", w.count(), argv[2], argv[4]);
    std::fflush(stdout);
    for (;;) pause();
  }
  if (argc < 6 || std::strcmp(argv[1], "compare")) {
    std::fprintf(stderr, "usage: %s serve <dir> <table> <ip:port> | compare <dir> <table> <ip:port> <rank> [world]\n",
                 argv[0]);
    return 2;
  }
  const int rank = std::atoi(argv[5]), world = argc > 6 ? std::atoi(argv[6]) : 2;
  unsetenv(PLUS_ENV("WEIGHTS_FROM"));
  Weights loc(argv[2], argv[3], rank, world);
  setenv(PLUS_ENV("WEIGHTS_FROM"), argv[4], 1);
  Weights rem(argv[2], argv[3], rank, world);
  const auto names = rem.names();
  constexpr uint64_t kBatch = uint64_t(4) << 30;  // compare in batches of ≤ 4 GiB a side
  uint64_t kept = 0, read_l = 0, read_r = 0, bad = 0, raws = 0;
  double tl = 0, tr = 0;
  for (size_t i = 0; i < names.size();) {
    std::vector<std::string> nb;
    uint64_t sum = 0;
    for (; i < names.size() && (nb.empty() || sum + loc.local_bytes(names[i]) <= kBatch); i++) {
      nb.push_back(names[i]);
      sum += loc.local_bytes(names[i]);
    }
    std::vector<std::vector<uint8_t>> a(nb.size()), b(nb.size());
    std::vector<Weights::Job> ja, jb;
    for (size_t k = 0; k < nb.size(); k++) {
      a[k].resize(loc.local_bytes(nb[k]));
      b[k].assign(a[k].size(), 0xA5);
      if (a[k].empty()) continue;
      ja.push_back({nb[k], a[k].data()});
      jb.push_back({nb[k], b[k].data()});
    }
    double t0 = now();
    read_l += loc.read_many(ja);
    double t1 = now();
    read_r += rem.read_many(jb);
    double t2 = now();
    tl += t1 - t0, tr += t2 - t1;
    for (size_t k = 0; k < nb.size(); k++) {
      kept += a[k].size();
      if (a[k] != b[k]) {
        if (bad++ < 20) std::printf("FAIL slice %s (%zu bytes)\n", nb[k].c_str(), a[k].size());
      }
      const bool csf = loc.info(nb[k]).tp.rfind("csf:", 0) == 0;
      if (csf || std::hash<std::string>{}(nb[k]) % 64 == 0) {
        raws++;
        if (loc.raw(nb[k]) != rem.raw(nb[k])) {
          if (bad++ < 20) std::printf("FAIL raw %s\n", nb[k].c_str());
        }
      }
    }
  }
  std::printf("%zu tensors · rank %d of %d · %.2f GiB kept · local %.2f GiB in %.1f s (%.2f GB/s) · link %.2f GiB in "
              "%.1f s (%.2f GB/s) · %llu raw checks · %s\n",
              names.size(), rank, world, kept / 1073741824.0, read_l / 1073741824.0, tl, read_l / tl / 1e9,
              read_r / 1073741824.0, tr, read_r / tr / 1e9, (unsigned long long)raws,
              bad ? "DIFFERENT" : "every byte the same");
  return bad ? 1 : 0;
}

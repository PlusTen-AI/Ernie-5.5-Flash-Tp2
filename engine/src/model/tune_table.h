// tune_table.h — ERNIE-5.5-Flash: P900 tune's table (core/tune.h), read by the build. The calls below are this model's
// linear calls and its single-weight e8b GEMM calls (no fused op: the plain forward) a rank makes (TP2) that a library
// family chooses for; tools/tune.py measures their same-bit candidates on one GPU with random weights and rewrites the
// rows after its mark (edit the calls only).
// PLUS_TUNE_CALL(name, lib, fmt, "parts", k, epi, "kinds", w12, split) — fields: tools/tune.py
PLUS_TUNE_CALL("router / compressor halves", lin, bf16, "256+256", 4096, f32, "dec", only, 2)
PLUS_TUNE_CALL("router / compressor", lin, bf16, "1024", 4096, f32, "pf", only, 0)
PLUS_TUNE_CALL("hca.q_down+kv", gemm, e8, "1536", 4096, bf16, "dec pf", -, 0)
PLUS_TUNE_CALL("hca.o_proj", gemm, e8, "4096", 4096, bf16, "dec pf", -, 0)
PLUS_TUNE_CALL("hca.q_up", gemm, e8, "16384", 1024, bf16, "pf", -, 0)
PLUS_TUNE_CALL("hca.gate / shared.down", gemm, e8, "4096", 1024, bf16, "dec pf", -, 0)
PLUS_TUNE_CALL("dsa.q_a+kv_a", gemm, e8, "1600", 4096, bf16, "dec pf", -, 0)
PLUS_TUNE_CALL("dsa.q_b / gate", gemm, e8, "8192", 1024, bf16, "dec pf", -, 0)
PLUS_TUNE_CALL("dsa.o_proj", gemm, e8, "4096", 8192, bf16, "dec pf", -, 0)
PLUS_TUNE_CALL("dense.gate_up", gemm, e8, "14336", 4096, bf16, "dec pf", -, 0)
PLUS_TUNE_CALL("dense.down", gemm, e8, "4096", 7168, bf16, "dec pf", -, 0)
PLUS_TUNE_CALL("moe.fc1 / shared.gate_up", gemm, e8, "2048", 4096, bf16, "dec pf", -, 0)
PLUS_TUNE_CALL("moe.fc2", gemm, e8, "4096", 2048, bf16, "dec pf", -, 0)
// rows — tools/tune.py on NVIDIA GB10 (family, fmt, n, k, epi, M lo, M hi, pick)
PLUS_TUNE(0, 3, 512, 4096, 0, 1, 8, 2)
PLUS_TUNE(0, 3, 512, 4096, 0, 49, 64, 2)
PLUS_TUNE(4, 4, 1536, 4096, 0, 129, 256, 35)
PLUS_TUNE(4, 4, 4096, 1024, 0, 129, 256, 35)
PLUS_TUNE(4, 4, 8192, 1024, 0, 65, 96, 21)
PLUS_TUNE(4, 4, 8192, 1024, 0, 97, 128, 22)
PLUS_TUNE(4, 4, 14336, 4096, 0, 129, 256, 50)
PLUS_TUNE(4, 4, 2048, 4096, 0, 257, 512, 50)
PLUS_TUNE(4, 4, 4096, 2048, 0, 129, 256, 40)

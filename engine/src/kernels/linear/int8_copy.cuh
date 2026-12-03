// int8_copy.cuh — the INT8 weight-only copy of a bf16 Lin (W8A16, group 32; kInt8Both / kInt8Only, linear.h): the
// quantizer that builds it at load on the GPU, and the operand conversion lin_kernel uses (format kInt8). A model
// setting, not a patch. Included by linear.cu inside its anonymous namespace.
//
// Format (fixed: the reference forward quantizes the same way). Per weight row, groups of 32 consecutive k:
//   scale = fp16(amax / 127)  (fp32 division, rounded to nearest; then to fp16, nearest)
//   q     = clamp(rint(w / float(scale)), −127, 127)  (fp32 division; rint = half to even)
//   amax 0, or a scale that rounds to 0 → scale 0, q 0 (the group contributes 0 either way).
// Layout per (16-row tile T, k32 block kb), as MXFP8's: 512 B, lane (g, t) at lane·16 = [row 16T+g, k 32kb+8t … +7 |
// row 16T+g+8, same k]; scales 32 B, fp16 of row 16T+g at 4g, of row 16T+g+8 at 4g+2. Padding rows: q 0, scale 0.
// Kernel arithmetic (lin_kernel, FMT kInt8): q → bf16 exactly (|q| ≤ 127: 7 significant bits), then per group an fp32
// MMA chain from 0 (k16 steps j = 0, 1 with the bf16 kernel's slot order), acc = fma(chain, float(scale), acc) over the
// groups in ascending k; the split8 K splits (from the shape, never from M) summed in order s = 0 … S−1.
#pragma once

namespace i8 {

constexpr int TB = 512, SB = 32;  // bytes per (tile, k32 block): weights, scales

// 4 int8 bytes (byte 0 = lowest k) → bf16x2 (k0, k1), (k2, k3), exactly: biased byte u = q + 128 as the low mantissa of
// 2^23 + u (fp32), minus 2^23 + 128 → q; its bf16 is the fp32's high half (q has ≤ 8 significant bits).
__device__ __forceinline__ void cvt4(uint32_t w, uint32_t& lo, uint32_t& hi) {
  const uint32_t v = w ^ 0x80808080u;
  const float f0 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7440)) - 8388736.f;
  const float f1 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7441)) - 8388736.f;
  const float f2 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7442)) - 8388736.f;
  const float f3 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7443)) - 8388736.f;
  lo = __byte_perm(__float_as_uint(f0), __float_as_uint(f1), 0x7632);
  hi = __byte_perm(__float_as_uint(f2), __float_as_uint(f3), 0x7632);
}

// one thread per (row, group): w bf16 [n, k] row-major → q (kernel layout), sc (fp16, kernel layout); q / sc zeroed before
__global__ void quant_kernel(const bf16* __restrict__ w, uint8_t* __restrict__ q, __half* __restrict__ sc, int n, int k) {
  const int KB = k / 32;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(n) * KB) return;
  const int r = int(i / KB), kb = int(i % KB);
  const uint4* src = reinterpret_cast<const uint4*>(w + size_t(r) * k + size_t(kb) * 32);
  float v[32];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const uint4 u = src[j];
    const uint32_t p[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int e = 0; e < 4; e++) {
      v[8 * j + 2 * e] = __uint_as_float(p[e] << 16);
      v[8 * j + 2 * e + 1] = __uint_as_float(p[e] & 0xFFFF0000u);
    }
  }
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(v[j]));
  const __half s = __float2half_rn(__fdiv_rn(amax, 127.f));
  const float sf = __half2float(s);
  const int T = r / 16, g = r % 16 & 7, h = r % 16 >> 3;
  uint8_t* blk = q + (size_t(T) * KB + kb) * TB;
#pragma unroll
  for (int t = 0; t < 4; t++) {
    uint32_t wd[2] = {0, 0};
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const int qi = sf > 0.f ? int(fminf(fmaxf(rintf(__fdiv_rn(v[8 * t + e], sf)), -127.f), 127.f)) : 0;
      wd[e >> 2] |= uint32_t(qi & 0xFF) << (8 * (e & 3));
    }
    *reinterpret_cast<uint2*>(blk + (g * 4 + t) * 16 + h * 8) = make_uint2(wd[0], wd[1]);
  }
  sc[(size_t(T) * KB + kb) * 16 + 2 * g + h] = s;
}

// Builds L's INT8 copy from the bf16 rows w [n, k] (host, row-major): uploaded once to a temporary device buffer,
// quantized there.
void build(Lin& L, const uint8_t* w) {
  const int n = L.n, k = L.k, KB = k / 32;
  if (k % 128) qlog::fail("linear", "int8: K %d is not a multiple of 128", k);
  const size_t qb = size_t(L.npad) * k, sb = size_t(L.npad / 16) * KB * SB;
  CUDA_CHECK(cudaMalloc(&L.q8, qb));
  CUDA_CHECK(cudaMalloc(&L.q8s, sb));
  CUDA_CHECK(cudaMemset(L.q8, 0, qb));
  CUDA_CHECK(cudaMemset(L.q8s, 0, sb));
  bf16* tmp = nullptr;
  CUDA_CHECK(cudaMalloc(&tmp, size_t(n) * k * 2));
  CUDA_CHECK(cudaMemcpy(tmp, w, size_t(n) * k * 2, cudaMemcpyHostToDevice));
  const int64_t th = int64_t(n) * KB;
  quant_kernel<<<unsigned((th + 255) / 256), 256>>>(tmp, L.q8, reinterpret_cast<__half*>(L.q8s), n, k);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaFree(tmp));
}

}  // namespace i8

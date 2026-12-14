// SPDX-License-Identifier: MIT

#include "smaugt_gpu_api.h"

extern "C" {
#include "ciphertext.h"
#include "dg.h"
#include "fips202.h"
#include "hash.h"
#include "hwt.h"
#include "indcpa.h"
#include "key.h"
#include "pack.h"
#include "verify.h"
}

#include <cuda_runtime.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct smaugt_gpu_context {
    int device;
    cudaStream_t stream;
    int16_t *d_a;
    int16_t *d_b;
    int16_t *d_out;
    int16_t *d_a_cache;
    uint8_t *d_a_cache_seeds;
    uint8_t *d_a_cache_refresh;
    uint8_t *d_bytes_in;
    uint8_t *d_bytes_out;
    uint8_t *d_scratch;
    int16_t *d_product_scratch;
    size_t byte_in_capacity;
    size_t byte_out_capacity;
    size_t scratch_capacity;
    size_t product_capacity;
    size_t capacity;
    size_t a_cache_capacity;
    size_t a_cache_batch_capacity;
    size_t a_cache_batch;
    int use_o1_matrix;
    int use_o2_stream;
    int use_o3_hash_split;
    int use_o4_vec_toom;
    int use_o5_matrix_residency;
    /* Arithmetic-factor controls used by the controlled ablation.  The
     * default values are the original B0 schoolbook and the run-time O4
     * switch respectively; the explicit setters below select the four
     * combinations without changing the public KEM contract. */
    int matrix_product_mode;
    int vector_product_mode;
    int a_cache_valid;
    char error[256];
};

enum {
    SMAUGT_PRODUCT_FUSED_SCHOOLBOOK = 0,
    SMAUGT_PRODUCT_UNFUSED_SCHOOLBOOK = 1,
    SMAUGT_PRODUCT_UNFUSED_TOOM = 2,
    SMAUGT_PRODUCT_FUSED_TOOM = 3
};

__constant__ unsigned smaugt_keccak_rho[25] = {
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43,
    25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14};

__constant__ uint64_t smaugt_keccak_rc[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL,
    0x800000000000808aULL, 0x8000000080008000ULL,
    0x000000000000808bULL, 0x0000000080000001ULL,
    0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008aULL, 0x0000000000000088ULL,
    0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL,
    0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL,
    0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL,
    0x0000000080000001ULL, 0x8000000080008008ULL};

static int set_error(smaugt_gpu_context *ctx, cudaError_t err,
                     const char *where) {
    if (ctx != NULL) {
        snprintf(ctx->error, sizeof(ctx->error), "%s: %s", where,
                 cudaGetErrorString(err));
    }
    return -1;
}

static int check(smaugt_gpu_context *ctx, cudaError_t err, const char *where) {
    return err == cudaSuccess ? 0 : set_error(ctx, err, where);
}

static __device__ __forceinline__ int16_t wrap16(uint32_t x) {
    return (int16_t)(uint16_t)x;
}

static __device__ __forceinline__ uint64_t rol64(uint64_t x, unsigned n) {
    return n == 0 ? x : (x << n) | (x >> (64 - n));
}

static __device__ uint64_t load64le(const uint8_t *p);
static __device__ void store64le(uint8_t *p, uint64_t v);

static __device__ void keccak_f1600(uint64_t s[25]) {
    for (unsigned round = 0; round < 24; ++round) {
        uint64_t c[5], d[5], a[25], b[25];
        for (unsigned x = 0; x < 5; ++x)
            c[x] = s[x] ^ s[x + 5] ^ s[x + 10] ^ s[x + 15] ^ s[x + 20];
        for (unsigned x = 0; x < 5; ++x)
            d[x] = c[(x + 4) % 5] ^ rol64(c[(x + 1) % 5], 1);
        for (unsigned y = 0; y < 5; ++y)
            for (unsigned x = 0; x < 5; ++x)
                a[y * 5 + x] = s[y * 5 + x] ^ d[x];
        for (unsigned y = 0; y < 5; ++y)
            for (unsigned x = 0; x < 5; ++x) {
                unsigned nx = y;
                unsigned ny = (2 * x + 3 * y) % 5;
                b[ny * 5 + nx] =
                    rol64(a[y * 5 + x], smaugt_keccak_rho[y * 5 + x]);
            }
        for (unsigned y = 0; y < 5; ++y)
            for (unsigned x = 0; x < 5; ++x)
                s[y * 5 + x] = b[y * 5 + x] ^
                    ((~b[y * 5 + ((x + 1) % 5)]) &
                     b[y * 5 + ((x + 2) % 5)]);
        s[0] ^= smaugt_keccak_rc[round];
    }
}

static __device__ uint64_t load64le(const uint8_t *p) {
    uint64_t v = 0;
    for (unsigned i = 0; i < 8; ++i)
        v |= (uint64_t)p[i] << (8 * i);
    return v;
}

static __device__ void store64le(uint8_t *p, uint64_t v) {
    for (unsigned i = 0; i < 8; ++i) {
        p[i] = (uint8_t)v;
        v >>= 8;
    }
}

static __device__ void shake256_device(uint8_t *out, size_t outlen,
                                       const uint8_t *in, size_t inlen) {
    const unsigned rate = 136;
    uint64_t s[25] = {0};
    while (inlen >= rate) {
        for (unsigned i = 0; i < rate / 8; ++i)
            s[i] ^= load64le(in + 8 * i);
        keccak_f1600(s);
        in += rate;
        inlen -= rate;
    }
    uint8_t block[136] = {0};
    for (size_t i = 0; i < inlen; ++i)
        block[i] = in[i];
    block[inlen] ^= 0x1f;
    block[rate - 1] ^= 0x80;
    for (unsigned i = 0; i < rate / 8; ++i)
        s[i] ^= load64le(block + 8 * i);
    while (outlen != 0) {
        keccak_f1600(s);
        size_t take = outlen < rate ? outlen : rate;
        for (size_t i = 0; i < take / 8; ++i)
            store64le(out + 8 * i, s[i]);
        for (size_t i = (take / 8) * 8; i < take; ++i)
            out[i] = (uint8_t)(s[i / 8] >> (8 * (i % 8)));
        out += take;
        outlen -= take;
    }
}

static __device__ void shake128_device(uint8_t *out, size_t outlen,
                                       const uint8_t *in, size_t inlen) {
    const unsigned rate = 168;
    uint64_t s[25] = {0};
    while (inlen >= rate) {
        for (unsigned i = 0; i < rate / 8; ++i)
            s[i] ^= load64le(in + 8 * i);
        keccak_f1600(s);
        in += rate;
        inlen -= rate;
    }
    uint8_t block[168] = {0};
    for (size_t i = 0; i < inlen; ++i)
        block[i] = in[i];
    block[inlen] ^= 0x1f;
    block[rate - 1] ^= 0x80;
    for (unsigned i = 0; i < rate / 8; ++i)
        s[i] ^= load64le(block + 8 * i);
    while (outlen != 0) {
        keccak_f1600(s);
        size_t take = outlen < rate ? outlen : rate;
        for (size_t i = 0; i < take / 8; ++i)
            store64le(out + 8 * i, s[i]);
        for (size_t i = (take / 8) * 8; i < take; ++i)
            out[i] = (uint8_t)(s[i / 8] >> (8 * (i % 8)));
        out += take;
        outlen -= take;
    }
}

static __device__ void sha3_512_device(uint8_t out[64], const uint8_t *in,
                                       size_t inlen) {
    const unsigned rate = 72;
    uint64_t s[25] = {0};
    while (inlen >= rate) {
        for (unsigned i = 0; i < rate / 8; ++i)
            s[i] ^= load64le(in + 8 * i);
        keccak_f1600(s);
        in += rate;
        inlen -= rate;
    }
    uint8_t block[72] = {0};
    for (size_t i = 0; i < inlen; ++i)
        block[i] = in[i];
    block[inlen] ^= 0x06;
    block[rate - 1] ^= 0x80;
    for (unsigned i = 0; i < rate / 8; ++i)
        s[i] ^= load64le(block + 8 * i);
    keccak_f1600(s);
    for (unsigned i = 0; i < 8; ++i)
        store64le(out + 8 * i, s[i]);
}

static __device__ void sha3_256_device(uint8_t out[32], const uint8_t *in,
                                       size_t inlen) {
    const unsigned rate = 136;
    uint64_t s[25] = {0};
    while (inlen >= rate) {
        for (unsigned i = 0; i < rate / 8; ++i)
            s[i] ^= load64le(in + 8 * i);
        keccak_f1600(s);
        in += rate;
        inlen -= rate;
    }
    uint8_t block[136] = {0};
    for (size_t i = 0; i < inlen; ++i)
        block[i] = in[i];
    block[inlen] ^= 0x06;
    block[rate - 1] ^= 0x80;
    for (unsigned i = 0; i < rate / 8; ++i)
        s[i] ^= load64le(block + 8 * i);
    keccak_f1600(s);
    for (unsigned i = 0; i < 4; ++i)
        store64le(out + 8 * i, s[i]);
}

static __device__ void hash_g_device(uint8_t out[64], const uint8_t *in1,
                                     size_t inlen1, const uint8_t *in2,
                                     size_t inlen2) {
    uint8_t joined[64];
    for (size_t i = 0; i < inlen1; ++i)
        joined[i] = in1[i];
    for (size_t i = 0; i < inlen2; ++i)
        joined[inlen1 + i] = in2[i];
    shake256_device(out, SMAUGT_DELTA_BYTES + SMAUGT_CRYPTO_BYTES,
                    joined, inlen1 + inlen2);
}

static __device__ int16_t unpack_q_coeff(const uint8_t *buf, unsigned index) {
    const unsigned bits = SMAUGT_LOG_Q;
    const unsigned bit = index * bits;
    const unsigned byte = bit >> 3;
    const unsigned shift = bit & 7;
    uint32_t word = 0;
    for (unsigned i = 0; i < 4 && byte + i < SMAUGT_PKPOLY_BYTES; ++i)
        word |= (uint32_t)buf[byte + i] << (8 * i);
    return (int16_t)(((word >> shift) & ((1u << bits) - 1u))
                     << (16 - bits));
}

__global__ static void expand_a_kernel(int16_t *out, const uint8_t *seeds,
                                       size_t seed_stride, size_t batch,
                                       const uint8_t *refresh) {
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t entries = batch * SMAUGT_K * SMAUGT_K;
    if (id >= entries)
        return;
    size_t instance = id / (SMAUGT_K * SMAUGT_K);
    if (refresh != NULL && refresh[instance] == 0)
        return;
    unsigned rem = (unsigned)(id % (SMAUGT_K * SMAUGT_K));
    unsigned row = rem / SMAUGT_K;
    unsigned col = rem % SMAUGT_K;
    uint8_t extseed[SMAUGT_PKSEED_BYTES + 2];
    for (unsigned i = 0; i < SMAUGT_PKSEED_BYTES; ++i)
        extseed[i] = seeds[instance * seed_stride + i];
    extseed[SMAUGT_PKSEED_BYTES] = (uint8_t)row;
    extseed[SMAUGT_PKSEED_BYTES + 1] = (uint8_t)col;
    uint8_t buf[SMAUGT_PKPOLY_BYTES];
    shake128_device(buf, SMAUGT_PKPOLY_BYTES, extseed,
                    SMAUGT_PKSEED_BYTES + 2);
    int16_t *dst = out + id * SMAUGT_N;
    for (unsigned i = 0; i < SMAUGT_N; ++i)
        dst[i] = unpack_q_coeff(buf, i);
}

__device__ static void expand_r_one(int16_t *dst, const uint8_t *seed,
                                    unsigned vector) {
    uint8_t extseed[SMAUGT_DELTA_BYTES + 1];
    for (unsigned i = 0; i < SMAUGT_DELTA_BYTES; ++i)
        extseed[i] = seed[i];
    extseed[SMAUGT_DELTA_BYTES] = (uint8_t)vector;
    uint8_t buf[SMAUGT_CBDSEED_BYTES];
    shake256_device(buf, SMAUGT_CBDSEED_BYTES, extseed,
                    SMAUGT_DELTA_BYTES + 1);
#if SMAUGT_MODE == SMAUGT_MODE3
    for (unsigned i = 0; i < SMAUGT_N; ++i) {
        unsigned bit = 2 * i;
        unsigned word = (unsigned)buf[bit >> 3] |
                        ((unsigned)buf[(bit >> 3) + 1] << 8);
        dst[i] = (int16_t)((word >> (bit & 7)) & 1u) -
                 (int16_t)((word >> ((bit & 7) + 1)) & 1u);
    }
#elif SMAUGT_MODE == SMAUGT_MODE1 || SMAUGT_MODE == SMAUGT_MODET
    for (unsigned i = 0; i < SMAUGT_N / 8; ++i) {
        uint32_t t = (uint32_t)buf[3 * i] |
                     ((uint32_t)buf[3 * i + 1] << 8) |
                     ((uint32_t)buf[3 * i + 2] << 16);
        uint32_t d = t & 0x00249249u;
        d &= (t >> 1) & 0x00249249u;
        uint32_t s = (t >> 2) & 0x00249249u;
        for (unsigned j = 0; j < 8; ++j) {
            int16_t a = (int16_t)((d >> (3 * j)) & 1u);
            int16_t sign = (int16_t)((s >> (3 * j)) & 1u);
            dst[8 * i + j] = a ? (sign ? -1 : 1) : 0;
        }
    }
#else
    for (unsigned i = 0; i < SMAUGT_N / 8; ++i) {
        uint32_t t = (uint32_t)buf[4 * i] |
                     ((uint32_t)buf[4 * i + 1] << 8) |
                     ((uint32_t)buf[4 * i + 2] << 16) |
                     ((uint32_t)buf[4 * i + 3] << 24);
        uint32_t d = t & 0x11111111u;
        d |= (t >> 1) & 0x11111111u;
        d &= (t >> 2) & 0x11111111u;
        uint32_t s = (t >> 3) & 0x11111111u;
        for (unsigned j = 0; j < 8; ++j) {
            int16_t a = (int16_t)((d >> (4 * j)) & 1u);
            int16_t sign = (int16_t)((s >> (4 * j)) & 1u);
            dst[8 * i + j] = a ? (sign ? -1 : 1) : 0;
        }
    }
#endif
}

__global__ static void expand_r_kernel(int16_t *out, const uint8_t *seeds,
                                       size_t seed_stride, size_t batch) {
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t entries = batch * SMAUGT_K;
    if (id >= entries)
        return;
    size_t instance = id / SMAUGT_K;
    unsigned vector = (unsigned)(id % SMAUGT_K);
    expand_r_one(out + id * SMAUGT_N, seeds + instance * seed_stride, vector);
}

__device__ static bool hwt_attempt(int16_t *dst, const uint8_t *seed,
                                   unsigned vector, unsigned attempt) {
    uint8_t extseed[SMAUGT_CRYPTO_BYTES + 2];
    for (unsigned i = 0; i < SMAUGT_CRYPTO_BYTES; ++i)
        extseed[i] = seed[i];
    extseed[SMAUGT_CRYPTO_BYTES] = (uint8_t)(vector * SMAUGT_K);
    extseed[SMAUGT_CRYPTO_BYTES + 1] = (uint8_t)attempt;
    uint8_t random[SMAUGT_HWTSEEDBYTES + SMAUGT_N / 4];
    shake256_device(random, sizeof(random), extseed, sizeof(extseed));
    int16_t si[SMAUGT_N];
    unsigned next = SMAUGT_N;
    for (unsigned i = 0; i < SMAUGT_N; ++i) {
        uint16_t x = (uint16_t)random[2 * i] |
                     ((uint16_t)random[2 * i + 1] << 8);
        uint16_t range = (uint16_t)(SMAUGT_N - i);
        uint16_t threshold = (uint16_t)(65536u % range);
        uint32_t product = (uint32_t)x * range;
        uint16_t low = (uint16_t)product;
        while (low < threshold) {
            if (next >= SMAUGT_HWTSEEDBYTES / 2)
                return false;
            x = (uint16_t)random[2 * next] |
                ((uint16_t)random[2 * next + 1] << 8);
            ++next;
            product = (uint32_t)x * range;
            low = (uint16_t)product;
        }
        si[i] = (int16_t)(product >> 16);
    }
    const uint8_t *sign = random + SMAUGT_HWTSEEDBYTES;
    int16_t c0 = SMAUGT_N - SMAUGT_HS;
    for (unsigned i = 0; i < SMAUGT_N; ++i) {
        int16_t t0 = (int16_t)((si[i] - c0) >> 15);
        c0 = (int16_t)(c0 + t0);
        int16_t present = (int16_t)(1 + t0);
        unsigned sign_index = (((i >> 4) >> 3) << 4) + (i & 0x0f);
        unsigned sign_shift = (i >> 4) & 7;
        int16_t selected_sign =
            (int16_t)((((sign[sign_index] >> sign_shift) << 1) & 2) - 1);
        dst[i] = (int16_t)((-present) & selected_sign);
    }
    return true;
}

__global__ static void expand_s_kernel(int16_t *out, const uint8_t *seeds,
                                       size_t seed_stride, size_t batch) {
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t entries = batch * SMAUGT_K;
    if (id >= entries)
        return;
    size_t instance = id / SMAUGT_K;
    unsigned vector = (unsigned)(id % SMAUGT_K);
    int16_t *dst = out + id * SMAUGT_N;
    for (unsigned attempt = 0; attempt < 256; ++attempt)
        if (hwt_attempt(dst, seeds + instance * seed_stride, vector, attempt))
            return;
}

__device__ static void d_gaussian_one(int16_t *dst, const uint8_t *seed,
                                      unsigned vector) {
    uint8_t extseed[SMAUGT_CRYPTO_BYTES + 1];
    for (unsigned i = 0; i < SMAUGT_CRYPTO_BYTES; ++i)
        extseed[i] = seed[i];
    extseed[SMAUGT_CRYPTO_BYTES] = (uint8_t)(SMAUGT_K * vector);
    uint8_t buf[SMAUGT_DG_SMAUGT_SEED_LEN * 8];
    shake256_device(buf, sizeof(buf), extseed, sizeof(extseed));
    for (unsigned group = 0; group < SMAUGT_N / 64; ++group) {
        uint64_t x[10];
        for (unsigned lane = 0; lane < 10; ++lane) {
            x[lane] = 0;
            /* Match load64_littleendian() in the normative CPU reference:
             * each 80-byte chunk overwrites seed_temp[0..9], so only the
             * final chunk feeds group zero and the remaining groups are zero. */
            if (group == 0)
                for (unsigned byte = 0; byte < 8; ++byte)
                    x[lane] |= (uint64_t)buf[sizeof(buf) - 80 +
                                             byte * 10 + lane]
                               << (8 * byte);
        }
        uint64_t s0 =
            (x[0]&x[1]&x[2]&x[3]&x[4]&x[5]&x[7]&~x[8]) |
            (x[0]&x[3]&x[4]&x[5]&x[6]&x[8]) |
            (x[1]&x[3]&x[4]&x[5]&x[6]&x[8]) |
            (x[2]&x[3]&x[4]&x[5]&x[6]&x[8]) |
            (~x[2]&~x[3]&~x[6]&x[8]) | (~x[1]&~x[3]&~x[6]&x[8]) |
            (x[6]&x[7]&~x[8]) | (~x[5]&~x[6]&x[8]) |
            (~x[4]&~x[6]&x[8]) | (~x[7]&x[8]);
        uint64_t s1 = (x[1]&x[2]&x[4]&x[5]&x[7]&x[8]) |
                      (x[3]&x[4]&x[5]&x[7]&x[8]) |
                      (x[6]&x[7]&x[8]);
        for (unsigned k = 0; k < 64; ++k) {
            uint16_t value = (uint16_t)(((s0 >> k) & 1u) |
                                        (((s1 >> k) & 1u) << 1));
            uint16_t sign = (uint16_t)((x[9] >> k) & 1u);
            uint16_t signed_value =
                (uint16_t)((((uint16_t)(0u - sign)) ^ value) + sign);
            dst[group * 64 + k] = (int16_t)(uint16_t)(
                signed_value << SMAUGT_MODULUS_16_LOG_Q);
        }
    }
}

__global__ static void d_gaussian_kernel(int16_t *out, const uint8_t *seeds,
                                         size_t seed_stride, size_t batch) {
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t entries = batch * SMAUGT_K;
    if (id >= entries)
        return;
    size_t instance = id / SMAUGT_K;
    unsigned vector = (unsigned)(id % SMAUGT_K);
    d_gaussian_one(out + id * SMAUGT_N,
                   seeds + instance * seed_stride, vector);
}

__global__ static void shake256_batch_kernel(uint8_t *out, size_t out_stride,
                                             const uint8_t *in,
                                             size_t in_stride, size_t inlen,
                                             size_t outlen, size_t batch) {
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (id < batch)
        shake256_device(out + id * out_stride, outlen,
                        in + id * in_stride, inlen);
}

__global__ static void sha3_512_batch_kernel(uint8_t *out, size_t out_stride,
                                             const uint8_t *in,
                                             size_t in_stride, size_t inlen,
                                             size_t batch) {
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (id < batch)
        sha3_512_device(out + id * out_stride, in + id * in_stride, inlen);
}

__global__ static void sha3_256_batch_kernel(uint8_t *out, size_t out_stride,
                                             const uint8_t *in,
                                             size_t in_stride, size_t inlen,
                                             size_t batch) {
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (id < batch)
        sha3_256_device(out + id * out_stride, in + id * in_stride, inlen);
}

__global__ static void hash_g_batch_kernel(
    uint8_t *out, size_t out_stride, const uint8_t *in1, size_t in1_stride,
    size_t in1_len, const uint8_t *in2, size_t in2_stride, size_t in2_len,
    size_t batch) {
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (id < batch)
        hash_g_device(out + id * out_stride, in1 + id * in1_stride,
                      in1_len, in2 + id * in2_stride, in2_len);
}

/* O3: hash G directly into the two consumers of its 64-byte result.  The
 * intermediate expanded buffer used by the regular path is intentionally
 * absent; the two output slices retain the reference byte order. */
__global__ static void hash_g_split_batch_kernel(
    uint8_t *seed_out, size_t seed_stride, uint8_t *secret_out,
    size_t secret_stride, const uint8_t *in1, size_t in1_stride,
    size_t in1_len, const uint8_t *in2, size_t in2_stride, size_t in2_len,
    size_t batch) {
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (id < batch) {
        uint8_t expanded[SMAUGT_DELTA_BYTES + SMAUGT_CRYPTO_BYTES];
        hash_g_device(expanded, in1 + id * in1_stride, in1_len,
                      in2 + id * in2_stride, in2_len);
        uint8_t *seed = seed_out + id * seed_stride;
        uint8_t *secret = secret_out + id * secret_stride;
        for (unsigned i = 0; i < SMAUGT_DELTA_BYTES; ++i)
            seed[i] = expanded[i];
        for (unsigned i = 0; i < SMAUGT_CRYPTO_BYTES; ++i)
            secret[i] = expanded[SMAUGT_DELTA_BYTES + i];
    }
}

__global__ static void cbd_batch_kernel(int16_t *out, const uint8_t *buf,
                                        size_t stride, size_t batch, int eta) {
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= batch)
        return;
    const uint8_t *src = buf + id * stride;
    int16_t *dst = out + id * SMAUGT_N;
    for (unsigned i = 0; i < SMAUGT_N; ++i) {
        unsigned start = i * (unsigned)(2 * eta);
        int16_t a = 0, b = 0;
        for (int j = 0; j < eta; ++j) {
            unsigned abit = start + (unsigned)j;
            unsigned bbit = start + (unsigned)eta + (unsigned)j;
            a += (src[abit >> 3] >> (abit & 7)) & 1u;
            b += (src[bbit >> 3] >> (bbit & 7)) & 1u;
        }
        dst[i] = a - b;
    }
}

__global__ static void aos_soa_kernel(uint8_t *out, const uint8_t *in,
                                      size_t item_bytes, size_t batch,
                                      bool to_soa) {
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = item_bytes * batch;
    if (id >= total)
        return;
    size_t instance = id / item_bytes;
    size_t byte = id % item_bytes;
    size_t soa_index = byte * batch + instance;
    if (to_soa)
        out[soa_index] = in[id];
    else
        out[id] = in[soa_index];
}

/* One block serializes one polynomial. Assigning complete output bytes to
 * threads avoids atomics and handles all SMAUG-T bit widths uniformly. */
__global__ static void pack_poly_kernel(
    uint8_t *out, size_t byte_stride, size_t byte_offset,
    const int16_t *in, size_t coeff_stride, unsigned polys_per_instance,
    unsigned bits, unsigned input_shift, size_t batch) {
    size_t poly_id = (size_t)blockIdx.x;
    size_t instance = poly_id / polys_per_instance;
    unsigned poly_index = (unsigned)(poly_id % polys_per_instance);
    if (instance >= batch)
        return;
    const size_t bytes_per_poly = (size_t)bits * SMAUGT_N / 8;
    const int16_t *src = in + instance * coeff_stride +
                         (size_t)poly_index * SMAUGT_N;
    uint8_t *dst = out + instance * byte_stride + byte_offset +
                   (size_t)poly_index * bytes_per_poly;
    const uint16_t mask = (uint16_t)((1u << bits) - 1u);
    for (size_t byte = threadIdx.x; byte < bytes_per_poly;
         byte += blockDim.x) {
        uint8_t value = 0;
        for (unsigned lane = 0; lane < 8; ++lane) {
            size_t source_bit = byte * 8 + lane;
            unsigned coeff = (unsigned)(source_bit / bits);
            unsigned coeff_bit = (unsigned)(source_bit % bits);
            uint16_t encoded =
                (uint16_t)(((uint16_t)src[coeff] >> input_shift) & mask);
            value |= (uint8_t)(((encoded >> coeff_bit) & 1u) << lane);
        }
        dst[byte] = value;
    }
}

/* Pack only for FO verification: compare the canonical byte encoding against
 * the received ciphertext and accumulate a per-instance mismatch.  No
 * re-encrypted ciphertext buffer is produced. */
__global__ static void pack_poly_compare_kernel(
    const uint8_t *target, size_t byte_stride, size_t byte_offset,
    const int16_t *in, size_t coeff_stride, unsigned polys_per_instance,
    unsigned bits, unsigned input_shift, uint32_t *diff, size_t batch) {
    size_t poly_id = (size_t)blockIdx.x;
    size_t instance = poly_id / polys_per_instance;
    unsigned poly_index = (unsigned)(poly_id % polys_per_instance);
    if (instance >= batch)
        return;
    size_t bytes_per_poly = (size_t)bits * SMAUGT_N / 8;
    const int16_t *src = in + instance * coeff_stride +
                         (size_t)poly_index * SMAUGT_N;
    const uint8_t *dst = target + instance * byte_stride + byte_offset +
                         (size_t)poly_index * bytes_per_poly;
    const uint16_t mask = (uint16_t)((1u << bits) - 1u);
    for (size_t byte = threadIdx.x; byte < bytes_per_poly;
         byte += blockDim.x) {
        uint8_t value = 0;
        for (unsigned lane = 0; lane < 8; ++lane) {
            size_t source_bit = byte * 8 + lane;
            unsigned coeff = (unsigned)(source_bit / bits);
            unsigned coeff_bit = (unsigned)(source_bit % bits);
            uint16_t encoded =
                (uint16_t)(((uint16_t)src[coeff] >> input_shift) & mask);
            value |= (uint8_t)(((encoded >> coeff_bit) & 1u) << lane);
        }
        uint32_t mismatch = (uint32_t)(value ^ dst[byte]);
        atomicOr(diff + instance, mismatch);
    }
}

__global__ static void unpack_poly_kernel(
    int16_t *out, size_t coeff_stride, const uint8_t *in,
    size_t byte_stride, size_t byte_offset, unsigned polys_per_instance,
    unsigned bits, unsigned output_shift, size_t batch) {
    size_t poly_id = (size_t)blockIdx.x;
    size_t instance = poly_id / polys_per_instance;
    unsigned poly_index = (unsigned)(poly_id % polys_per_instance);
    if (instance >= batch)
        return;
    const size_t bytes_per_poly = (size_t)bits * SMAUGT_N / 8;
    const uint8_t *src = in + instance * byte_stride + byte_offset +
                         (size_t)poly_index * bytes_per_poly;
    int16_t *dst = out + instance * coeff_stride +
                   (size_t)poly_index * SMAUGT_N;
    for (unsigned coeff = threadIdx.x; coeff < SMAUGT_N;
         coeff += blockDim.x) {
        uint16_t value = 0;
        size_t first_bit = (size_t)coeff * bits;
        for (unsigned lane = 0; lane < bits; ++lane) {
            size_t source_bit = first_bit + lane;
            value |= (uint16_t)(((src[source_bit >> 3] >>
                                 (source_bit & 7)) & 1u) << lane);
        }
        dst[coeff] = (int16_t)(uint16_t)(value << output_shift);
    }
}

__global__ static void copy_public_seed_kernel(
    uint8_t *out, size_t out_stride, size_t out_offset, const uint8_t *in,
    size_t in_stride, size_t in_offset, size_t batch) {
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = batch * SMAUGT_PKSEED_BYTES;
    if (id >= total)
        return;
    size_t instance = id / SMAUGT_PKSEED_BYTES;
    size_t byte = id % SMAUGT_PKSEED_BYTES;
    out[instance * out_stride + out_offset + byte] =
        in[instance * in_stride + in_offset + byte];
}

__global__ static void compare_public_seed_kernel(
    uint8_t *refresh, const uint8_t *cached, const uint8_t *current,
    size_t current_stride, size_t current_offset, size_t batch) {
    size_t instance = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (instance >= batch)
        return;
    uint8_t diff = 0;
    const uint8_t *lhs = cached + instance * SMAUGT_PKSEED_BYTES;
    const uint8_t *rhs = current + instance * current_stride + current_offset;
    for (unsigned i = 0; i < SMAUGT_PKSEED_BYTES; ++i)
        diff |= (uint8_t)(lhs[i] ^ rhs[i]);
    refresh[instance] = (uint8_t)(diff != 0);
}

__global__ static void refresh_public_seed_kernel(
    uint8_t *cached, const uint8_t *current, size_t current_stride,
    size_t current_offset, const uint8_t *refresh, size_t batch) {
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = batch * SMAUGT_PKSEED_BYTES;
    if (id >= total)
        return;
    size_t instance = id / SMAUGT_PKSEED_BYTES;
    if (refresh[instance] == 0)
        return;
    size_t byte = id % SMAUGT_PKSEED_BYTES;
    cached[id] = current[instance * current_stride + current_offset + byte];
}

__global__ static void copy_segment_kernel(
    uint8_t *out, size_t out_stride, size_t out_offset, const uint8_t *in,
    size_t in_stride, size_t in_offset, size_t item_bytes, size_t batch) {
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = batch * item_bytes;
    if (id >= total)
        return;
    size_t instance = id / item_bytes;
    size_t byte = id % item_bytes;
    out[instance * out_stride + out_offset + byte] =
        in[instance * in_stride + in_offset + byte];
}

__global__ static void assemble_kem_secret_key_kernel(
    uint8_t *kem_secret_keys, const uint8_t *pke_secret_keys,
    const uint8_t *d, const uint8_t *public_keys, size_t batch) {
    size_t instance = (size_t)blockIdx.x;
    unsigned byte = threadIdx.x;
    if (instance >= batch)
        return;
    uint8_t *dst = kem_secret_keys + instance * SMAUGT_KEM_SECRETKEY_BYTES;
    if (byte < SMAUGT_PKE_SECRETKEY_BYTES)
        dst[byte] = pke_secret_keys[
            instance * SMAUGT_PKE_SECRETKEY_BYTES + byte];
    if (byte < SMAUGT_T_BYTES)
        dst[SMAUGT_PKE_SECRETKEY_BYTES + byte] =
            d[instance * SMAUGT_T_BYTES + byte];
    for (unsigned i = byte; i < SMAUGT_PUBLICKEY_BYTES; i += blockDim.x)
        dst[SMAUGT_PKE_SECRETKEY_BYTES + SMAUGT_T_BYTES + i] =
            public_keys[instance * SMAUGT_PUBLICKEY_BYTES + i];
}

__global__ static void verify_select_kernel(
    uint8_t *shared_secrets, const uint8_t *ciphertexts,
    const uint8_t *reencrypted, const uint8_t *primary,
    const uint8_t *fallback, size_t batch) {
    size_t instance = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (instance >= batch)
        return;
    uint32_t diff = 0;
    const uint8_t *ct = ciphertexts + instance * SMAUGT_CIPHERTEXT_BYTES;
    const uint8_t *check = reencrypted + instance * SMAUGT_CIPHERTEXT_BYTES;
    for (size_t i = 0; i < SMAUGT_CIPHERTEXT_BYTES; ++i)
        diff |= (uint32_t)(ct[i] ^ check[i]);
    uint8_t fail = (uint8_t)((diff | (0u - diff)) >> 31);
    uint8_t mask = (uint8_t)(0u - fail);
    const uint8_t *good = primary +
        instance * (SMAUGT_DELTA_BYTES + SMAUGT_CRYPTO_BYTES) +
        SMAUGT_DELTA_BYTES;
    const uint8_t *bad = fallback +
        instance * (SMAUGT_DELTA_BYTES + SMAUGT_CRYPTO_BYTES) +
        SMAUGT_DELTA_BYTES;
    uint8_t *dst = shared_secrets + instance * SMAUGT_CRYPTO_BYTES;
    for (unsigned i = 0; i < SMAUGT_CRYPTO_BYTES; ++i)
        dst[i] = (uint8_t)(good[i] ^ (mask & (good[i] ^ bad[i])));
}

__global__ static void verify_select_stream_kernel(
    uint8_t *shared_secrets, const uint32_t *diff,
    const uint8_t *primary, const uint8_t *fallback, size_t batch) {
    size_t instance = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (instance >= batch)
        return;
    uint32_t value = diff[instance];
    uint8_t fail = (uint8_t)((value | (0u - value)) >> 31);
    uint8_t mask = (uint8_t)(0u - fail);
    const uint8_t *good = primary +
        instance * (SMAUGT_DELTA_BYTES + SMAUGT_CRYPTO_BYTES) +
        SMAUGT_DELTA_BYTES;
    const uint8_t *bad = fallback +
        instance * (SMAUGT_DELTA_BYTES + SMAUGT_CRYPTO_BYTES) +
        SMAUGT_DELTA_BYTES;
    uint8_t *dst = shared_secrets + instance * SMAUGT_CRYPTO_BYTES;
    for (unsigned i = 0; i < SMAUGT_CRYPTO_BYTES; ++i)
        dst[i] = (uint8_t)(good[i] ^ (mask & (good[i] ^ bad[i])));
}

__global__ static void pack_secret_key_kernel(uint8_t *out,
                                              const int16_t *in,
                                              size_t batch) {
    size_t instance = (size_t)blockIdx.x;
    if (instance >= batch)
        return;
    const int16_t *src = in + instance * SMAUGT_K * SMAUGT_N;
    uint8_t *dst = out + instance * SMAUGT_PKE_SECRETKEY_BYTES;
    for (unsigned byte = threadIdx.x; byte < SMAUGT_PKE_SECRETKEY_BYTES;
         byte += blockDim.x) {
        unsigned coeff = 4 * byte;
        dst[byte] = (uint8_t)(((1 - src[coeff]) & 3) |
                     (((1 - src[coeff + 1]) & 3) << 2) |
                     (((1 - src[coeff + 2]) & 3) << 4) |
                     (((1 - src[coeff + 3]) & 3) << 6));
    }
}

__global__ static void unpack_secret_key_kernel(int16_t *out,
                                                const uint8_t *in,
                                                size_t batch) {
    size_t instance = (size_t)blockIdx.x;
    if (instance >= batch)
        return;
    int16_t *dst = out + instance * SMAUGT_K * SMAUGT_N;
    const uint8_t *src = in + instance * SMAUGT_PKE_SECRETKEY_BYTES;
    for (unsigned coeff = threadIdx.x; coeff < SMAUGT_K * SMAUGT_N;
         coeff += blockDim.x)
        dst[coeff] = (int16_t)(1 - ((src[coeff >> 2] >>
                                    (2 * (coeff & 3))) & 3u));
}

__global__ static void round_ciphertext_kernel(int16_t *coeffs,
                                               size_t elements,
                                               uint16_t add, uint16_t mask,
                                               unsigned shift) {
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (id < elements) {
        uint16_t value = (uint16_t)coeffs[id];
        coeffs[id] = (int16_t)(((value + add) & mask) >> shift);
    }
}

__global__ static void encode_message_kernel(int16_t *out,
                                             const uint8_t *messages,
                                             size_t batch) {
    size_t instance = (size_t)blockIdx.x;
    unsigned coeff = threadIdx.x;
    if (instance >= batch || coeff >= SMAUGT_N)
        return;
    const uint8_t *message = messages + instance * SMAUGT_MSG_BYTES;
#if SMAUGT_MODE == SMAUGT_MODET
    unsigned message_coeff = coeff & 127u;
    uint16_t bit = (message[message_coeff >> 3] >>
                    (message_coeff & 7)) & 1u;
    out[instance * SMAUGT_N + coeff] =
        (int16_t)(bit * SMAUGT_MODULUS_SCALED_Q_HALF);
#else
    uint16_t bit = (message[coeff >> 3] >> (coeff & 7)) & 1u;
    out[instance * SMAUGT_N + coeff] =
        (int16_t)(uint16_t)(bit << SMAUGT_MODULUS_16_LOG_T);
#endif
}

#if SMAUGT_MODE == SMAUGT_MODET
static __device__ uint16_t flipabs_device(uint16_t x) {
    int16_t r = (int16_t)(x - SMAUGT_MODULUS_SCALED_Q_HALF);
    int16_t m = (int16_t)(r >> 15);
    return (uint16_t)((r + m) ^ m);
}
#endif

__global__ static void decode_message_kernel(uint8_t *messages,
                                             const int16_t *in,
                                             size_t batch) {
    size_t instance = (size_t)blockIdx.x;
    unsigned byte = threadIdx.x;
    if (instance >= batch || byte >= SMAUGT_MSG_BYTES)
        return;
    const int16_t *src = in + instance * SMAUGT_N;
    uint8_t value = 0;
    for (unsigned lane = 0; lane < 8; ++lane) {
        unsigned coeff = 8 * byte + lane;
#if SMAUGT_MODE == SMAUGT_MODET
        uint16_t t = (uint16_t)(flipabs_device((uint16_t)src[coeff]) +
                                flipabs_device((uint16_t)src[coeff + 128]));
        t = (uint16_t)(t - SMAUGT_MODULUS_SCALED_Q_HALF);
        value |= (uint8_t)((t >> 15) << lane);
#else
        int16_t t = (int16_t)(src[coeff] + SMAUGT_DEC_ADD);
        t = (int16_t)(t >> SMAUGT_MODULUS_16_LOG_T);
        value |= (uint8_t)((t & 1) << lane);
#endif
    }
    messages[instance * SMAUGT_MSG_BYTES + byte] = value;
}

enum {
    TOOM_PART = SMAUGT_N / 4,
    TOOM_PRODUCT = 2 * TOOM_PART - 1,
    TOOM_POINTS = 7
};

static __device__ __forceinline__ void toom_evaluate(
    const int16_t *input, unsigned lane, uint16_t values[TOOM_POINTS]) {
    uint16_t r0 = (uint16_t)input[lane];
    uint16_t r1 = (uint16_t)input[lane + TOOM_PART];
    uint16_t r2 = (uint16_t)input[lane + 2 * TOOM_PART];
    uint16_t r3 = (uint16_t)input[lane + 3 * TOOM_PART];
    uint16_t r4 = (uint16_t)(r0 + r2);
    uint16_t r5 = (uint16_t)(r1 + r3);
    uint16_t r6 = (uint16_t)(r4 + r5);
    uint16_t r7 = (uint16_t)(r4 - r5);
    values[2] = r6;
    values[3] = r7;
    r4 = (uint16_t)(((r0 << 2) + r2) << 1);
    r5 = (uint16_t)((r1 << 2) + r3);
    r6 = (uint16_t)(r4 + r5);
    r7 = (uint16_t)(r4 - r5);
    values[4] = r6;
    values[5] = r7;
    r4 = (uint16_t)((r3 << 3) + (r2 << 2) + (r1 << 1) + r0);
    values[1] = r4;
    values[6] = r0;
    values[0] = r3;
}

static __device__ __forceinline__ void toom_evaluate_shifted(
    const int16_t *input, unsigned lane, unsigned shift,
    uint16_t values[TOOM_POINTS]) {
    int16_t s0 = (int16_t)(input[lane] >> shift);
    int16_t s1 = (int16_t)(input[lane + TOOM_PART] >> shift);
    int16_t s2 = (int16_t)(input[lane + 2 * TOOM_PART] >> shift);
    int16_t s3 = (int16_t)(input[lane + 3 * TOOM_PART] >> shift);
    uint16_t r0 = (uint16_t)s0;
    uint16_t r1 = (uint16_t)s1;
    uint16_t r2 = (uint16_t)s2;
    uint16_t r3 = (uint16_t)s3;
    uint16_t r4 = (uint16_t)(r0 + r2);
    uint16_t r5 = (uint16_t)(r1 + r3);
    uint16_t r6 = (uint16_t)(r4 + r5);
    uint16_t r7 = (uint16_t)(r4 - r5);
    values[2] = r6;
    values[3] = r7;
    r4 = (uint16_t)(((r0 << 2) + r2) << 1);
    r5 = (uint16_t)((r1 << 2) + r3);
    r6 = (uint16_t)(r4 + r5);
    r7 = (uint16_t)(r4 - r5);
    values[4] = r6;
    values[5] = r7;
    r4 = (uint16_t)((r3 << 3) + (r2 << 2) + (r1 << 1) + r0);
    values[1] = r4;
    values[6] = r0;
    values[0] = r3;
}

static __device__ __forceinline__ void toom_interpolate(
    uint16_t values[TOOM_POINTS]) {
    const uint16_t inv3 = 43691, inv9 = 36409, inv15 = 61167;
    uint16_t r0 = values[0], r1 = values[1], r2 = values[2];
    uint16_t r3 = values[3], r4 = values[4], r5 = values[5];
    uint16_t r6 = values[6];

    r1 = (uint16_t)(r1 + r4);
    r5 = (uint16_t)(r5 - r4);
    r3 = (uint16_t)((r3 - r2) >> 1);
    r4 = (uint16_t)(r4 - r0);
    r4 = (uint16_t)(r4 - (r6 << 6));
    r4 = (uint16_t)((r4 << 1) + r5);
    r2 = (uint16_t)(r2 + r3);
    r1 = (uint16_t)(r1 - (r2 << 6) - r2);
    r2 = (uint16_t)(r2 - r6);
    r2 = (uint16_t)(r2 - r0);
    r1 = (uint16_t)(r1 + 45 * r2);
    r4 = (uint16_t)(((r4 - (r2 << 3)) * (uint32_t)inv3) >> 3);
    r5 = (uint16_t)(r5 + r1);
    r1 = (uint16_t)(((r1 + (r3 << 4)) * (uint32_t)inv9) >> 1);
    r3 = (uint16_t)-(r3 + r1);
    r5 = (uint16_t)(((30 * r1 - r5) * (uint32_t)inv15) >> 2);
    r2 = (uint16_t)(r2 - r4);
    r1 = (uint16_t)(r1 - r5);

    values[0] = r6;
    values[1] = r5;
    values[2] = r4;
    values[3] = r3;
    values[4] = r2;
    values[5] = r1;
    values[6] = r0;
}

static __device__ __forceinline__ uint16_t toom_convolution_coefficient(
    const uint16_t *a, const uint16_t *b, unsigned coefficient) {
    unsigned first = coefficient < TOOM_PART ? 0 : coefficient - TOOM_PART + 1;
    unsigned last = coefficient < TOOM_PART ? coefficient : TOOM_PART - 1;
    uint32_t sum = 0;
    for (unsigned i = first; i <= last; ++i)
        sum += (uint32_t)a[i] * b[coefficient - i];
    return (uint16_t)sum;
}

/* Reproduce the CPU Toom-Cook implementation exactly, including its 16-bit
 * evaluation/interpolation wraparound. Algebraically replacing it with a
 * schoolbook convolution is not bit-identical for arbitrary int16_t inputs. */
__global__ static void poly_mul_kernel(int16_t *out, const int16_t *a,
                                       const int16_t *b, size_t batch) {
    const size_t instance = (size_t)blockIdx.x;
    const unsigned lane = threadIdx.x;
    if (instance >= batch || lane >= SMAUGT_N)
        return;

    const int16_t *ap = a + instance * SMAUGT_N;
    const int16_t *bp = b + instance * SMAUGT_N;
    __shared__ uint16_t eval_a[TOOM_POINTS][TOOM_PART];
    __shared__ uint16_t eval_b[TOOM_POINTS][TOOM_PART];
    __shared__ uint16_t products[TOOM_POINTS][TOOM_PRODUCT];
    __shared__ uint16_t coefficients[2 * SMAUGT_N];

    if (lane < TOOM_PART) {
        uint16_t av[TOOM_POINTS], bv[TOOM_POINTS];
        toom_evaluate(ap, lane, av);
        toom_evaluate(bp, lane, bv);
        for (unsigned point = 0; point < TOOM_POINTS; ++point) {
            eval_a[point][lane] = av[point];
            eval_b[point][lane] = bv[point];
        }
    }
    __syncthreads();

    for (unsigned task = lane; task < TOOM_POINTS * TOOM_PRODUCT;
         task += blockDim.x) {
        unsigned point = task / TOOM_PRODUCT;
        unsigned coefficient = task % TOOM_PRODUCT;
        products[point][coefficient] = toom_convolution_coefficient(
            eval_a[point], eval_b[point], coefficient);
    }
    __syncthreads();

    if (lane < TOOM_PRODUCT) {
        uint16_t values[TOOM_POINTS];
        for (unsigned point = 0; point < TOOM_POINTS; ++point)
            values[point] = products[point][lane];
        toom_interpolate(values);
        for (unsigned point = 0; point < TOOM_POINTS; ++point)
            products[point][lane] = values[point];
    }
    __syncthreads();

    for (unsigned coefficient = lane; coefficient < 2 * SMAUGT_N;
         coefficient += blockDim.x) {
        uint16_t sum = 0;
        for (unsigned point = 0; point < TOOM_POINTS; ++point) {
            int index = (int)coefficient - (int)(point * TOOM_PART);
            if (index >= 0 && index < TOOM_PRODUCT)
                sum = (uint16_t)(sum + products[point][index]);
        }
        coefficients[coefficient] = sum;
    }
    __syncthreads();

    uint16_t reduced = (uint16_t)(coefficients[lane] -
                                  coefficients[lane + SMAUGT_N]);
    out[instance * SMAUGT_N + lane] = (int16_t)reduced;
}

/* Fixed warp-cooperative exact Toom-Cook path.  Two warps evaluate the 64
 * coefficients, seven warps compute the seven point convolutions, and two
 * four-way subgroups per warp interpolate four coefficients at a time.  The
 * arithmetic deliberately uses the same uint16_t wraparound as the CPU
 * reference; only the data decomposition and synchronization are changed. */
__global__ static void poly_mul_kernel_exact_warp(
    int16_t *out, const int16_t *a, const int16_t *b, size_t batch) {
    const size_t instance = (size_t)blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    if (instance >= batch)
        return;

    const int16_t *ap = a + instance * SMAUGT_N;
    const int16_t *bp = b + instance * SMAUGT_N;
    __shared__ uint16_t eval_a[TOOM_POINTS][TOOM_PART];
    __shared__ uint16_t eval_b[TOOM_POINTS][TOOM_PART];
    __shared__ uint16_t products[TOOM_POINTS][TOOM_PRODUCT];

    if (warp < 2) {
        unsigned coefficient = warp * 32u + lane;
        if (coefficient < TOOM_PART) {
            uint16_t av[TOOM_POINTS], bv[TOOM_POINTS];
            toom_evaluate(ap, coefficient, av);
            toom_evaluate(bp, coefficient, bv);
            for (unsigned point = 0; point < TOOM_POINTS; ++point) {
                eval_a[point][coefficient] = av[point];
                eval_b[point][coefficient] = bv[point];
            }
        }
    }
    __syncthreads();

    if (warp < TOOM_POINTS) {
        unsigned point = warp;
        for (unsigned coefficient = lane; coefficient < TOOM_PRODUCT;
             coefficient += 32u) {
            products[point][coefficient] = toom_convolution_coefficient(
                eval_a[point], eval_b[point], coefficient);
        }
    }
    __syncthreads();

    if (warp < 2) {
        const unsigned subgroup = lane >> 3;
        const unsigned point_lane = lane & 7u;
        const unsigned leader = subgroup * 8u;
        for (unsigned round = 0; round < 16; ++round) {
            unsigned coefficient = warp * 64u + round * 4u + subgroup;
            uint16_t value = 0;
            if (coefficient < TOOM_PRODUCT && point_lane < TOOM_POINTS)
                value = products[point_lane][coefficient];
            uint16_t values[TOOM_POINTS];
            unsigned mask = 0xffffffffu;
            for (unsigned point = 0; point < TOOM_POINTS; ++point)
                values[point] = __shfl_sync(mask, value, leader + point);
            if (coefficient < TOOM_PRODUCT && point_lane == 0) {
                    toom_interpolate(values);
                    for (unsigned point = 0; point < TOOM_POINTS; ++point)
                        products[point][coefficient] = values[point];
            }
        }
    }
    __syncthreads();

    unsigned coefficient = tid;
    if (coefficient < SMAUGT_N) {
        uint16_t low = 0, high = 0;
        for (unsigned point = 0; point < TOOM_POINTS; ++point) {
            int low_index = (int)coefficient - (int)(point * TOOM_PART);
            int high_index = (int)(coefficient + SMAUGT_N) -
                             (int)(point * TOOM_PART);
            if (low_index >= 0 && low_index < TOOM_PRODUCT)
                low = (uint16_t)(low + products[point][low_index]);
            if (high_index >= 0 && high_index < TOOM_PRODUCT)
                high = (uint16_t)(high + products[point][high_index]);
        }
        out[instance * SMAUGT_N + coefficient] =
            (int16_t)(uint16_t)(low - high);
    }
}

static __device__ void poly_mul_reference_serial(int16_t *out,
                                                 const int16_t *a,
                                                 const int16_t *b,
    uint16_t eval_a[TOOM_POINTS][TOOM_PART],
    uint16_t eval_b[TOOM_POINTS][TOOM_PART],
    uint16_t products[TOOM_POINTS][TOOM_PRODUCT],
    uint16_t coefficients[2 * SMAUGT_N]) {
    for (unsigned i = 0; i < 2 * SMAUGT_N; ++i)
        coefficients[i] = 0;

    for (unsigned lane = 0; lane < TOOM_PART; ++lane) {
        uint16_t av[TOOM_POINTS], bv[TOOM_POINTS];
        toom_evaluate(a, lane, av);
        toom_evaluate(b, lane, bv);
        for (unsigned point = 0; point < TOOM_POINTS; ++point) {
            eval_a[point][lane] = av[point];
            eval_b[point][lane] = bv[point];
        }
    }
    for (unsigned point = 0; point < TOOM_POINTS; ++point)
        for (unsigned coefficient = 0; coefficient < TOOM_PRODUCT;
             ++coefficient)
            products[point][coefficient] = toom_convolution_coefficient(
                eval_a[point], eval_b[point], coefficient);
    for (unsigned coefficient = 0; coefficient < TOOM_PRODUCT;
         ++coefficient) {
        uint16_t values[TOOM_POINTS];
        for (unsigned point = 0; point < TOOM_POINTS; ++point)
            values[point] = products[point][coefficient];
        toom_interpolate(values);
        for (unsigned point = 0; point < TOOM_POINTS; ++point)
            products[point][coefficient] = values[point];
    }
    for (unsigned point = 0; point < TOOM_POINTS; ++point)
        for (unsigned coefficient = 0; coefficient < TOOM_PRODUCT;
             ++coefficient)
            coefficients[point * TOOM_PART + coefficient] = (uint16_t)(
                coefficients[point * TOOM_PART + coefficient] +
                products[point][coefficient]);
    for (unsigned coefficient = 0; coefficient < SMAUGT_N; ++coefficient)
        out[coefficient] = (int16_t)(uint16_t)(coefficients[coefficient] -
                                               coefficients[coefficient +
                                                            SMAUGT_N]);
}

__global__ static void poly_mul_serial_kernel(int16_t *out, const int16_t *a,
                                               const int16_t *b,
                                               size_t batch) {
    const size_t instance = (size_t)blockIdx.x;
    if (instance >= batch)
        return;
    __shared__ uint16_t eval_a[TOOM_POINTS][TOOM_PART];
    __shared__ uint16_t eval_b[TOOM_POINTS][TOOM_PART];
    __shared__ uint16_t products[TOOM_POINTS][TOOM_PRODUCT];
    __shared__ uint16_t coefficients[2 * SMAUGT_N];
    const int16_t *ap = a + instance * SMAUGT_N;
    const int16_t *bp = b + instance * SMAUGT_N;
    int16_t *dst = out + instance * SMAUGT_N;
    poly_mul_reference_serial(dst, ap, bp, eval_a, eval_b, products,
                              coefficients);
}

/* One block computes one output polynomial. This is the operator-level mode:
 * coefficients are parallelized within an instance, while instances are
 * parallelized across blocks. */
__global__ static void matrix_vec_kernel(int16_t *out, const int16_t *a,
                                         const int16_t *b, size_t batch,
                                         unsigned shift, int subtract,
                                         int transpose) {
    const size_t instance = (size_t)blockIdx.x / SMAUGT_K;
    const unsigned row = (unsigned)blockIdx.x % SMAUGT_K;
    const unsigned lane = threadIdx.x;
    if (instance >= batch || row >= SMAUGT_K || lane >= SMAUGT_N)
        return;

    const size_t a_base = instance * SMAUGT_K * SMAUGT_K * SMAUGT_N;
    const size_t b_base = instance * SMAUGT_K * SMAUGT_N;
    uint32_t total = 0;
    for (unsigned col = 0; col < SMAUGT_K; ++col) {
        unsigned matrix_row = transpose ? col : row;
        unsigned matrix_col = transpose ? row : col;
        const int16_t *ap = a + a_base +
                            (matrix_row * SMAUGT_K + matrix_col) * SMAUGT_N;
        const int16_t *bp = b + b_base + col * SMAUGT_N;
        uint32_t acc = 0;
        for (unsigned j = 0; j < SMAUGT_N; ++j) {
            unsigned idx = lane >= j ? lane - j : lane + SMAUGT_N - j;
            bool neg = j > lane;
            int16_t shifted = (int16_t)(ap[j] >> shift);
            uint16_t x = (uint16_t)shifted;
            uint16_t y = (uint16_t)bp[idx];
            uint32_t product = (uint32_t)x * (uint32_t)y;
            acc = (acc + (neg ? (uint32_t)(0u - product) : product)) & 0xffffu;
        }
        total = (total + acc) & 0xffffu;
    }

    int16_t *dst = out + instance * SMAUGT_K * SMAUGT_N + row * SMAUGT_N;
    uint16_t old = (uint16_t)dst[lane];
    uint16_t value = (uint16_t)(total << shift);
    dst[lane] = subtract ? wrap16((uint32_t)old - value)
                          : wrap16((uint32_t)old + value);
}

/* Materialized product kernels used only by the factorized ablation.  They
 * intentionally preserve the B0 block geometry (one block per ring product)
 * while writing a product tile to a reusable device buffer.  A following
 * reduction kernel performs the cross-component accumulation.  This makes
 * the arithmetic (schoolbook versus Toom--Cook) and the producer--consumer
 * fusion (materialized versus fused) independently measurable. */
__global__ static void matrix_product_schoolbook_kernel(
    int16_t *products, const int16_t *a, const int16_t *b, size_t batch,
    unsigned shift, int transpose) {
    const size_t task = (size_t)blockIdx.x;
    const size_t products_per_instance = (size_t)SMAUGT_K * SMAUGT_K;
    const size_t instance = task / products_per_instance;
    const size_t pair = task % products_per_instance;
    const unsigned row = (unsigned)(pair / SMAUGT_K);
    const unsigned col = (unsigned)(pair % SMAUGT_K);
    const unsigned lane = threadIdx.x;
    if (instance >= batch || lane >= SMAUGT_N)
        return;

    const unsigned matrix_row = transpose ? col : row;
    const unsigned matrix_col = transpose ? row : col;
    const size_t a_base = instance * SMAUGT_K * SMAUGT_K * SMAUGT_N;
    const size_t b_base = instance * SMAUGT_K * SMAUGT_N;
    const int16_t *ap = a + a_base +
                        (matrix_row * SMAUGT_K + matrix_col) * SMAUGT_N;
    const int16_t *bp = b + b_base + col * SMAUGT_N;
    uint32_t acc = 0;
    for (unsigned j = 0; j < SMAUGT_N; ++j) {
        unsigned idx = lane >= j ? lane - j : lane + SMAUGT_N - j;
        bool neg = j > lane;
        uint16_t x = (uint16_t)(int16_t)(ap[j] >> shift);
        uint16_t y = (uint16_t)bp[idx];
        uint32_t product = (uint32_t)x * (uint32_t)y;
        acc = (acc + (neg ? (uint32_t)(0u - product) : product)) & 0xffffu;
    }
    products[(task * SMAUGT_N) + lane] = (int16_t)(uint16_t)acc;
}

__global__ static void vector_product_schoolbook_kernel(
    int16_t *products, const int16_t *a, const int16_t *b, size_t batch,
    unsigned shift) {
    const size_t task = (size_t)blockIdx.x;
    const size_t instance = task / SMAUGT_K;
    const unsigned vector = (unsigned)(task % SMAUGT_K);
    const unsigned lane = threadIdx.x;
    if (instance >= batch || lane >= SMAUGT_N)
        return;
    const size_t base = instance * SMAUGT_K * SMAUGT_N +
                        (size_t)vector * SMAUGT_N;
    const int16_t *ap = a + base;
    const int16_t *bp = b + base;
    uint32_t acc = 0;
    for (unsigned j = 0; j < SMAUGT_N; ++j) {
        unsigned idx = lane >= j ? lane - j : lane + SMAUGT_N - j;
        bool neg = j > lane;
        uint16_t x = (uint16_t)(int16_t)(ap[j] >> shift);
        uint16_t y = (uint16_t)bp[idx];
        uint32_t product = (uint32_t)x * (uint32_t)y;
        acc = (acc + (neg ? (uint32_t)(0u - product) : product)) & 0xffffu;
    }
    products[(task * SMAUGT_N) + lane] = (int16_t)(uint16_t)acc;
}

__global__ static void matrix_product_toom_kernel(
    int16_t *products, const int16_t *a, const int16_t *b, size_t batch,
    unsigned shift, int transpose) {
    const size_t task = (size_t)blockIdx.x;
    const size_t products_per_instance = (size_t)SMAUGT_K * SMAUGT_K;
    const size_t instance = task / products_per_instance;
    const size_t pair = task % products_per_instance;
    const unsigned row = (unsigned)(pair / SMAUGT_K);
    const unsigned col = (unsigned)(pair % SMAUGT_K);
    const unsigned lane = threadIdx.x;
    if (instance >= batch || lane >= SMAUGT_N)
        return;

    const unsigned matrix_row = transpose ? col : row;
    const unsigned matrix_col = transpose ? row : col;
    const size_t a_base = instance * SMAUGT_K * SMAUGT_K * SMAUGT_N;
    const size_t b_base = instance * SMAUGT_K * SMAUGT_N;
    const int16_t *ap = a + a_base +
                        (matrix_row * SMAUGT_K + matrix_col) * SMAUGT_N;
    const int16_t *bp = b + b_base + col * SMAUGT_N;
    __shared__ uint16_t eval_a[TOOM_POINTS][TOOM_PART];
    __shared__ uint16_t eval_b[TOOM_POINTS][TOOM_PART];
    __shared__ uint16_t point_products[TOOM_POINTS][TOOM_PRODUCT];
    __shared__ uint16_t coefficients[2 * SMAUGT_N];

    if (lane < TOOM_PART) {
        uint16_t av[TOOM_POINTS], bv[TOOM_POINTS];
        toom_evaluate_shifted(ap, lane, shift, av);
        toom_evaluate(bp, lane, bv);
        for (unsigned point = 0; point < TOOM_POINTS; ++point) {
            eval_a[point][lane] = av[point];
            eval_b[point][lane] = bv[point];
        }
    }
    __syncthreads();

    for (unsigned task_id = lane; task_id < TOOM_POINTS * TOOM_PRODUCT;
         task_id += blockDim.x) {
        unsigned point = task_id / TOOM_PRODUCT;
        unsigned coefficient = task_id % TOOM_PRODUCT;
        point_products[point][coefficient] = toom_convolution_coefficient(
            eval_a[point], eval_b[point], coefficient);
    }
    __syncthreads();

    if (lane < TOOM_PRODUCT) {
        uint16_t values[TOOM_POINTS];
        for (unsigned point = 0; point < TOOM_POINTS; ++point)
            values[point] = point_products[point][lane];
        toom_interpolate(values);
        for (unsigned point = 0; point < TOOM_POINTS; ++point)
            point_products[point][lane] = values[point];
    }
    __syncthreads();

    for (unsigned coefficient = lane; coefficient < 2 * SMAUGT_N;
         coefficient += blockDim.x) {
        uint16_t sum = 0;
        for (unsigned point = 0; point < TOOM_POINTS; ++point) {
            int index = (int)coefficient - (int)(point * TOOM_PART);
            if (index >= 0 && index < TOOM_PRODUCT)
                sum = (uint16_t)(sum + point_products[point][index]);
        }
        coefficients[coefficient] = sum;
    }
    __syncthreads();
    if (lane < SMAUGT_N) {
        products[task * SMAUGT_N + lane] = (int16_t)(uint16_t)(
            coefficients[lane] - coefficients[lane + SMAUGT_N]);
    }
}

__global__ static void vector_product_toom_kernel(
    int16_t *products, const int16_t *a, const int16_t *b, size_t batch,
    unsigned shift) {
    const size_t task = (size_t)blockIdx.x;
    const size_t instance = task / SMAUGT_K;
    const unsigned vector = (unsigned)(task % SMAUGT_K);
    const unsigned lane = threadIdx.x;
    if (instance >= batch || lane >= SMAUGT_N)
        return;
    const size_t base = instance * SMAUGT_K * SMAUGT_N +
                        (size_t)vector * SMAUGT_N;
    const int16_t *ap = a + base;
    const int16_t *bp = b + base;
    __shared__ uint16_t eval_a[TOOM_POINTS][TOOM_PART];
    __shared__ uint16_t eval_b[TOOM_POINTS][TOOM_PART];
    __shared__ uint16_t point_products[TOOM_POINTS][TOOM_PRODUCT];
    __shared__ uint16_t coefficients[2 * SMAUGT_N];

    if (lane < TOOM_PART) {
        uint16_t av[TOOM_POINTS], bv[TOOM_POINTS];
        toom_evaluate_shifted(ap, lane, shift, av);
        toom_evaluate(bp, lane, bv);
        for (unsigned point = 0; point < TOOM_POINTS; ++point) {
            eval_a[point][lane] = av[point];
            eval_b[point][lane] = bv[point];
        }
    }
    __syncthreads();

    for (unsigned task_id = lane; task_id < TOOM_POINTS * TOOM_PRODUCT;
         task_id += blockDim.x) {
        unsigned point = task_id / TOOM_PRODUCT;
        unsigned coefficient = task_id % TOOM_PRODUCT;
        point_products[point][coefficient] = toom_convolution_coefficient(
            eval_a[point], eval_b[point], coefficient);
    }
    __syncthreads();

    if (lane < TOOM_PRODUCT) {
        uint16_t values[TOOM_POINTS];
        for (unsigned point = 0; point < TOOM_POINTS; ++point)
            values[point] = point_products[point][lane];
        toom_interpolate(values);
        for (unsigned point = 0; point < TOOM_POINTS; ++point)
            point_products[point][lane] = values[point];
    }
    __syncthreads();

    for (unsigned coefficient = lane; coefficient < 2 * SMAUGT_N;
         coefficient += blockDim.x) {
        uint16_t sum = 0;
        for (unsigned point = 0; point < TOOM_POINTS; ++point) {
            int index = (int)coefficient - (int)(point * TOOM_PART);
            if (index >= 0 && index < TOOM_PRODUCT)
                sum = (uint16_t)(sum + point_products[point][index]);
        }
        coefficients[coefficient] = sum;
    }
    __syncthreads();
    if (lane < SMAUGT_N) {
        products[task * SMAUGT_N + lane] = (int16_t)(uint16_t)(
            coefficients[lane] - coefficients[lane + SMAUGT_N]);
    }
}

__global__ static void matrix_product_reduce_kernel(
    int16_t *out, const int16_t *products, size_t batch, unsigned shift,
    int subtract) {
    const size_t block = (size_t)blockIdx.x;
    const size_t instance = block / SMAUGT_K;
    const unsigned row = (unsigned)(block % SMAUGT_K);
    const unsigned lane = threadIdx.x;
    if (instance >= batch || lane >= SMAUGT_N)
        return;
    uint16_t total = 0;
    const size_t product_base = (instance * SMAUGT_K * SMAUGT_K +
                                 (size_t)row * SMAUGT_K) * SMAUGT_N;
    for (unsigned col = 0; col < SMAUGT_K; ++col)
        total = (uint16_t)(total + (uint16_t)products[
            product_base + (size_t)col * SMAUGT_N + lane]);
    size_t output = (instance * SMAUGT_K + row) * SMAUGT_N + lane;
    uint16_t old = (uint16_t)out[output];
    uint16_t value = (uint16_t)(total << shift);
    out[output] = subtract ? wrap16((uint32_t)old - value)
                           : wrap16((uint32_t)old + value);
}

__global__ static void vector_product_reduce_kernel(
    int16_t *out, const int16_t *products, size_t batch, unsigned shift) {
    const size_t instance = (size_t)blockIdx.x;
    const unsigned lane = threadIdx.x;
    if (instance >= batch || lane >= SMAUGT_N)
        return;
    uint16_t total = 0;
    const size_t base = instance * SMAUGT_K * SMAUGT_N;
    for (unsigned vector = 0; vector < SMAUGT_K; ++vector)
        total = (uint16_t)(total + (uint16_t)products[
            base + (size_t)vector * SMAUGT_N + lane]);
    const size_t output = instance * SMAUGT_N + lane;
    out[output] = wrap16((uint32_t)(uint16_t)out[output] +
                         ((uint16_t)total << shift));
}

/* O1: fuse K Toom-Cook products with the matrix-vector accumulator.  One
 * block owns one output polynomial.  The product tile is reused for each
 * column and never written to global memory; only the final scaled/additive
 * result is stored. */
__global__ static void matrix_vec_toom_fused_kernel(
    int16_t *out, const int16_t *a, const int16_t *b, size_t batch,
    unsigned shift, int subtract, int transpose) {
    const size_t instance = (size_t)blockIdx.x / SMAUGT_K;
    const unsigned row = (unsigned)blockIdx.x % SMAUGT_K;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    if (instance >= batch || row >= SMAUGT_K || tid >= SMAUGT_N)
        return;

    __shared__ uint16_t eval_a[TOOM_POINTS][TOOM_PART];
    __shared__ uint16_t eval_b[TOOM_POINTS][TOOM_PART];
    __shared__ uint16_t products[TOOM_POINTS][TOOM_PRODUCT];
    __shared__ int16_t r_shared[SMAUGT_K][SMAUGT_N];
    const size_t a_base = instance * SMAUGT_K * SMAUGT_K * SMAUGT_N;
    const size_t b_base = instance * SMAUGT_K * SMAUGT_N;
    for (unsigned col = 0; col < SMAUGT_K; ++col)
        r_shared[col][tid] = b[b_base + col * SMAUGT_N + tid];
    __syncthreads();
    uint16_t total = 0;

    for (unsigned col = 0; col < SMAUGT_K; ++col) {
        unsigned matrix_row = transpose ? col : row;
        unsigned matrix_col = transpose ? row : col;
        const int16_t *ap = a + a_base +
                            (matrix_row * SMAUGT_K + matrix_col) * SMAUGT_N;
        const int16_t *bp = r_shared[col];

        if (warp < 2) {
            unsigned coefficient = warp * 32u + lane;
            if (coefficient < TOOM_PART) {
                uint16_t av[TOOM_POINTS], bv[TOOM_POINTS];
                toom_evaluate_shifted(ap, coefficient, shift, av);
                toom_evaluate(bp, coefficient, bv);
                for (unsigned point = 0; point < TOOM_POINTS; ++point) {
                    eval_a[point][coefficient] = av[point];
                    eval_b[point][coefficient] = bv[point];
                }
            }
        }
        __syncthreads();

        if (warp < TOOM_POINTS) {
            unsigned point = warp;
            for (unsigned coefficient = lane; coefficient < TOOM_PRODUCT;
                 coefficient += 32u)
                products[point][coefficient] = toom_convolution_coefficient(
                    eval_a[point], eval_b[point], coefficient);
        }
        __syncthreads();

        if (warp < 2) {
            unsigned subgroup = lane >> 3;
            unsigned point_lane = lane & 7u;
            unsigned leader = subgroup * 8u;
            for (unsigned round = 0; round < 16; ++round) {
                unsigned coefficient = warp * 64u + round * 4u + subgroup;
                uint16_t value = 0;
                if (coefficient < TOOM_PRODUCT && point_lane < TOOM_POINTS)
                    value = products[point_lane][coefficient];
                uint16_t values[TOOM_POINTS];
                for (unsigned point = 0; point < TOOM_POINTS; ++point)
                    values[point] = __shfl_sync(
                        0xffffffffu, value, leader + point);
                if (coefficient < TOOM_PRODUCT && point_lane == 0) {
                    toom_interpolate(values);
                    for (unsigned point = 0; point < TOOM_POINTS; ++point)
                        products[point][coefficient] = values[point];
                }
            }
        }
        __syncthreads();

        uint16_t low = 0, high = 0;
        for (unsigned point = 0; point < TOOM_POINTS; ++point) {
            int low_index = (int)tid - (int)(point * TOOM_PART);
            int high_index = (int)tid + SMAUGT_N -
                             (int)(point * TOOM_PART);
            if (low_index >= 0 && low_index < TOOM_PRODUCT)
                low = (uint16_t)(low + products[point][low_index]);
            if (high_index >= 0 && high_index < TOOM_PRODUCT)
                high = (uint16_t)(high + products[point][high_index]);
        }
        total = (uint16_t)(total + (uint16_t)(low - high));
        __syncthreads();
    }

    int16_t *dst = out + instance * SMAUGT_K * SMAUGT_N + row * SMAUGT_N;
    uint16_t old = (uint16_t)dst[tid];
    uint16_t value = (uint16_t)(total << shift);
    dst[tid] = subtract ? wrap16((uint32_t)old - value)
                         : wrap16((uint32_t)old + value);
}

__global__ static void vec_vec_kernel(int16_t *out, const int16_t *a,
                                      const int16_t *b, size_t batch,
                                      unsigned shift) {
    size_t instance = (size_t)blockIdx.x;
    unsigned lane = threadIdx.x;
    if (instance >= batch || lane >= SMAUGT_N)
        return;
    size_t base = instance * SMAUGT_K * SMAUGT_N;
    uint32_t total = 0;
    for (unsigned vector = 0; vector < SMAUGT_K; ++vector) {
        const int16_t *ap = a + base + vector * SMAUGT_N;
        const int16_t *bp = b + base + vector * SMAUGT_N;
        uint32_t acc = 0;
        for (unsigned j = 0; j < SMAUGT_N; ++j) {
            unsigned idx = lane >= j ? lane - j : lane + SMAUGT_N - j;
            bool neg = j > lane;
            uint16_t x = (uint16_t)(int16_t)(ap[j] >> shift);
            uint16_t y = (uint16_t)bp[idx];
            uint32_t product = (uint32_t)x * (uint32_t)y;
            acc = (acc + (neg ? (uint32_t)(0u - product) : product)) & 0xffffu;
        }
        total = (total + acc) & 0xffffu;
    }
    size_t index = instance * SMAUGT_N + lane;
    out[index] = wrap16((uint32_t)(uint16_t)out[index] +
                        ((uint16_t)total << shift));
}

/* O4: exact Toom-Cook vector inner product. One block owns one instance and
 * accumulates all K negacyclic products without materializing intermediates.
 * Every arithmetic narrowing matches the existing O1 16-bit data path. */
__global__ static void vec_vec_toom_exact_kernel(
    int16_t *out, const int16_t *a, const int16_t *b, size_t batch,
    unsigned shift) {
    size_t instance = (size_t)blockIdx.x;
    unsigned tid = threadIdx.x;
    unsigned warp = tid >> 5;
    unsigned lane = tid & 31u;
    if (instance >= batch || tid >= SMAUGT_N)
        return;

    __shared__ uint16_t eval_a[TOOM_POINTS][TOOM_PART];
    __shared__ uint16_t eval_b[TOOM_POINTS][TOOM_PART];
    __shared__ uint16_t products[TOOM_POINTS][TOOM_PRODUCT];
    size_t base = instance * SMAUGT_K * SMAUGT_N;
    uint16_t total = 0;

    for (unsigned vector = 0; vector < SMAUGT_K; ++vector) {
        const int16_t *ap = a + base + vector * SMAUGT_N;
        const int16_t *bp = b + base + vector * SMAUGT_N;
        if (warp < 2) {
            unsigned coefficient = warp * 32u + lane;
            if (coefficient < TOOM_PART) {
                uint16_t av[TOOM_POINTS], bv[TOOM_POINTS];
                toom_evaluate_shifted(ap, coefficient, shift, av);
                toom_evaluate(bp, coefficient, bv);
                for (unsigned point = 0; point < TOOM_POINTS; ++point) {
                    eval_a[point][coefficient] = av[point];
                    eval_b[point][coefficient] = bv[point];
                }
            }
        }
        __syncthreads();

        if (warp < TOOM_POINTS) {
            unsigned point = warp;
            for (unsigned coefficient = lane; coefficient < TOOM_PRODUCT;
                 coefficient += 32u)
                products[point][coefficient] = toom_convolution_coefficient(
                    eval_a[point], eval_b[point], coefficient);
        }
        __syncthreads();

        if (warp < 2) {
            unsigned subgroup = lane >> 3;
            unsigned point_lane = lane & 7u;
            unsigned leader = subgroup * 8u;
            for (unsigned round = 0; round < 16; ++round) {
                unsigned coefficient = warp * 64u + round * 4u + subgroup;
                uint16_t value = 0;
                if (coefficient < TOOM_PRODUCT && point_lane < TOOM_POINTS)
                    value = products[point_lane][coefficient];
                uint16_t values[TOOM_POINTS];
                for (unsigned point = 0; point < TOOM_POINTS; ++point)
                    values[point] = __shfl_sync(
                        0xffffffffu, value, leader + point);
                if (coefficient < TOOM_PRODUCT && point_lane == 0) {
                    toom_interpolate(values);
                    for (unsigned point = 0; point < TOOM_POINTS; ++point)
                        products[point][coefficient] = values[point];
                }
            }
        }
        __syncthreads();

        uint16_t low = 0, high = 0;
        for (unsigned point = 0; point < TOOM_POINTS; ++point) {
            int low_index = (int)tid - (int)(point * TOOM_PART);
            int high_index = (int)tid + SMAUGT_N -
                             (int)(point * TOOM_PART);
            if (low_index >= 0 && low_index < TOOM_PRODUCT)
                low = (uint16_t)(low + products[point][low_index]);
            if (high_index >= 0 && high_index < TOOM_PRODUCT)
                high = (uint16_t)(high + products[point][high_index]);
        }
        total = (uint16_t)(total + (uint16_t)(low - high));
        __syncthreads();
    }

    size_t index = instance * SMAUGT_N + tid;
    out[index] = wrap16((uint32_t)(uint16_t)out[index] +
                        ((uint16_t)total << shift));
}

static int ensure_capacity(smaugt_gpu_context *ctx, size_t elements) {
    if (elements <= ctx->capacity)
        return 0;
    if (ctx->d_a != NULL)
        cudaFree(ctx->d_a);
    if (ctx->d_b != NULL)
        cudaFree(ctx->d_b);
    if (ctx->d_out != NULL)
        cudaFree(ctx->d_out);
    ctx->d_a = ctx->d_b = ctx->d_out = NULL;
    ctx->capacity = 0;

    if (check(ctx, cudaMalloc((void **)&ctx->d_a, elements * sizeof(int16_t)),
              "cudaMalloc(a)"))
        return -1;
    if (check(ctx, cudaMalloc((void **)&ctx->d_b, elements * sizeof(int16_t)),
              "cudaMalloc(b)"))
        return -1;
    if (check(ctx, cudaMalloc((void **)&ctx->d_out, elements * sizeof(int16_t)),
              "cudaMalloc(out)"))
        return -1;
    ctx->capacity = elements;
    return 0;
}

static int ensure_a_cache_capacity(smaugt_gpu_context *ctx, size_t elements,
                                   size_t batch) {
    if (batch > SIZE_MAX / SMAUGT_PKSEED_BYTES)
        return -1;
    if (elements > ctx->a_cache_capacity) {
        int16_t *replacement = NULL;
        if (check(ctx, cudaMalloc((void **)&replacement,
                                  elements * sizeof(int16_t)),
                  "cudaMalloc(a cache)"))
            return -1;
        cudaFree(ctx->d_a_cache);
        ctx->d_a_cache = replacement;
        ctx->a_cache_capacity = elements;
        ctx->a_cache_valid = 0;
    }
    if (batch > ctx->a_cache_batch_capacity) {
        uint8_t *seed_replacement = NULL;
        uint8_t *refresh_replacement = NULL;
        if (check(ctx, cudaMalloc((void **)&seed_replacement,
                                  batch * SMAUGT_PKSEED_BYTES),
                  "cudaMalloc(a cache seeds)"))
            return -1;
        if (check(ctx, cudaMalloc((void **)&refresh_replacement, batch),
                  "cudaMalloc(a cache refresh flags)")) {
            cudaFree(seed_replacement);
            return -1;
        }
        cudaFree(ctx->d_a_cache_seeds);
        cudaFree(ctx->d_a_cache_refresh);
        ctx->d_a_cache_seeds = seed_replacement;
        ctx->d_a_cache_refresh = refresh_replacement;
        ctx->a_cache_batch_capacity = batch;
        ctx->a_cache_valid = 0;
    }
    return 0;
}

static int populate_a_cache(smaugt_gpu_context *ctx, const int16_t *matrix,
                            const uint8_t *seeds, size_t seed_stride,
                            size_t seed_offset, size_t batch) {
    size_t matrix_elements = batch * SMAUGT_K * SMAUGT_K * SMAUGT_N;
    if (ensure_a_cache_capacity(ctx, matrix_elements, batch))
        return -1;
    ctx->a_cache_valid = 0;
    if (check(ctx, cudaMemcpyAsync(
            ctx->d_a_cache, matrix, matrix_elements * sizeof(int16_t),
            cudaMemcpyDeviceToDevice, ctx->stream), "cache expanded A"))
        return -1;
    size_t seed_bytes = batch * SMAUGT_PKSEED_BYTES;
    unsigned blocks = (unsigned)((seed_bytes + 255) / 256);
    copy_public_seed_kernel<<<blocks, 256, 0, ctx->stream>>>(
        ctx->d_a_cache_seeds, SMAUGT_PKSEED_BYTES, 0, seeds,
        seed_stride, seed_offset, batch);
    if (check(ctx, cudaGetLastError(), "cache public matrix seeds"))
        return -1;
    ctx->a_cache_batch = batch;
    ctx->a_cache_valid = 1;
    return 0;
}

static int prepare_a_cache(smaugt_gpu_context *ctx, const uint8_t *seeds,
                           size_t seed_stride, size_t seed_offset,
                           size_t batch) {
    size_t matrix_elements = batch * SMAUGT_K * SMAUGT_K * SMAUGT_N;
    if (ensure_a_cache_capacity(ctx, matrix_elements, batch))
        return -1;
    unsigned matrix_threads = 128;
    unsigned matrix_blocks = (unsigned)(
        (batch * SMAUGT_K * SMAUGT_K + matrix_threads - 1) /
        matrix_threads);
    size_t seed_bytes = batch * SMAUGT_PKSEED_BYTES;
    unsigned seed_blocks = (unsigned)((seed_bytes + 255) / 256);
    int reuse_existing = ctx->a_cache_valid && ctx->a_cache_batch == batch;
    ctx->a_cache_valid = 0;

    if (!reuse_existing) {
        expand_a_kernel<<<matrix_blocks, matrix_threads, 0, ctx->stream>>>(
            ctx->d_a_cache, seeds + seed_offset, seed_stride, batch, NULL);
        if (check(ctx, cudaGetLastError(), "refresh full cached A"))
            return -1;
        copy_public_seed_kernel<<<seed_blocks, 256, 0, ctx->stream>>>(
            ctx->d_a_cache_seeds, SMAUGT_PKSEED_BYTES, 0, seeds,
            seed_stride, seed_offset, batch);
        if (check(ctx, cudaGetLastError(), "refresh full cached A seeds"))
            return -1;
    } else {
        unsigned compare_blocks = (unsigned)((batch + 127) / 128);
        compare_public_seed_kernel<<<compare_blocks, 128, 0, ctx->stream>>>(
            ctx->d_a_cache_refresh, ctx->d_a_cache_seeds, seeds,
            seed_stride, seed_offset, batch);
        if (check(ctx, cudaGetLastError(), "compare cached A seeds"))
            return -1;
        expand_a_kernel<<<matrix_blocks, matrix_threads, 0, ctx->stream>>>(
            ctx->d_a_cache, seeds + seed_offset, seed_stride, batch,
            ctx->d_a_cache_refresh);
        if (check(ctx, cudaGetLastError(), "refresh changed cached A"))
            return -1;
        refresh_public_seed_kernel<<<seed_blocks, 256, 0, ctx->stream>>>(
            ctx->d_a_cache_seeds, seeds, seed_stride, seed_offset,
            ctx->d_a_cache_refresh, batch);
        if (check(ctx, cudaGetLastError(), "refresh changed cached A seeds"))
            return -1;
    }
    ctx->a_cache_batch = batch;
    ctx->a_cache_valid = 1;
    return 0;
}

static int ensure_byte_capacity(smaugt_gpu_context *ctx, size_t in_bytes,
                                size_t out_bytes) {
    if (in_bytes > ctx->byte_in_capacity) {
        uint8_t *replacement = NULL;
        if (check(ctx, cudaMalloc((void **)&replacement, in_bytes),
                  "cudaMalloc(bytes in)"))
            return -1;
        cudaFree(ctx->d_bytes_in);
        ctx->d_bytes_in = replacement;
        ctx->byte_in_capacity = in_bytes;
    }
    if (out_bytes > ctx->byte_out_capacity) {
        uint8_t *replacement = NULL;
        if (check(ctx, cudaMalloc((void **)&replacement, out_bytes),
                  "cudaMalloc(bytes out)"))
            return -1;
        cudaFree(ctx->d_bytes_out);
        ctx->d_bytes_out = replacement;
        ctx->byte_out_capacity = out_bytes;
    }
    return 0;
}

static int ensure_scratch_capacity(smaugt_gpu_context *ctx, size_t bytes) {
    if (bytes <= ctx->scratch_capacity)
        return 0;
    uint8_t *replacement = NULL;
    if (check(ctx, cudaMalloc((void **)&replacement, bytes),
              "cudaMalloc(scratch)"))
        return -1;
    cudaFree(ctx->d_scratch);
    ctx->d_scratch = replacement;
    ctx->scratch_capacity = bytes;
    return 0;
}

extern "C" int smaugt_gpu_context_create(smaugt_gpu_context **ctx,
                                          int device) {
    if (ctx == NULL)
        return -1;
    *ctx = NULL;
    cudaError_t err = cudaSetDevice(device);
    if (err != cudaSuccess)
        return -1;
    smaugt_gpu_context *result =
        (smaugt_gpu_context *)calloc(1, sizeof(smaugt_gpu_context));
    if (result == NULL)
        return -1;
    result->device = device;
    err = cudaStreamCreateWithFlags(&result->stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        free(result);
        return -1;
    }
    *ctx = result;
    return 0;
}

extern "C" void smaugt_gpu_context_destroy(smaugt_gpu_context *ctx) {
    if (ctx == NULL)
        return;
    cudaSetDevice(ctx->device);
    cudaFree(ctx->d_a);
    cudaFree(ctx->d_b);
    cudaFree(ctx->d_out);
    cudaFree(ctx->d_a_cache);
    cudaFree(ctx->d_a_cache_seeds);
    cudaFree(ctx->d_a_cache_refresh);
    cudaFree(ctx->d_bytes_in);
    cudaFree(ctx->d_bytes_out);
    cudaFree(ctx->d_scratch);
    cudaFree(ctx->d_product_scratch);
    cudaStreamDestroy(ctx->stream);
    free(ctx);
}

static int ensure_product_capacity(smaugt_gpu_context *ctx, size_t elements) {
    if (elements <= ctx->product_capacity)
        return 0;
    int16_t *replacement = NULL;
    if (check(ctx, cudaMalloc((void **)&replacement,
                              elements * sizeof(int16_t)),
              "cudaMalloc(product scratch)"))
        return -1;
    cudaFree(ctx->d_product_scratch);
    ctx->d_product_scratch = replacement;
    ctx->product_capacity = elements;
    return 0;
}

extern "C" int smaugt_gpu_set_o1_matrix_mode(smaugt_gpu_context *ctx,
                                               int enabled) {
    if (ctx == NULL)
        return -1;
    ctx->use_o1_matrix = enabled != 0;
    ctx->matrix_product_mode = enabled
        ? SMAUGT_PRODUCT_FUSED_TOOM : SMAUGT_PRODUCT_FUSED_SCHOOLBOOK;
    return 0;
}

extern "C" int smaugt_gpu_set_o2_stream_mode(smaugt_gpu_context *ctx,
                                               int enabled) {
    if (ctx == NULL)
        return -1;
    ctx->use_o2_stream = enabled != 0;
    return 0;
}

extern "C" int smaugt_gpu_set_o3_hash_split_mode(smaugt_gpu_context *ctx,
                                                   int enabled) {
    if (ctx == NULL)
        return -1;
    ctx->use_o3_hash_split = enabled != 0;
    return 0;
}

extern "C" int smaugt_gpu_set_o4_vec_toom_mode(smaugt_gpu_context *ctx,
                                                 int enabled) {
    if (ctx == NULL)
        return -1;
    ctx->use_o4_vec_toom = enabled != 0;
    ctx->vector_product_mode = enabled
        ? SMAUGT_PRODUCT_FUSED_TOOM : SMAUGT_PRODUCT_FUSED_SCHOOLBOOK;
    return 0;
}

extern "C" int smaugt_gpu_set_matrix_product_mode(smaugt_gpu_context *ctx,
                                                    int mode) {
    if (ctx == NULL || mode < SMAUGT_PRODUCT_FUSED_SCHOOLBOOK ||
        mode > SMAUGT_PRODUCT_FUSED_TOOM)
        return -1;
    ctx->matrix_product_mode = mode;
    ctx->use_o1_matrix = mode == SMAUGT_PRODUCT_FUSED_TOOM;
    return 0;
}

extern "C" int smaugt_gpu_set_vector_product_mode(smaugt_gpu_context *ctx,
                                                    int mode) {
    if (ctx == NULL || mode < SMAUGT_PRODUCT_FUSED_SCHOOLBOOK ||
        mode > SMAUGT_PRODUCT_FUSED_TOOM)
        return -1;
    ctx->vector_product_mode = mode;
    ctx->use_o4_vec_toom = mode == SMAUGT_PRODUCT_FUSED_TOOM;
    return 0;
}

extern "C" int smaugt_gpu_set_o5_matrix_residency_mode(smaugt_gpu_context *ctx,
                                             int enabled) {
    if (ctx == NULL)
        return -1;
    ctx->use_o5_matrix_residency = enabled != 0;
    if (!ctx->use_o5_matrix_residency)
        ctx->a_cache_valid = 0;
    return 0;
}



static int launch_sha3_512_batch(
    smaugt_gpu_context *ctx, uint8_t *out, size_t out_stride,
    const uint8_t *in, size_t in_stride, size_t inlen, size_t batch,
    const char *where) {
    unsigned blocks = (unsigned)((batch + 127) / 128);
    sha3_512_batch_kernel<<<blocks, 128, 0, ctx->stream>>>(
        out, out_stride, in, in_stride, inlen, batch);
    return check(ctx, cudaGetLastError(), where);
}

static int launch_sha3_256_batch(
    smaugt_gpu_context *ctx, uint8_t *out, size_t out_stride,
    const uint8_t *in, size_t in_stride, size_t inlen, size_t batch,
    const char *where) {
    unsigned blocks = (unsigned)((batch + 127) / 128);
    sha3_256_batch_kernel<<<blocks, 128, 0, ctx->stream>>>(
        out, out_stride, in, in_stride, inlen, batch);
    return check(ctx, cudaGetLastError(), where);
}

static int launch_hash_g_batch(
    smaugt_gpu_context *ctx, uint8_t *out, size_t out_stride,
    const uint8_t *in1, size_t in1_stride, size_t in1_len,
    const uint8_t *in2, size_t in2_stride, size_t in2_len, size_t batch,
    const char *where) {
    unsigned blocks = (unsigned)((batch + 127) / 128);
    hash_g_batch_kernel<<<blocks, 128, 0, ctx->stream>>>(
        out, out_stride, in1, in1_stride, in1_len, in2, in2_stride,
        in2_len, batch);
    return check(ctx, cudaGetLastError(), where);
}

static int launch_hash_g_split_batch(
    smaugt_gpu_context *ctx, uint8_t *seed_out, size_t seed_stride,
    uint8_t *secret_out, size_t secret_stride,
    const uint8_t *in1, size_t in1_stride, size_t in1_len,
    const uint8_t *in2, size_t in2_stride, size_t in2_len, size_t batch,
    const char *where) {
    unsigned blocks = (unsigned)((batch + 127) / 128);
    hash_g_split_batch_kernel<<<blocks, 128, 0, ctx->stream>>>(
        seed_out, seed_stride, secret_out, secret_stride, in1,
        in1_stride, in1_len, in2, in2_stride, in2_len, batch);
    return check(ctx, cudaGetLastError(), where);
}

extern "C" int smaugt_gpu_shake256_batch(
    smaugt_gpu_context *ctx, uint8_t *out, size_t out_stride,
    const uint8_t *in, size_t in_stride, size_t inlen, size_t outlen,
    size_t batch) {
    if (ctx == NULL || out == NULL || in == NULL || batch == 0 ||
        in_stride < inlen || out_stride < outlen || batch > UINT_MAX)
        return -1;
    size_t in_bytes = batch * in_stride;
    size_t out_bytes = batch * out_stride;
    if (in_bytes > ctx->byte_in_capacity) {
        cudaFree(ctx->d_bytes_in);
        if (check(ctx, cudaMalloc((void **)&ctx->d_bytes_in, in_bytes),
                  "cudaMalloc(bytes in)"))
            return -1;
        ctx->byte_in_capacity = in_bytes;
    }
    if (out_bytes > ctx->byte_out_capacity) {
        cudaFree(ctx->d_bytes_out);
        if (check(ctx, cudaMalloc((void **)&ctx->d_bytes_out, out_bytes),
                  "cudaMalloc(bytes out)"))
            return -1;
        ctx->byte_out_capacity = out_bytes;
    }
    if (check(ctx, cudaMemcpyAsync(ctx->d_bytes_in, in, in_bytes,
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(shake)"))
        return -1;
    unsigned threads = 128;
    unsigned blocks = (unsigned)((batch + threads - 1) / threads);
    shake256_batch_kernel<<<blocks, threads, 0, ctx->stream>>>(
        ctx->d_bytes_out, out_stride, ctx->d_bytes_in, in_stride, inlen,
        outlen, batch);
    if (check(ctx, cudaGetLastError(), "shake256 kernel launch"))
        return -1;
    if (check(ctx, cudaMemcpyAsync(out, ctx->d_bytes_out, out_bytes,
                                  cudaMemcpyDeviceToHost, ctx->stream),
              "D2H(shake)"))
        return -1;
    return check(ctx, cudaStreamSynchronize(ctx->stream), "shake256 sync");
}

extern "C" int smaugt_gpu_cbd_batch(
    smaugt_gpu_context *ctx, int16_t *out, const uint8_t *random_bytes,
    size_t random_stride, size_t batch, int eta) {
    if (ctx == NULL || out == NULL || random_bytes == NULL || batch == 0 ||
        batch > UINT_MAX || eta < 1 || eta > 3 ||
        random_stride < (size_t)(2 * eta * SMAUGT_N + 7) / 8)
        return -1;
    size_t bytes = batch * random_stride;
    size_t elements = batch * SMAUGT_N;
    if (bytes > ctx->byte_in_capacity) {
        cudaFree(ctx->d_bytes_in);
        if (check(ctx, cudaMalloc((void **)&ctx->d_bytes_in, bytes),
                  "cudaMalloc(cbd bytes)"))
            return -1;
        ctx->byte_in_capacity = bytes;
    }
    if (ensure_capacity(ctx, elements))
        return -1;
    if (check(ctx, cudaMemcpyAsync(ctx->d_bytes_in, random_bytes, bytes,
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(cbd)"))
        return -1;
    unsigned threads = 128;
    unsigned blocks = (unsigned)((batch + threads - 1) / threads);
    cbd_batch_kernel<<<blocks, threads, 0, ctx->stream>>>(
        ctx->d_out, ctx->d_bytes_in, random_stride, batch, eta);
    if (check(ctx, cudaGetLastError(), "cbd kernel launch"))
        return -1;
    if (check(ctx, cudaMemcpyAsync(out, ctx->d_out,
                                  elements * sizeof(int16_t),
                                  cudaMemcpyDeviceToHost, ctx->stream),
              "D2H(cbd)"))
        return -1;
    return check(ctx, cudaStreamSynchronize(ctx->stream), "cbd sync");
}

extern "C" int smaugt_gpu_expand_a_batch(
    smaugt_gpu_context *ctx, int16_t *out, const uint8_t *seeds,
    size_t seed_stride, size_t batch) {
    if (ctx == NULL || out == NULL || seeds == NULL || batch == 0 ||
        batch > UINT_MAX / (SMAUGT_K * SMAUGT_K) ||
        seed_stride < SMAUGT_PKSEED_BYTES)
        return -1;
    size_t entries = batch * SMAUGT_K * SMAUGT_K;
    size_t elements = entries * SMAUGT_N;
    size_t bytes = batch * seed_stride;
    if (ensure_capacity(ctx, elements))
        return -1;
    if (bytes > ctx->byte_in_capacity) {
        cudaFree(ctx->d_bytes_in);
        if (check(ctx, cudaMalloc((void **)&ctx->d_bytes_in, bytes),
                  "cudaMalloc(expand A seeds)"))
            return -1;
        ctx->byte_in_capacity = bytes;
    }
    if (check(ctx, cudaMemcpyAsync(ctx->d_bytes_in, seeds, bytes,
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(expand A)"))
        return -1;
    unsigned threads = 128;
    unsigned blocks = (unsigned)((entries + threads - 1) / threads);
    expand_a_kernel<<<blocks, threads, 0, ctx->stream>>>(
        ctx->d_out, ctx->d_bytes_in, seed_stride, batch, NULL);
    if (check(ctx, cudaGetLastError(), "expand A launch"))
        return -1;
    if (check(ctx, cudaMemcpyAsync(out, ctx->d_out,
                                  elements * sizeof(int16_t),
                                  cudaMemcpyDeviceToHost, ctx->stream),
              "D2H(expand A)"))
        return -1;
    return check(ctx, cudaStreamSynchronize(ctx->stream), "expand A sync");
}

extern "C" int smaugt_gpu_expand_a_batch_device(
    smaugt_gpu_context *ctx, int16_t *d_out, const uint8_t *d_seeds,
    size_t seed_stride, size_t batch) {
    if (ctx == NULL || d_out == NULL || d_seeds == NULL || batch == 0 ||
        batch > UINT_MAX / (SMAUGT_K * SMAUGT_K) ||
        seed_stride < SMAUGT_PKSEED_BYTES)
        return -1;
    size_t entries = batch * SMAUGT_K * SMAUGT_K;
    unsigned threads = 128;
    unsigned blocks = (unsigned)((entries + threads - 1) / threads);
    expand_a_kernel<<<blocks, threads, 0, ctx->stream>>>(
        d_out, d_seeds, seed_stride, batch, NULL);
    return check(ctx, cudaGetLastError(), "expand A device launch");
}

extern "C" int smaugt_gpu_expand_r_batch(
    smaugt_gpu_context *ctx, int16_t *out, const uint8_t *seeds,
    size_t seed_stride, size_t batch) {
    if (ctx == NULL || out == NULL || seeds == NULL || batch == 0 ||
        batch > UINT_MAX / SMAUGT_K || seed_stride < SMAUGT_DELTA_BYTES)
        return -1;
    size_t entries = batch * SMAUGT_K;
    size_t elements = entries * SMAUGT_N;
    size_t bytes = batch * seed_stride;
    if (ensure_capacity(ctx, elements))
        return -1;
    if (bytes > ctx->byte_in_capacity) {
        cudaFree(ctx->d_bytes_in);
        if (check(ctx, cudaMalloc((void **)&ctx->d_bytes_in, bytes),
                  "cudaMalloc(expand r seeds)"))
            return -1;
        ctx->byte_in_capacity = bytes;
    }
    if (check(ctx, cudaMemcpyAsync(ctx->d_bytes_in, seeds, bytes,
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(expand r)"))
        return -1;
    unsigned threads = 128;
    unsigned blocks = (unsigned)((entries + threads - 1) / threads);
    expand_r_kernel<<<blocks, threads, 0, ctx->stream>>>(
        ctx->d_out, ctx->d_bytes_in, seed_stride, batch);
    if (check(ctx, cudaGetLastError(), "expand r launch"))
        return -1;
    if (check(ctx, cudaMemcpyAsync(out, ctx->d_out,
                                  elements * sizeof(int16_t),
                                  cudaMemcpyDeviceToHost, ctx->stream),
              "D2H(expand r)"))
        return -1;
    return check(ctx, cudaStreamSynchronize(ctx->stream), "expand r sync");
}

extern "C" int smaugt_gpu_expand_r_batch_device(
    smaugt_gpu_context *ctx, int16_t *d_out, const uint8_t *d_seeds,
    size_t seed_stride, size_t batch) {
    if (ctx == NULL || d_out == NULL || d_seeds == NULL || batch == 0 ||
        batch > UINT_MAX / SMAUGT_K || seed_stride < SMAUGT_DELTA_BYTES)
        return -1;
    size_t entries = batch * SMAUGT_K;
    unsigned threads = 128;
    unsigned blocks = (unsigned)((entries + threads - 1) / threads);
    expand_r_kernel<<<blocks, threads, 0, ctx->stream>>>(
        d_out, d_seeds, seed_stride, batch);
    return check(ctx, cudaGetLastError(), "expand r device launch");
}

static int run_seed_to_polyvec(smaugt_gpu_context *ctx, int16_t *out,
                               const uint8_t *seeds, size_t seed_stride,
                               size_t batch, bool gaussian) {
    if (ctx == NULL || out == NULL || seeds == NULL || batch == 0 ||
        batch > UINT_MAX / SMAUGT_K || seed_stride < SMAUGT_CRYPTO_BYTES)
        return -1;
    size_t entries = batch * SMAUGT_K;
    size_t elements = entries * SMAUGT_N;
    size_t bytes = batch * seed_stride;
    if (ensure_capacity(ctx, elements))
        return -1;
    if (bytes > ctx->byte_in_capacity) {
        cudaFree(ctx->d_bytes_in);
        if (check(ctx, cudaMalloc((void **)&ctx->d_bytes_in, bytes),
                  "cudaMalloc(sampler seeds)"))
            return -1;
        ctx->byte_in_capacity = bytes;
    }
    if (check(ctx, cudaMemcpyAsync(ctx->d_bytes_in, seeds, bytes,
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(sampler)"))
        return -1;
    unsigned threads = 64;
    unsigned blocks = (unsigned)((entries + threads - 1) / threads);
    if (gaussian)
        d_gaussian_kernel<<<blocks, threads, 0, ctx->stream>>>(
            ctx->d_out, ctx->d_bytes_in, seed_stride, batch);
    else
        expand_s_kernel<<<blocks, threads, 0, ctx->stream>>>(
            ctx->d_out, ctx->d_bytes_in, seed_stride, batch);
    if (check(ctx, cudaGetLastError(), gaussian ? "gaussian launch"
                                                : "expand s launch"))
        return -1;
    if (check(ctx, cudaMemcpyAsync(out, ctx->d_out,
                                  elements * sizeof(int16_t),
                                  cudaMemcpyDeviceToHost, ctx->stream),
              "D2H(sampler)"))
        return -1;
    return check(ctx, cudaStreamSynchronize(ctx->stream), "sampler sync");
}

extern "C" int smaugt_gpu_expand_s_batch(
    smaugt_gpu_context *ctx, int16_t *out, const uint8_t *seeds,
    size_t seed_stride, size_t batch) {
    return run_seed_to_polyvec(ctx, out, seeds, seed_stride, batch, false);
}

extern "C" int smaugt_gpu_d_gaussian_batch(
    smaugt_gpu_context *ctx, int16_t *out, const uint8_t *seeds,
    size_t seed_stride, size_t batch) {
    return run_seed_to_polyvec(ctx, out, seeds, seed_stride, batch, true);
}

static int sampler_device(smaugt_gpu_context *ctx, int16_t *d_out,
                          const uint8_t *d_seeds, size_t seed_stride,
                          size_t batch, bool gaussian) {
    if (ctx == NULL || d_out == NULL || d_seeds == NULL || batch == 0 ||
        batch > UINT_MAX / SMAUGT_K || seed_stride < SMAUGT_CRYPTO_BYTES)
        return -1;
    size_t entries = batch * SMAUGT_K;
    unsigned threads = 64;
    unsigned blocks = (unsigned)((entries + threads - 1) / threads);
    if (gaussian)
        d_gaussian_kernel<<<blocks, threads, 0, ctx->stream>>>(
            d_out, d_seeds, seed_stride, batch);
    else
        expand_s_kernel<<<blocks, threads, 0, ctx->stream>>>(
            d_out, d_seeds, seed_stride, batch);
    return check(ctx, cudaGetLastError(), gaussian ? "gaussian device launch"
                                                   : "expand s device launch");
}

extern "C" int smaugt_gpu_expand_s_batch_device(
    smaugt_gpu_context *ctx, int16_t *d_out, const uint8_t *d_seeds,
    size_t seed_stride, size_t batch) {
    return sampler_device(ctx, d_out, d_seeds, seed_stride, batch, false);
}

extern "C" int smaugt_gpu_d_gaussian_batch_device(
    smaugt_gpu_context *ctx, int16_t *d_out, const uint8_t *d_seeds,
    size_t seed_stride, size_t batch) {
    return sampler_device(ctx, d_out, d_seeds, seed_stride, batch, true);
}

extern "C" int smaugt_gpu_poly_mul_batch_device(
    smaugt_gpu_context *ctx, int16_t *d_out, const int16_t *d_a,
    const int16_t *d_b, size_t batch) {
    if (ctx == NULL || d_out == NULL || d_a == NULL || d_b == NULL ||
        batch == 0 || batch > UINT_MAX)
        return -1;
    poly_mul_kernel<<<(unsigned)batch, SMAUGT_N, 0, ctx->stream>>>(
        d_out, d_a, d_b, batch);
    return check(ctx, cudaGetLastError(), "poly_mul_kernel launch");
}

extern "C" int smaugt_gpu_poly_mul_batch_exact_device(
    smaugt_gpu_context *ctx, int16_t *d_out, const int16_t *d_a,
    const int16_t *d_b, size_t batch) {
    if (ctx == NULL || d_out == NULL || d_a == NULL || d_b == NULL ||
        batch == 0 || batch > UINT_MAX)
        return -1;
    poly_mul_kernel_exact_warp<<<(unsigned)batch, SMAUGT_N, 0, ctx->stream>>>(
        d_out, d_a, d_b, batch);
    return check(ctx, cudaGetLastError(), "poly_mul_kernel_exact launch");
}

extern "C" int smaugt_gpu_poly_mul_batch(smaugt_gpu_context *ctx, int16_t *out,
                                          const int16_t *a,
                                          const int16_t *b, size_t batch) {
    if (ctx == NULL || out == NULL || a == NULL || b == NULL || batch == 0 ||
        batch > UINT_MAX)
        return -1;
    size_t elements = batch * SMAUGT_N;
    if (ensure_capacity(ctx, elements))
        return -1;
    size_t bytes = elements * sizeof(int16_t);
    if (check(ctx, cudaMemcpyAsync(ctx->d_a, a, bytes, cudaMemcpyHostToDevice,
                                  ctx->stream),
              "H2D(a)"))
        return -1;
    if (check(ctx, cudaMemcpyAsync(ctx->d_b, b, bytes, cudaMemcpyHostToDevice,
                                  ctx->stream),
              "H2D(b)"))
        return -1;
    if (smaugt_gpu_poly_mul_batch_device(ctx, ctx->d_out, ctx->d_a, ctx->d_b,
                                         batch))
        return -1;
    if (check(ctx, cudaMemcpyAsync(out, ctx->d_out, bytes,
                                  cudaMemcpyDeviceToHost, ctx->stream),
              "D2H(out)"))
        return -1;
    return check(ctx, cudaStreamSynchronize(ctx->stream), "poly_mul sync");
}

extern "C" int smaugt_gpu_poly_mul_batch_exact(
    smaugt_gpu_context *ctx, int16_t *out, const int16_t *a,
    const int16_t *b, size_t batch) {
    if (ctx == NULL || out == NULL || a == NULL || b == NULL || batch == 0 ||
        batch > UINT_MAX)
        return -1;
    size_t elements = batch * SMAUGT_N;
    if (ensure_capacity(ctx, elements))
        return -1;
    size_t bytes = elements * sizeof(int16_t);
    if (check(ctx, cudaMemcpyAsync(ctx->d_a, a, bytes, cudaMemcpyHostToDevice,
                                  ctx->stream),
              "H2D(a exact)"))
        return -1;
    if (check(ctx, cudaMemcpyAsync(ctx->d_b, b, bytes, cudaMemcpyHostToDevice,
                                  ctx->stream),
              "H2D(b exact)"))
        return -1;
    if (smaugt_gpu_poly_mul_batch_exact_device(ctx, ctx->d_out, ctx->d_a,
                                               ctx->d_b, batch))
        return -1;
    if (check(ctx, cudaMemcpyAsync(out, ctx->d_out, bytes,
                                  cudaMemcpyDeviceToHost, ctx->stream),
              "D2H(out exact)"))
        return -1;
    return check(ctx, cudaStreamSynchronize(ctx->stream), "poly_mul exact sync");
}

extern "C" int smaugt_gpu_poly_mul_batch_serial(
    smaugt_gpu_context *ctx, int16_t *out, const int16_t *a,
    const int16_t *b, size_t batch) {
    if (ctx == NULL || out == NULL || a == NULL || b == NULL || batch == 0 ||
        batch > UINT_MAX)
        return -1;
    size_t elements = batch * SMAUGT_N;
    if (ensure_capacity(ctx, elements))
        return -1;
    size_t bytes = elements * sizeof(int16_t);
    if (check(ctx, cudaMemcpyAsync(ctx->d_a, a, bytes, cudaMemcpyHostToDevice,
                                  ctx->stream), "H2D(a)"))
        return -1;
    if (check(ctx, cudaMemcpyAsync(ctx->d_b, b, bytes, cudaMemcpyHostToDevice,
                                  ctx->stream), "H2D(b)"))
        return -1;
    poly_mul_serial_kernel<<<(unsigned)batch, 1, 0, ctx->stream>>>(
        ctx->d_out, ctx->d_a, ctx->d_b, batch);
    if (check(ctx, cudaGetLastError(), "poly_mul_serial launch"))
        return -1;
    if (check(ctx, cudaMemcpyAsync(out, ctx->d_out, bytes,
                                  cudaMemcpyDeviceToHost, ctx->stream),
              "D2H(out)"))
        return -1;
    return check(ctx, cudaStreamSynchronize(ctx->stream), "poly_mul_serial sync");
}

extern "C" int smaugt_gpu_matrix_vec_batch(
    smaugt_gpu_context *ctx, int16_t *out, const int16_t *a, const int16_t *b,
    size_t batch, uint8_t shift, int subtract, int transpose) {
    if (ctx == NULL || out == NULL || a == NULL || b == NULL || batch == 0 ||
        batch > UINT_MAX / SMAUGT_K || shift >= 16)
        return -1;
    size_t a_elements = batch * SMAUGT_K * SMAUGT_K * SMAUGT_N;
    size_t b_elements = batch * SMAUGT_K * SMAUGT_N;
    size_t out_elements = b_elements;
    size_t elements = a_elements;
    if (b_elements > elements)
        elements = b_elements;
    if (out_elements > elements)
        elements = out_elements;
    if (ensure_capacity(ctx, elements))
        return -1;
    if (check(ctx, cudaMemcpyAsync(ctx->d_a, a,
                                  a_elements * sizeof(int16_t),
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(matrix)"))
        return -1;
    if (check(ctx, cudaMemcpyAsync(ctx->d_b, b,
                                  b_elements * sizeof(int16_t),
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(vector)"))
        return -1;
    if (check(ctx, cudaMemcpyAsync(ctx->d_out, out,
                                  out_elements * sizeof(int16_t),
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(output)"))
        return -1;
    unsigned blocks = (unsigned)(batch * SMAUGT_K);
    matrix_vec_kernel<<<blocks, SMAUGT_N, 0, ctx->stream>>>(
        ctx->d_out, ctx->d_a, ctx->d_b, batch, shift, subtract != 0,
        transpose != 0);
    if (check(ctx, cudaGetLastError(), "matrix_vec_kernel launch"))
        return -1;
    if (check(ctx, cudaMemcpyAsync(out, ctx->d_out,
                                  out_elements * sizeof(int16_t),
                                  cudaMemcpyDeviceToHost, ctx->stream),
              "D2H(matrix)"))
        return -1;
    return check(ctx, cudaStreamSynchronize(ctx->stream), "matrix_vec sync");
}

extern "C" int smaugt_gpu_matrix_vec_batch_device(
    smaugt_gpu_context *ctx, int16_t *d_out, const int16_t *d_a,
    const int16_t *d_b, size_t batch, uint8_t shift, int subtract,
    int transpose) {
    if (ctx == NULL || d_out == NULL || d_a == NULL || d_b == NULL ||
        batch == 0 || batch > UINT_MAX / SMAUGT_K || shift >= 16)
        return -1;
    unsigned blocks = (unsigned)(batch * SMAUGT_K);
    matrix_vec_kernel<<<blocks, SMAUGT_N, 0, ctx->stream>>>(
        d_out, d_a, d_b, batch, shift, subtract != 0, transpose != 0);
    return check(ctx, cudaGetLastError(), "matrix_vec device launch");
}

extern "C" int smaugt_gpu_matrix_vec_toom_fused_batch_device(
    smaugt_gpu_context *ctx, int16_t *d_out, const int16_t *d_a,
    const int16_t *d_b, size_t batch, uint8_t shift, int subtract,
    int transpose) {
    if (ctx == NULL || d_out == NULL || d_a == NULL || d_b == NULL ||
        batch == 0 || batch > UINT_MAX / SMAUGT_K || shift >= 16)
        return -1;
    unsigned blocks = (unsigned)(batch * SMAUGT_K);
    matrix_vec_toom_fused_kernel<<<blocks, SMAUGT_N, 0, ctx->stream>>>(
        d_out, d_a, d_b, batch, shift, subtract != 0, transpose != 0);
    return check(ctx, cudaGetLastError(),
                 "matrix_vec_toom_fused device launch");
}

static int matrix_vec_product_mode_device(
    smaugt_gpu_context *ctx, int16_t *d_out, const int16_t *d_a,
    const int16_t *d_b, size_t batch, uint8_t shift, int subtract,
    int transpose) {
    if (ctx == NULL || d_out == NULL || d_a == NULL || d_b == NULL ||
        batch == 0 || batch > UINT_MAX / (SMAUGT_K * SMAUGT_K) || shift >= 16)
        return -1;
    const unsigned output_blocks = (unsigned)(batch * SMAUGT_K);
    if (ctx->matrix_product_mode == SMAUGT_PRODUCT_FUSED_TOOM)
        return smaugt_gpu_matrix_vec_toom_fused_batch_device(
            ctx, d_out, d_a, d_b, batch, shift, subtract, transpose);
    if (ctx->matrix_product_mode == SMAUGT_PRODUCT_FUSED_SCHOOLBOOK)
        return smaugt_gpu_matrix_vec_batch_device(
            ctx, d_out, d_a, d_b, batch, shift, subtract, transpose);

    const size_t product_count = batch * SMAUGT_K * SMAUGT_K * SMAUGT_N;
    if (ensure_product_capacity(ctx, product_count))
        return -1;
    const unsigned product_blocks =
        (unsigned)(batch * SMAUGT_K * SMAUGT_K);
    if (ctx->matrix_product_mode == SMAUGT_PRODUCT_UNFUSED_SCHOOLBOOK) {
        matrix_product_schoolbook_kernel<<<product_blocks, SMAUGT_N, 0,
                                            ctx->stream>>>(
            ctx->d_product_scratch, d_a, d_b, batch, shift, transpose != 0);
        if (check(ctx, cudaGetLastError(),
                  "materialized schoolbook matrix-product launch"))
            return -1;
    } else if (ctx->matrix_product_mode == SMAUGT_PRODUCT_UNFUSED_TOOM) {
        matrix_product_toom_kernel<<<product_blocks, SMAUGT_N, 0,
                                      ctx->stream>>>(
            ctx->d_product_scratch, d_a, d_b, batch, shift, transpose != 0);
        if (check(ctx, cudaGetLastError(),
                  "materialized Toom matrix-product launch"))
            return -1;
    } else {
        return -1;
    }
    matrix_product_reduce_kernel<<<output_blocks, SMAUGT_N, 0,
                                    ctx->stream>>>(
        d_out, ctx->d_product_scratch, batch, shift, subtract != 0);
    return check(ctx, cudaGetLastError(),
                 "materialized matrix-product reduction launch");
}

extern "C" int smaugt_gpu_matrix_vec_toom_fused_batch(
    smaugt_gpu_context *ctx, int16_t *out, const int16_t *a,
    const int16_t *b, size_t batch, uint8_t shift, int subtract,
    int transpose) {
    if (ctx == NULL || out == NULL || a == NULL || b == NULL || batch == 0 ||
        batch > UINT_MAX / SMAUGT_K || shift >= 16)
        return -1;
    size_t a_elements = batch * SMAUGT_K * SMAUGT_K * SMAUGT_N;
    size_t b_elements = batch * SMAUGT_K * SMAUGT_N;
    size_t out_elements = b_elements;
    size_t elements = a_elements > b_elements ? a_elements : b_elements;
    if (out_elements > elements)
        elements = out_elements;
    if (ensure_capacity(ctx, elements))
        return -1;
    if (check(ctx, cudaMemcpyAsync(ctx->d_a, a,
                                  a_elements * sizeof(int16_t),
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(matrix fused)"))
        return -1;
    if (check(ctx, cudaMemcpyAsync(ctx->d_b, b,
                                  b_elements * sizeof(int16_t),
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(vector fused)"))
        return -1;
    if (check(ctx, cudaMemcpyAsync(ctx->d_out, out,
                                  out_elements * sizeof(int16_t),
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(output fused)"))
        return -1;
    if (smaugt_gpu_matrix_vec_toom_fused_batch_device(
            ctx, ctx->d_out, ctx->d_a, ctx->d_b, batch, shift, subtract,
            transpose))
        return -1;
    if (check(ctx, cudaMemcpyAsync(out, ctx->d_out,
                                  out_elements * sizeof(int16_t),
                                  cudaMemcpyDeviceToHost, ctx->stream),
              "D2H(matrix fused)"))
        return -1;
    return check(ctx, cudaStreamSynchronize(ctx->stream),
                 "matrix fused sync");
}

extern "C" int smaugt_gpu_vec_vec_batch(
    smaugt_gpu_context *ctx, int16_t *out, const int16_t *a, const int16_t *b,
    size_t batch, uint8_t shift) {
    if (ctx == NULL || out == NULL || a == NULL || b == NULL || batch == 0 ||
        batch > UINT_MAX || shift >= 16)
        return -1;
    size_t vector_elements = batch * SMAUGT_K * SMAUGT_N;
    size_t out_elements = batch * SMAUGT_N;
    if (ensure_capacity(ctx, vector_elements))
        return -1;
    if (check(ctx, cudaMemcpyAsync(ctx->d_a, a,
                                  vector_elements * sizeof(int16_t),
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(vec a)"))
        return -1;
    if (check(ctx, cudaMemcpyAsync(ctx->d_b, b,
                                  vector_elements * sizeof(int16_t),
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(vec b)"))
        return -1;
    if (check(ctx, cudaMemcpyAsync(ctx->d_out, out,
                                  out_elements * sizeof(int16_t),
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(vec output)"))
        return -1;
    vec_vec_kernel<<<(unsigned)batch, SMAUGT_N, 0, ctx->stream>>>(
        ctx->d_out, ctx->d_a, ctx->d_b, batch, shift);
    if (check(ctx, cudaGetLastError(), "vec_vec launch"))
        return -1;
    if (check(ctx, cudaMemcpyAsync(out, ctx->d_out,
                                  out_elements * sizeof(int16_t),
                                  cudaMemcpyDeviceToHost, ctx->stream),
              "D2H(vec output)"))
        return -1;
    return check(ctx, cudaStreamSynchronize(ctx->stream), "vec_vec sync");
}

extern "C" int smaugt_gpu_vec_vec_batch_device(
    smaugt_gpu_context *ctx, int16_t *d_out, const int16_t *d_a,
    const int16_t *d_b, size_t batch, uint8_t shift) {
    if (ctx == NULL || d_out == NULL || d_a == NULL || d_b == NULL ||
        batch == 0 || batch > UINT_MAX || shift >= 16)
        return -1;
    if (ctx->vector_product_mode == SMAUGT_PRODUCT_FUSED_TOOM)
        vec_vec_toom_exact_kernel<<<(unsigned)batch, SMAUGT_N, 0,
                                    ctx->stream>>>(
            d_out, d_a, d_b, batch, shift);
    else if (ctx->vector_product_mode ==
             SMAUGT_PRODUCT_FUSED_SCHOOLBOOK)
        vec_vec_kernel<<<(unsigned)batch, SMAUGT_N, 0, ctx->stream>>>(
            d_out, d_a, d_b, batch, shift);
    else {
        const size_t product_count = batch * SMAUGT_K * SMAUGT_N;
        if (ensure_product_capacity(ctx, product_count))
            return -1;
        const unsigned product_blocks = (unsigned)(batch * SMAUGT_K);
        if (ctx->vector_product_mode ==
            SMAUGT_PRODUCT_UNFUSED_SCHOOLBOOK) {
            vector_product_schoolbook_kernel<<<product_blocks, SMAUGT_N, 0,
                                                ctx->stream>>>(
                ctx->d_product_scratch, d_a, d_b, batch, shift);
        } else if (ctx->vector_product_mode == SMAUGT_PRODUCT_UNFUSED_TOOM) {
            vector_product_toom_kernel<<<product_blocks, SMAUGT_N, 0,
                                          ctx->stream>>>(
                ctx->d_product_scratch, d_a, d_b, batch, shift);
        } else {
            return -1;
        }
        if (check(ctx, cudaGetLastError(),
                  "materialized vector-product launch"))
            return -1;
        vector_product_reduce_kernel<<<(unsigned)batch, SMAUGT_N, 0,
                                        ctx->stream>>>(
            d_out, ctx->d_product_scratch, batch, shift);
    }
    return check(ctx, cudaGetLastError(), "vec_vec device launch");
}

extern "C" int smaugt_gpu_vec_vec_toom_exact_batch_device(
    smaugt_gpu_context *ctx, int16_t *d_out, const int16_t *d_a,
    const int16_t *d_b, size_t batch, uint8_t shift) {
    if (ctx == NULL || d_out == NULL || d_a == NULL || d_b == NULL ||
        batch == 0 || batch > UINT_MAX || shift >= 16)
        return -1;
    vec_vec_toom_exact_kernel<<<(unsigned)batch, SMAUGT_N, 0, ctx->stream>>>(
        d_out, d_a, d_b, batch, shift);
    return check(ctx, cudaGetLastError(), "O4 vec_vec Toom device launch");
}

extern "C" int smaugt_gpu_vec_vec_toom_exact_batch(
    smaugt_gpu_context *ctx, int16_t *out, const int16_t *a,
    const int16_t *b, size_t batch, uint8_t shift) {
    if (ctx == NULL || out == NULL || a == NULL || b == NULL || batch == 0 ||
        batch > UINT_MAX || shift >= 16)
        return -1;
    size_t vector_elements = batch * SMAUGT_K * SMAUGT_N;
    size_t out_elements = batch * SMAUGT_N;
    if (ensure_capacity(ctx, vector_elements))
        return -1;
    if (check(ctx, cudaMemcpyAsync(ctx->d_a, a,
                                  vector_elements * sizeof(int16_t),
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(O4 vec a)") ||
        check(ctx, cudaMemcpyAsync(ctx->d_b, b,
                                  vector_elements * sizeof(int16_t),
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(O4 vec b)") ||
        check(ctx, cudaMemcpyAsync(ctx->d_out, out,
                                  out_elements * sizeof(int16_t),
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(O4 vec output)"))
        return -1;
    if (smaugt_gpu_vec_vec_toom_exact_batch_device(
            ctx, ctx->d_out, ctx->d_a, ctx->d_b, batch, shift))
        return -1;
    if (check(ctx, cudaMemcpyAsync(out, ctx->d_out,
                                  out_elements * sizeof(int16_t),
                                  cudaMemcpyDeviceToHost, ctx->stream),
              "D2H(O4 vec output)"))
        return -1;
    return check(ctx, cudaStreamSynchronize(ctx->stream),
                 "O4 vec_vec sync");
}

extern "C" int smaugt_gpu_pack_public_key_batch_device(
    smaugt_gpu_context *ctx, uint8_t *d_public_keys,
    const uint8_t *d_a_seeds, const int16_t *d_b, size_t batch) {
    if (ctx == NULL || d_public_keys == NULL || d_a_seeds == NULL ||
        d_b == NULL || batch == 0 || batch > UINT_MAX / SMAUGT_K)
        return -1;
    size_t seed_bytes = batch * SMAUGT_PKSEED_BYTES;
    unsigned threads = 256;
    unsigned seed_blocks = (unsigned)((seed_bytes + threads - 1) / threads);
    copy_public_seed_kernel<<<seed_blocks, threads, 0, ctx->stream>>>(
        d_public_keys, SMAUGT_PUBLICKEY_BYTES, 0, d_a_seeds,
        SMAUGT_PKSEED_BYTES, 0, batch);
    if (check(ctx, cudaGetLastError(), "pack public seed launch"))
        return -1;
    pack_poly_kernel<<<(unsigned)(batch * SMAUGT_K), threads, 0,
                       ctx->stream>>>(
        d_public_keys, SMAUGT_PUBLICKEY_BYTES, SMAUGT_PKSEED_BYTES, d_b,
        SMAUGT_K * SMAUGT_N, SMAUGT_K, SMAUGT_LOG_Q,
        SMAUGT_MODULUS_16_LOG_Q, batch);
    return check(ctx, cudaGetLastError(), "pack public polynomial launch");
}

extern "C" int smaugt_gpu_unpack_public_key_batch_device(
    smaugt_gpu_context *ctx, uint8_t *d_a_seeds, int16_t *d_b,
    const uint8_t *d_public_keys, size_t batch) {
    if (ctx == NULL || d_a_seeds == NULL || d_b == NULL ||
        d_public_keys == NULL || batch == 0 ||
        batch > UINT_MAX / SMAUGT_K)
        return -1;
    size_t seed_bytes = batch * SMAUGT_PKSEED_BYTES;
    unsigned threads = 256;
    unsigned seed_blocks = (unsigned)((seed_bytes + threads - 1) / threads);
    copy_public_seed_kernel<<<seed_blocks, threads, 0, ctx->stream>>>(
        d_a_seeds, SMAUGT_PKSEED_BYTES, 0, d_public_keys,
        SMAUGT_PUBLICKEY_BYTES, 0, batch);
    if (check(ctx, cudaGetLastError(), "unpack public seed launch"))
        return -1;
    unpack_poly_kernel<<<(unsigned)(batch * SMAUGT_K), threads, 0,
                         ctx->stream>>>(
        d_b, SMAUGT_K * SMAUGT_N, d_public_keys, SMAUGT_PUBLICKEY_BYTES,
        SMAUGT_PKSEED_BYTES, SMAUGT_K, SMAUGT_LOG_Q,
        SMAUGT_MODULUS_16_LOG_Q, batch);
    return check(ctx, cudaGetLastError(), "unpack public polynomial launch");
}

extern "C" int smaugt_gpu_pack_secret_key_batch_device(
    smaugt_gpu_context *ctx, uint8_t *d_secret_keys, const int16_t *d_s,
    size_t batch) {
    if (ctx == NULL || d_secret_keys == NULL || d_s == NULL || batch == 0 ||
        batch > UINT_MAX)
        return -1;
    pack_secret_key_kernel<<<(unsigned)batch, 256, 0, ctx->stream>>>(
        d_secret_keys, d_s, batch);
    return check(ctx, cudaGetLastError(), "pack secret key launch");
}

extern "C" int smaugt_gpu_unpack_secret_key_batch_device(
    smaugt_gpu_context *ctx, int16_t *d_s, const uint8_t *d_secret_keys,
    size_t batch) {
    if (ctx == NULL || d_s == NULL || d_secret_keys == NULL || batch == 0 ||
        batch > UINT_MAX)
        return -1;
    unpack_secret_key_kernel<<<(unsigned)batch, 256, 0, ctx->stream>>>(
        d_s, d_secret_keys, batch);
    return check(ctx, cudaGetLastError(), "unpack secret key launch");
}

extern "C" int smaugt_gpu_pack_ciphertext_batch_device(
    smaugt_gpu_context *ctx, uint8_t *d_ciphertexts, const int16_t *d_c1,
    const int16_t *d_c2, size_t batch) {
    if (ctx == NULL || d_ciphertexts == NULL || d_c1 == NULL || d_c2 == NULL ||
        batch == 0 || batch > UINT_MAX / SMAUGT_K)
        return -1;
    pack_poly_kernel<<<(unsigned)(batch * SMAUGT_K), 256, 0, ctx->stream>>>(
        d_ciphertexts, SMAUGT_CIPHERTEXT_BYTES, 0, d_c1,
        SMAUGT_K * SMAUGT_N, SMAUGT_K, SMAUGT_LOG_P, 0, batch);
    if (check(ctx, cudaGetLastError(), "pack ciphertext c1 launch"))
        return -1;
    pack_poly_kernel<<<(unsigned)batch, 256, 0, ctx->stream>>>(
        d_ciphertexts, SMAUGT_CIPHERTEXT_BYTES, SMAUGT_CTPOLYVEC_BYTES,
        d_c2, SMAUGT_N, 1, SMAUGT_LOG_P_PRIME, 0, batch);
    return check(ctx, cudaGetLastError(), "pack ciphertext c2 launch");
}

extern "C" int smaugt_gpu_unpack_ciphertext_batch_device(
    smaugt_gpu_context *ctx, int16_t *d_c1, int16_t *d_c2,
    const uint8_t *d_ciphertexts, size_t batch) {
    if (ctx == NULL || d_c1 == NULL || d_c2 == NULL ||
        d_ciphertexts == NULL || batch == 0 ||
        batch > UINT_MAX / SMAUGT_K)
        return -1;
    unpack_poly_kernel<<<(unsigned)(batch * SMAUGT_K), 256, 0,
                         ctx->stream>>>(
        d_c1, SMAUGT_K * SMAUGT_N, d_ciphertexts,
        SMAUGT_CIPHERTEXT_BYTES, 0, SMAUGT_K, SMAUGT_LOG_P, 0, batch);
    if (check(ctx, cudaGetLastError(), "unpack ciphertext c1 launch"))
        return -1;
    unpack_poly_kernel<<<(unsigned)batch, 256, 0, ctx->stream>>>(
        d_c2, SMAUGT_N, d_ciphertexts, SMAUGT_CIPHERTEXT_BYTES,
        SMAUGT_CTPOLYVEC_BYTES, 1, SMAUGT_LOG_P_PRIME, 0, batch);
    return check(ctx, cudaGetLastError(), "unpack ciphertext c2 launch");
}

extern "C" int smaugt_gpu_round_ciphertext_batch_device(
    smaugt_gpu_context *ctx, int16_t *d_c1, int16_t *d_c2, size_t batch) {
    if (ctx == NULL || d_c1 == NULL || d_c2 == NULL || batch == 0 ||
        batch > SIZE_MAX / (SMAUGT_K * SMAUGT_N))
        return -1;
    const size_t c1_elements = batch * SMAUGT_K * SMAUGT_N;
    const size_t c2_elements = batch * SMAUGT_N;
    const unsigned threads = 256;
    size_t c1_blocks = (c1_elements + threads - 1) / threads;
    size_t c2_blocks = (c2_elements + threads - 1) / threads;
    if (c1_blocks > UINT_MAX || c2_blocks > UINT_MAX)
        return -1;
    round_ciphertext_kernel<<<(unsigned)c1_blocks, threads, 0, ctx->stream>>>(
        d_c1, c1_elements, SMAUGT_RD_ADD, SMAUGT_RD_AND,
        SMAUGT_MODULUS_16_LOG_P);
    if (check(ctx, cudaGetLastError(), "round ciphertext c1 launch"))
        return -1;
    round_ciphertext_kernel<<<(unsigned)c2_blocks, threads, 0, ctx->stream>>>(
        d_c2, c2_elements, SMAUGT_RD_ADD2, SMAUGT_RD_AND2,
        SMAUGT_MODULUS_16_LOG_P_PRIME);
    return check(ctx, cudaGetLastError(), "round ciphertext c2 launch");
}

extern "C" int smaugt_gpu_encode_message_batch_device(
    smaugt_gpu_context *ctx, int16_t *d_polys, const uint8_t *d_messages,
    size_t batch) {
    if (ctx == NULL || d_polys == NULL || d_messages == NULL || batch == 0 ||
        batch > UINT_MAX)
        return -1;
    encode_message_kernel<<<(unsigned)batch, SMAUGT_N, 0, ctx->stream>>>(
        d_polys, d_messages, batch);
    return check(ctx, cudaGetLastError(), "encode message launch");
}

extern "C" int smaugt_gpu_decode_message_batch_device(
    smaugt_gpu_context *ctx, uint8_t *d_messages, const int16_t *d_polys,
    size_t batch) {
    if (ctx == NULL || d_messages == NULL || d_polys == NULL || batch == 0 ||
        batch > UINT_MAX)
        return -1;
    decode_message_kernel<<<(unsigned)batch, SMAUGT_MSG_BYTES, 0,
                            ctx->stream>>>(d_messages, d_polys, batch);
    return check(ctx, cudaGetLastError(), "decode message launch");
}

static int indcpa_enc_batch_device_impl(
    smaugt_gpu_context *ctx, uint8_t *d_ciphertexts,
    const uint8_t *d_public_keys, const uint8_t *d_messages,
    const uint8_t *d_seeds, size_t seed_stride, size_t batch, int stream_verify,
    const uint8_t *verify_target, uint32_t *verify_diff) {
    if (ctx == NULL || d_public_keys == NULL ||
        d_messages == NULL || d_seeds == NULL || seed_stride < SMAUGT_DELTA_BYTES ||
        batch == 0 ||
        batch > UINT_MAX / (SMAUGT_K * SMAUGT_K) ||
        (!stream_verify && d_ciphertexts == NULL) ||
        (stream_verify && (verify_target == NULL || verify_diff == NULL)))
        return -1;
    size_t matrix_elements = batch * SMAUGT_K * SMAUGT_K * SMAUGT_N;
    size_t vector_elements = batch * SMAUGT_K * SMAUGT_N;
    size_t poly_elements = batch * SMAUGT_N;
    if (ensure_capacity(ctx, matrix_elements))
        return -1;

    int16_t *matrix = ctx->d_a;
    int16_t *public_b = ctx->d_b;
    int16_t *r = ctx->d_b + vector_elements;
    int16_t *c1 = ctx->d_out;
    int16_t *c2 = ctx->d_out + vector_elements;
    if (check(ctx, cudaMemsetAsync(c1, 0,
                                   vector_elements * sizeof(int16_t),
                                   ctx->stream), "clear c1") ||
        check(ctx, cudaMemsetAsync(c2, 0,
                                   poly_elements * sizeof(int16_t),
                                   ctx->stream), "clear c2"))
        return -1;

    unpack_poly_kernel<<<(unsigned)(batch * SMAUGT_K), 256, 0,
                         ctx->stream>>>(
        public_b, SMAUGT_K * SMAUGT_N, d_public_keys,
        SMAUGT_PUBLICKEY_BYTES, SMAUGT_PKSEED_BYTES, SMAUGT_K,
        SMAUGT_LOG_Q, SMAUGT_MODULUS_16_LOG_Q, batch);
    if (check(ctx, cudaGetLastError(), "IND-CPA unpack public key launch"))
        return -1;
    int rc = 0;
    if (ctx->use_o5_matrix_residency) {
        rc = prepare_a_cache(ctx, d_public_keys, SMAUGT_PUBLICKEY_BYTES, 0,
                             batch);
        matrix = ctx->d_a_cache;
    } else {
        rc = smaugt_gpu_expand_a_batch_device(
            ctx, matrix, d_public_keys, SMAUGT_PUBLICKEY_BYTES, batch);
    }
    if (rc == 0)
        rc = smaugt_gpu_expand_r_batch_device(
            ctx, r, d_seeds, seed_stride, batch);
    if (rc == 0)
        rc = matrix_vec_product_mode_device(
            ctx, c1, matrix, r, batch, SMAUGT_MODULUS_16_LOG_Q, 0, 1);
    if (rc == 0)
        rc = smaugt_gpu_encode_message_batch_device(
            ctx, c2, d_messages, batch);
    if (rc == 0)
        rc = smaugt_gpu_vec_vec_batch_device(
            ctx, c2, public_b, r, batch, SMAUGT_MODULUS_16_LOG_Q);
    if (rc == 0)
        rc = smaugt_gpu_round_ciphertext_batch_device(ctx, c1, c2, batch);
    if (rc == 0 && !stream_verify)
        rc = smaugt_gpu_pack_ciphertext_batch_device(
            ctx, d_ciphertexts, c1, c2, batch);
    if (rc == 0 && stream_verify) {
        pack_poly_compare_kernel<<<(unsigned)(batch * SMAUGT_K), 256, 0,
                                   ctx->stream>>>(
            verify_target, SMAUGT_CIPHERTEXT_BYTES, 0, c1,
            SMAUGT_K * SMAUGT_N, SMAUGT_K, SMAUGT_LOG_P, 0,
            verify_diff, batch);
        if (check(ctx, cudaGetLastError(), "stream verify c1 pack launch"))
            return -1;
        pack_poly_compare_kernel<<<(unsigned)batch, 256, 0, ctx->stream>>>(
            verify_target, SMAUGT_CIPHERTEXT_BYTES,
            SMAUGT_CTPOLYVEC_BYTES, c2, SMAUGT_N, 1,
            SMAUGT_LOG_P_PRIME, 0, verify_diff, batch);
        rc = check(ctx, cudaGetLastError(), "stream verify c2 pack launch");
    }
    return rc;
}

extern "C" int smaugt_gpu_indcpa_enc_batch_device(
    smaugt_gpu_context *ctx, uint8_t *d_ciphertexts,
    const uint8_t *d_public_keys, const uint8_t *d_messages,
    const uint8_t *d_seeds, size_t batch) {
    return indcpa_enc_batch_device_impl(ctx, d_ciphertexts, d_public_keys,
                                        d_messages, d_seeds, SMAUGT_DELTA_BYTES,
                                        batch, 0,
                                        NULL, NULL);
}

extern "C" int smaugt_gpu_indcpa_enc_batch_device_stream_verify(
    smaugt_gpu_context *ctx, uint32_t *verify_diff,
    const uint8_t *verify_target, const uint8_t *d_public_keys,
    const uint8_t *d_messages, const uint8_t *d_seeds, size_t batch) {
    return indcpa_enc_batch_device_impl(ctx, NULL, d_public_keys, d_messages,
                                        d_seeds, SMAUGT_DELTA_BYTES, batch, 1,
                                        verify_target,
                                        verify_diff);
}

extern "C" int smaugt_gpu_indcpa_enc_batch(
    smaugt_gpu_context *ctx, uint8_t *ciphertexts, const uint8_t *public_keys,
    const uint8_t *messages, const uint8_t *seeds, size_t batch) {
    if (ctx == NULL || ciphertexts == NULL || public_keys == NULL ||
        messages == NULL || seeds == NULL || batch == 0 ||
        batch > SIZE_MAX / (SMAUGT_PUBLICKEY_BYTES + SMAUGT_MSG_BYTES +
                            SMAUGT_DELTA_BYTES))
        return -1;
    size_t public_bytes = batch * SMAUGT_PUBLICKEY_BYTES;
    size_t message_bytes = batch * SMAUGT_MSG_BYTES;
    size_t seed_bytes = batch * SMAUGT_DELTA_BYTES;
    size_t ciphertext_bytes = batch * SMAUGT_CIPHERTEXT_BYTES;
    size_t input_bytes = public_bytes + message_bytes + seed_bytes;
    if (ensure_byte_capacity(ctx, input_bytes, ciphertext_bytes))
        return -1;
    uint8_t *d_public_keys = ctx->d_bytes_in;
    uint8_t *d_messages = d_public_keys + public_bytes;
    uint8_t *d_seeds = d_messages + message_bytes;
    if (check(ctx, cudaMemcpyAsync(d_public_keys, public_keys, public_bytes,
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(IND-CPA public keys)") ||
        check(ctx, cudaMemcpyAsync(d_messages, messages, message_bytes,
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(IND-CPA messages)") ||
        check(ctx, cudaMemcpyAsync(d_seeds, seeds, seed_bytes,
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(IND-CPA seeds)"))
        return -1;
    int rc = smaugt_gpu_indcpa_enc_batch_device(
        ctx, ctx->d_bytes_out, d_public_keys, d_messages, d_seeds, batch);
    if (rc == 0 && check(ctx, cudaMemcpyAsync(
            ciphertexts, ctx->d_bytes_out, ciphertext_bytes,
            cudaMemcpyDeviceToHost, ctx->stream), "D2H(IND-CPA ciphertexts)"))
        rc = -1;
    if (rc == 0)
        rc = check(ctx, cudaStreamSynchronize(ctx->stream),
                   "IND-CPA encryption sync");
    return rc;
}

extern "C" int smaugt_gpu_indcpa_keypair_batch_device(
    smaugt_gpu_context *ctx, uint8_t *d_public_keys,
    uint8_t *d_secret_keys, const uint8_t *d_seeds, size_t batch) {
    if (ctx == NULL || d_public_keys == NULL || d_secret_keys == NULL ||
        d_seeds == NULL || batch == 0 ||
        batch > UINT_MAX / (SMAUGT_K * SMAUGT_K))
        return -1;
    size_t matrix_elements = batch * SMAUGT_K * SMAUGT_K * SMAUGT_N;
    size_t expanded_bytes = batch * 64;
    if (ctx->use_o5_matrix_residency)
        ctx->a_cache_valid = 0;
    if (ensure_capacity(ctx, matrix_elements) ||
        ensure_scratch_capacity(ctx, expanded_bytes))
        return -1;
    uint8_t *expanded = ctx->d_scratch;
    if (launch_sha3_512_batch(
            ctx, expanded, 64, d_seeds, SMAUGT_CRYPTO_BYTES,
            SMAUGT_CRYPTO_BYTES, batch, "IND-CPA SHA3-512 launch"))
        return -1;

    int16_t *matrix = ctx->d_a;
    int16_t *secret = ctx->d_b;
    int16_t *public_b = ctx->d_out;
    int rc = smaugt_gpu_expand_s_batch_device(
        ctx, secret, expanded, 64, batch);
    if (rc == 0)
        rc = smaugt_gpu_d_gaussian_batch_device(
            ctx, public_b, expanded, 64, batch);
    if (rc == 0)
        rc = smaugt_gpu_expand_a_batch_device(
            ctx, matrix, expanded + SMAUGT_CRYPTO_BYTES, 64, batch);
    if (rc == 0)
        rc = matrix_vec_product_mode_device(
            ctx, public_b, matrix, secret, batch,
            SMAUGT_MODULUS_16_LOG_Q, 1, 0);
    if (rc != 0)
        return rc;

    if (ctx->use_o5_matrix_residency) {
        rc = populate_a_cache(ctx, matrix, expanded, 64,
                              SMAUGT_CRYPTO_BYTES, batch);
        if (rc != 0)
            return rc;
    }

    size_t seed_bytes = batch * SMAUGT_PKSEED_BYTES;
    unsigned seed_blocks = (unsigned)((seed_bytes + 255) / 256);
    copy_public_seed_kernel<<<seed_blocks, 256, 0, ctx->stream>>>(
        d_public_keys, SMAUGT_PUBLICKEY_BYTES, 0, expanded, 64,
        SMAUGT_CRYPTO_BYTES, batch);
    if (check(ctx, cudaGetLastError(), "IND-CPA pack public seed launch"))
        return -1;
    pack_poly_kernel<<<(unsigned)(batch * SMAUGT_K), 256, 0,
                       ctx->stream>>>(
        d_public_keys, SMAUGT_PUBLICKEY_BYTES, SMAUGT_PKSEED_BYTES,
        public_b, SMAUGT_K * SMAUGT_N, SMAUGT_K, SMAUGT_LOG_Q,
        SMAUGT_MODULUS_16_LOG_Q, batch);
    if (check(ctx, cudaGetLastError(), "IND-CPA pack public b launch"))
        return -1;
    return smaugt_gpu_pack_secret_key_batch_device(
        ctx, d_secret_keys, secret, batch);
}

extern "C" int smaugt_gpu_indcpa_keypair_batch(
    smaugt_gpu_context *ctx, uint8_t *public_keys, uint8_t *secret_keys,
    const uint8_t *seeds, size_t batch) {
    if (ctx == NULL || public_keys == NULL || secret_keys == NULL ||
        seeds == NULL || batch == 0 ||
        batch > SIZE_MAX / (SMAUGT_PUBLICKEY_BYTES +
                            SMAUGT_PKE_SECRETKEY_BYTES))
        return -1;
    size_t seed_bytes = batch * SMAUGT_CRYPTO_BYTES;
    size_t public_bytes = batch * SMAUGT_PUBLICKEY_BYTES;
    size_t secret_bytes = batch * SMAUGT_PKE_SECRETKEY_BYTES;
    if (ensure_byte_capacity(ctx, seed_bytes, public_bytes + secret_bytes))
        return -1;
    if (check(ctx, cudaMemcpyAsync(ctx->d_bytes_in, seeds, seed_bytes,
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(IND-CPA keypair seeds)"))
        return -1;
    uint8_t *d_public_keys = ctx->d_bytes_out;
    uint8_t *d_secret_keys = d_public_keys + public_bytes;
    int rc = smaugt_gpu_indcpa_keypair_batch_device(
        ctx, d_public_keys, d_secret_keys, ctx->d_bytes_in, batch);
    if (rc == 0 && check(ctx, cudaMemcpyAsync(
            public_keys, d_public_keys, public_bytes, cudaMemcpyDeviceToHost,
            ctx->stream), "D2H(IND-CPA public keys)"))
        rc = -1;
    if (rc == 0 && check(ctx, cudaMemcpyAsync(
            secret_keys, d_secret_keys, secret_bytes, cudaMemcpyDeviceToHost,
            ctx->stream), "D2H(IND-CPA secret keys)"))
        rc = -1;
    if (rc == 0)
        rc = check(ctx, cudaStreamSynchronize(ctx->stream),
                   "IND-CPA keypair sync");
    return rc;
}

extern "C" int smaugt_gpu_kem_keypair_batch_device(
    smaugt_gpu_context *ctx, uint8_t *d_public_keys,
    uint8_t *d_secret_keys, const uint8_t *d_d, const uint8_t *d_seeds,
    size_t batch) {
    if (ctx == NULL || d_public_keys == NULL || d_secret_keys == NULL ||
        d_d == NULL || d_seeds == NULL || batch == 0 || batch > UINT_MAX)
        return -1;
    size_t expanded_bytes = batch * 64;
    size_t pke_secret_bytes = batch * SMAUGT_PKE_SECRETKEY_BYTES;
    if (expanded_bytes > SIZE_MAX - pke_secret_bytes ||
        ensure_scratch_capacity(ctx, expanded_bytes + pke_secret_bytes))
        return -1;
    uint8_t *d_pke_secret_keys = ctx->d_scratch + expanded_bytes;
    int rc = smaugt_gpu_indcpa_keypair_batch_device(
        ctx, d_public_keys, d_pke_secret_keys, d_seeds, batch);
    if (rc != 0)
        return rc;
    assemble_kem_secret_key_kernel<<<(unsigned)batch, 256, 0, ctx->stream>>>(
        d_secret_keys, d_pke_secret_keys, d_d, d_public_keys, batch);
    return check(ctx, cudaGetLastError(), "assemble KEM secret key launch");
}

extern "C" int smaugt_gpu_kem_keypair_batch(
    smaugt_gpu_context *ctx, uint8_t *public_keys, uint8_t *secret_keys,
    const uint8_t *d, const uint8_t *seeds, size_t batch) {
    if (ctx == NULL || public_keys == NULL || secret_keys == NULL || d == NULL ||
        seeds == NULL || batch == 0 ||
        batch > SIZE_MAX / (SMAUGT_T_BYTES + SMAUGT_CRYPTO_BYTES))
        return -1;
    size_t d_bytes = batch * SMAUGT_T_BYTES;
    size_t seed_bytes = batch * SMAUGT_CRYPTO_BYTES;
    size_t public_bytes = batch * SMAUGT_PUBLICKEY_BYTES;
    size_t secret_bytes = batch * SMAUGT_KEM_SECRETKEY_BYTES;
    if (ensure_byte_capacity(ctx, d_bytes + seed_bytes,
                             public_bytes + secret_bytes))
        return -1;
    uint8_t *d_d = ctx->d_bytes_in;
    uint8_t *d_seeds = d_d + d_bytes;
    if (check(ctx, cudaMemcpyAsync(d_d, d, d_bytes, cudaMemcpyHostToDevice,
                                  ctx->stream), "H2D(KEM d)") ||
        check(ctx, cudaMemcpyAsync(d_seeds, seeds, seed_bytes,
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(KEM keypair seeds)"))
        return -1;
    uint8_t *d_public_keys = ctx->d_bytes_out;
    uint8_t *d_secret_keys = d_public_keys + public_bytes;
    int rc = smaugt_gpu_kem_keypair_batch_device(
        ctx, d_public_keys, d_secret_keys, d_d, d_seeds, batch);
    if (rc == 0 && check(ctx, cudaMemcpyAsync(
            public_keys, d_public_keys, public_bytes, cudaMemcpyDeviceToHost,
            ctx->stream), "D2H(KEM public keys)"))
        rc = -1;
    if (rc == 0 && check(ctx, cudaMemcpyAsync(
            secret_keys, d_secret_keys, secret_bytes, cudaMemcpyDeviceToHost,
            ctx->stream), "D2H(KEM secret keys)"))
        rc = -1;
    if (rc == 0)
        rc = check(ctx, cudaStreamSynchronize(ctx->stream),
                   "KEM keypair sync");
    return rc;
}

extern "C" int smaugt_gpu_kem_enc_batch_device(
    smaugt_gpu_context *ctx, uint8_t *d_ciphertexts,
    uint8_t *d_shared_secrets, const uint8_t *d_public_keys,
    const uint8_t *d_messages, size_t batch) {
    if (ctx == NULL || d_ciphertexts == NULL || d_shared_secrets == NULL ||
        d_public_keys == NULL || d_messages == NULL || batch == 0 ||
        batch > UINT_MAX)
        return -1;
    const size_t hash_bytes = batch * 32;
    const size_t seed_bytes = batch * SMAUGT_DELTA_BYTES;
    const size_t expanded_stride = SMAUGT_DELTA_BYTES + SMAUGT_CRYPTO_BYTES;
    const size_t expanded_bytes = batch * expanded_stride;
    const size_t scratch_bytes = ctx->use_o3_hash_split
                                     ? hash_bytes + seed_bytes
                                     : hash_bytes + expanded_bytes + seed_bytes;
    if (hash_bytes > SIZE_MAX - seed_bytes ||
        ensure_scratch_capacity(ctx, scratch_bytes))
        return -1;
    uint8_t *hashes = ctx->d_scratch;
    uint8_t *expanded = hashes + hash_bytes;
    uint8_t *seed_r = ctx->use_o3_hash_split
                          ? hashes + hash_bytes
                          : expanded + expanded_bytes;
    if (launch_sha3_256_batch(
            ctx, hashes, 32, d_public_keys, SMAUGT_PUBLICKEY_BYTES,
            SMAUGT_PUBLICKEY_BYTES, batch, "KEM encaps SHA3-256 launch"))
        return -1;
    if (ctx->use_o3_hash_split) {
        if (launch_hash_g_split_batch(
                ctx, seed_r, SMAUGT_DELTA_BYTES, d_shared_secrets,
                SMAUGT_CRYPTO_BYTES, d_messages, SMAUGT_MSG_BYTES,
                SMAUGT_MSG_BYTES, hashes, 32, 32, batch,
                "KEM encaps fused hash_g split launch"))
            return -1;
    } else {
        if (launch_hash_g_batch(
                ctx, expanded, expanded_stride, d_messages,
                SMAUGT_MSG_BYTES, SMAUGT_MSG_BYTES, hashes, 32, 32, batch,
                "KEM encaps hash_g launch"))
            return -1;
        size_t copy_bytes = batch * SMAUGT_DELTA_BYTES;
        unsigned copy_blocks = (unsigned)((copy_bytes + 255) / 256);
        copy_segment_kernel<<<copy_blocks, 256, 0, ctx->stream>>>(
            seed_r, SMAUGT_DELTA_BYTES, 0, expanded, expanded_stride, 0,
            SMAUGT_DELTA_BYTES, batch);
        if (check(ctx, cudaGetLastError(), "KEM encaps seed split launch"))
            return -1;
        copy_segment_kernel<<<copy_blocks, 256, 0, ctx->stream>>>(
            d_shared_secrets, SMAUGT_CRYPTO_BYTES, 0, expanded,
            expanded_stride, SMAUGT_DELTA_BYTES, SMAUGT_CRYPTO_BYTES, batch);
        if (check(ctx, cudaGetLastError(), "KEM encaps secret split launch"))
            return -1;
    }
    return smaugt_gpu_indcpa_enc_batch_device(
        ctx, d_ciphertexts, d_public_keys, d_messages, seed_r, batch);
}

extern "C" int smaugt_gpu_kem_enc_batch(
    smaugt_gpu_context *ctx, uint8_t *ciphertexts, uint8_t *shared_secrets,
    const uint8_t *public_keys, const uint8_t *messages, size_t batch) {
    if (ctx == NULL || ciphertexts == NULL || shared_secrets == NULL ||
        public_keys == NULL || messages == NULL || batch == 0 ||
        batch > SIZE_MAX / (SMAUGT_PUBLICKEY_BYTES + SMAUGT_MSG_BYTES))
        return -1;
    size_t public_bytes = batch * SMAUGT_PUBLICKEY_BYTES;
    size_t message_bytes = batch * SMAUGT_MSG_BYTES;
    size_t ciphertext_bytes = batch * SMAUGT_CIPHERTEXT_BYTES;
    size_t secret_bytes = batch * SMAUGT_CRYPTO_BYTES;
    if (ensure_byte_capacity(ctx, public_bytes + message_bytes,
                             ciphertext_bytes + secret_bytes))
        return -1;
    uint8_t *d_public_keys = ctx->d_bytes_in;
    uint8_t *d_messages = d_public_keys + public_bytes;
    if (check(ctx, cudaMemcpyAsync(d_public_keys, public_keys, public_bytes,
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(KEM encaps public keys)") ||
        check(ctx, cudaMemcpyAsync(d_messages, messages, message_bytes,
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(KEM encaps messages)"))
        return -1;
    uint8_t *d_ciphertexts = ctx->d_bytes_out;
    uint8_t *d_shared_secrets = d_ciphertexts + ciphertext_bytes;
    int rc = smaugt_gpu_kem_enc_batch_device(
        ctx, d_ciphertexts, d_shared_secrets, d_public_keys, d_messages,
        batch);
    if (rc == 0 && check(ctx, cudaMemcpyAsync(
            ciphertexts, d_ciphertexts, ciphertext_bytes,
            cudaMemcpyDeviceToHost, ctx->stream), "D2H(KEM ciphertexts)"))
        rc = -1;
    if (rc == 0 && check(ctx, cudaMemcpyAsync(
            shared_secrets, d_shared_secrets, secret_bytes,
            cudaMemcpyDeviceToHost, ctx->stream), "D2H(KEM shared secrets)"))
        rc = -1;
    if (rc == 0)
        rc = check(ctx, cudaStreamSynchronize(ctx->stream),
                   "KEM encapsulation sync");
    return rc;
}

extern "C" int smaugt_gpu_indcpa_dec_batch_device(
    smaugt_gpu_context *ctx, uint8_t *d_messages,
    const uint8_t *d_secret_keys, const uint8_t *d_ciphertexts,
    size_t batch) {
    if (ctx == NULL || d_messages == NULL || d_secret_keys == NULL ||
        d_ciphertexts == NULL || batch == 0 ||
        batch > UINT_MAX / SMAUGT_K)
        return -1;
    size_t vector_elements = batch * SMAUGT_K * SMAUGT_N;
    if (ensure_capacity(ctx, vector_elements))
        return -1;
    int16_t *secret = ctx->d_a;
    int16_t *c1 = ctx->d_b;
    int16_t *delta = ctx->d_out;
    int rc = smaugt_gpu_unpack_secret_key_batch_device(
        ctx, secret, d_secret_keys, batch);
    if (rc != 0)
        return rc;
    unpack_poly_kernel<<<(unsigned)(batch * SMAUGT_K), 256, 0,
                         ctx->stream>>>(
        c1, SMAUGT_K * SMAUGT_N, d_ciphertexts,
        SMAUGT_CIPHERTEXT_BYTES, 0, SMAUGT_K, SMAUGT_LOG_P,
        SMAUGT_MODULUS_16_LOG_P, batch);
    if (check(ctx, cudaGetLastError(), "IND-CPA unpack c1 launch"))
        return -1;
    unpack_poly_kernel<<<(unsigned)batch, 256, 0, ctx->stream>>>(
        delta, SMAUGT_N, d_ciphertexts, SMAUGT_CIPHERTEXT_BYTES,
        SMAUGT_CTPOLYVEC_BYTES, 1, SMAUGT_LOG_P_PRIME,
        SMAUGT_MODULUS_16_LOG_P_PRIME, batch);
    if (check(ctx, cudaGetLastError(), "IND-CPA unpack c2 launch"))
        return -1;
    rc = smaugt_gpu_vec_vec_batch_device(
        ctx, delta, c1, secret, batch, SMAUGT_MODULUS_16_LOG_P);
    if (rc == 0)
        rc = smaugt_gpu_decode_message_batch_device(
            ctx, d_messages, delta, batch);
    return rc;
}

extern "C" int smaugt_gpu_indcpa_dec_batch(
    smaugt_gpu_context *ctx, uint8_t *messages, const uint8_t *secret_keys,
    const uint8_t *ciphertexts, size_t batch) {
    if (ctx == NULL || messages == NULL || secret_keys == NULL ||
        ciphertexts == NULL || batch == 0 ||
        batch > SIZE_MAX / (SMAUGT_PKE_SECRETKEY_BYTES +
                            SMAUGT_CIPHERTEXT_BYTES))
        return -1;
    size_t secret_bytes = batch * SMAUGT_PKE_SECRETKEY_BYTES;
    size_t ciphertext_bytes = batch * SMAUGT_CIPHERTEXT_BYTES;
    size_t message_bytes = batch * SMAUGT_MSG_BYTES;
    if (ensure_byte_capacity(ctx, secret_bytes + ciphertext_bytes,
                             message_bytes))
        return -1;
    uint8_t *d_secret_keys = ctx->d_bytes_in;
    uint8_t *d_ciphertexts = d_secret_keys + secret_bytes;
    if (check(ctx, cudaMemcpyAsync(d_secret_keys, secret_keys, secret_bytes,
                                  cudaMemcpyHostToDevice, ctx->stream),
              "H2D(IND-CPA secret keys)") ||
        check(ctx, cudaMemcpyAsync(d_ciphertexts, ciphertexts,
                                  ciphertext_bytes, cudaMemcpyHostToDevice,
                                  ctx->stream), "H2D(IND-CPA ciphertexts)"))
        return -1;
    int rc = smaugt_gpu_indcpa_dec_batch_device(
        ctx, ctx->d_bytes_out, d_secret_keys, d_ciphertexts, batch);
    if (rc == 0 && check(ctx, cudaMemcpyAsync(
            messages, ctx->d_bytes_out, message_bytes, cudaMemcpyDeviceToHost,
            ctx->stream), "D2H(IND-CPA messages)"))
        rc = -1;
    if (rc == 0)
        rc = check(ctx, cudaStreamSynchronize(ctx->stream),
                   "IND-CPA decryption sync");
    return rc;
}

extern "C" int smaugt_gpu_kem_dec_batch_device(
    smaugt_gpu_context *ctx, uint8_t *d_shared_secrets,
    const uint8_t *d_ciphertexts, const uint8_t *d_secret_keys,
    size_t batch) {
    if (ctx == NULL || d_shared_secrets == NULL || d_ciphertexts == NULL ||
        d_secret_keys == NULL || batch == 0 || batch > UINT_MAX)
        return -1;
    const size_t expanded_stride = SMAUGT_DELTA_BYTES + SMAUGT_CRYPTO_BYTES;
    size_t pke_bytes = batch * SMAUGT_PKE_SECRETKEY_BYTES;
    size_t public_bytes = batch * SMAUGT_PUBLICKEY_BYTES;
    size_t message_bytes = batch * SMAUGT_MSG_BYTES;
    size_t hash_bytes = batch * 32;
    size_t expanded_bytes = batch * expanded_stride;
    size_t seed_bytes = batch * SMAUGT_DELTA_BYTES;
    size_t ciphertext_bytes = batch * SMAUGT_CIPHERTEXT_BYTES;
    size_t reencrypted_bytes = ctx->use_o2_stream ? 0 : ciphertext_bytes;
    size_t verify_diff_bytes = batch * sizeof(uint32_t);
    size_t scratch_bytes = pke_bytes + public_bytes + message_bytes +
        hash_bytes + expanded_bytes + seed_bytes + reencrypted_bytes + hash_bytes +
        expanded_bytes + verify_diff_bytes;
    if (scratch_bytes < pke_bytes ||
        ensure_scratch_capacity(ctx, scratch_bytes))
        return -1;
    uint8_t *pke_secret_keys = ctx->d_scratch;
    uint8_t *public_keys = pke_secret_keys + pke_bytes;
    uint8_t *messages = public_keys + public_bytes;
    uint8_t *pk_hashes = messages + message_bytes;
    uint8_t *primary = pk_hashes + hash_bytes;
    uint8_t *seed_r = primary + expanded_bytes;
    uint8_t *reencrypted = seed_r + seed_bytes;
    uint8_t *ct_hashes = reencrypted + reencrypted_bytes;
    uint8_t *fallback = ct_hashes + hash_bytes;
    uint32_t *verify_diff = (uint32_t *)(fallback + expanded_bytes);

    unsigned pke_blocks = (unsigned)((pke_bytes + 255) / 256);
    unsigned public_blocks = (unsigned)((public_bytes + 255) / 256);
    copy_segment_kernel<<<pke_blocks, 256, 0, ctx->stream>>>(
        pke_secret_keys, SMAUGT_PKE_SECRETKEY_BYTES, 0, d_secret_keys,
        SMAUGT_KEM_SECRETKEY_BYTES, 0, SMAUGT_PKE_SECRETKEY_BYTES, batch);
    if (check(ctx, cudaGetLastError(), "extract KEM PKE secret key launch"))
        return -1;
    copy_segment_kernel<<<public_blocks, 256, 0, ctx->stream>>>(
        public_keys, SMAUGT_PUBLICKEY_BYTES, 0, d_secret_keys,
        SMAUGT_KEM_SECRETKEY_BYTES,
        SMAUGT_PKE_SECRETKEY_BYTES + SMAUGT_T_BYTES,
        SMAUGT_PUBLICKEY_BYTES, batch);
    if (check(ctx, cudaGetLastError(), "extract KEM public key launch"))
        return -1;

    int rc = smaugt_gpu_indcpa_dec_batch_device(
        ctx, messages, pke_secret_keys, d_ciphertexts, batch);
    unsigned threads = 128;
    unsigned blocks = (unsigned)((batch + threads - 1) / threads);
    if (rc == 0) {
        rc = launch_sha3_256_batch(
            ctx, pk_hashes, 32, public_keys, SMAUGT_PUBLICKEY_BYTES,
            SMAUGT_PUBLICKEY_BYTES, batch, "KEM decaps public hash launch");
    }
    if (rc == 0) {
        rc = launch_hash_g_batch(
            ctx, primary, expanded_stride, messages, SMAUGT_MSG_BYTES,
            SMAUGT_MSG_BYTES, pk_hashes, 32, 32, batch,
            "KEM decaps primary hash launch");
    }
    if (rc == 0) {
        unsigned copy_blocks = (unsigned)((seed_bytes + 255) / 256);
        copy_segment_kernel<<<copy_blocks, 256, 0, ctx->stream>>>(
            seed_r, SMAUGT_DELTA_BYTES, 0, primary, expanded_stride, 0,
            SMAUGT_DELTA_BYTES, batch);
        rc = check(ctx, cudaGetLastError(), "KEM decaps seed split launch");
    }
    if (rc == 0 && ctx->use_o2_stream) {
        rc = check(ctx, cudaMemsetAsync(verify_diff, 0, verify_diff_bytes,
                                        ctx->stream),
                   "clear streaming verify diff");
    }
    if (rc == 0)
        rc = ctx->use_o2_stream
                 ? smaugt_gpu_indcpa_enc_batch_device_stream_verify(
                       ctx, verify_diff, d_ciphertexts, public_keys, messages,
                       seed_r, batch)
                 : smaugt_gpu_indcpa_enc_batch_device(
                       ctx, reencrypted, public_keys, messages, seed_r, batch);
    if (rc == 0) {
        rc = launch_sha3_256_batch(
            ctx, ct_hashes, 32, d_ciphertexts, SMAUGT_CIPHERTEXT_BYTES,
            SMAUGT_CIPHERTEXT_BYTES, batch,
            "KEM decaps ciphertext hash launch");
    }
    if (rc == 0) {
        rc = launch_hash_g_batch(
            ctx, fallback, expanded_stride,
            d_secret_keys + SMAUGT_PKE_SECRETKEY_BYTES,
            SMAUGT_KEM_SECRETKEY_BYTES, SMAUGT_T_BYTES,
            ct_hashes, 32, 32, batch, "KEM decaps fallback hash launch");
    }
    if (rc == 0 && ctx->use_o2_stream) {
        verify_select_stream_kernel<<<blocks, threads, 0, ctx->stream>>>(
            d_shared_secrets, verify_diff, primary, fallback, batch);
        rc = check(ctx, cudaGetLastError(),
                   "KEM decaps streaming verify/select launch");
    } else if (rc == 0) {
        verify_select_kernel<<<blocks, threads, 0, ctx->stream>>>(
            d_shared_secrets, d_ciphertexts, reencrypted, primary, fallback,
            batch);
        rc = check(ctx, cudaGetLastError(), "KEM decaps verify/select launch");
    }
    return rc;
}

extern "C" int smaugt_gpu_kem_dec_batch(
    smaugt_gpu_context *ctx, uint8_t *shared_secrets,
    const uint8_t *ciphertexts, const uint8_t *secret_keys, size_t batch) {
    if (ctx == NULL || shared_secrets == NULL || ciphertexts == NULL ||
        secret_keys == NULL || batch == 0 ||
        batch > SIZE_MAX / (SMAUGT_CIPHERTEXT_BYTES +
                            SMAUGT_KEM_SECRETKEY_BYTES))
        return -1;
    size_t ciphertext_bytes = batch * SMAUGT_CIPHERTEXT_BYTES;
    size_t secret_key_bytes = batch * SMAUGT_KEM_SECRETKEY_BYTES;
    size_t shared_secret_bytes = batch * SMAUGT_CRYPTO_BYTES;
    if (ensure_byte_capacity(ctx, ciphertext_bytes + secret_key_bytes,
                             shared_secret_bytes))
        return -1;
    uint8_t *d_ciphertexts = ctx->d_bytes_in;
    uint8_t *d_secret_keys = d_ciphertexts + ciphertext_bytes;
    if (check(ctx, cudaMemcpyAsync(d_ciphertexts, ciphertexts,
                                  ciphertext_bytes, cudaMemcpyHostToDevice,
                                  ctx->stream), "H2D(KEM ciphertexts)") ||
        check(ctx, cudaMemcpyAsync(d_secret_keys, secret_keys,
                                  secret_key_bytes, cudaMemcpyHostToDevice,
                                  ctx->stream), "H2D(KEM secret keys)"))
        return -1;
    int rc = smaugt_gpu_kem_dec_batch_device(
        ctx, ctx->d_bytes_out, d_ciphertexts, d_secret_keys, batch);
    if (rc == 0 && check(ctx, cudaMemcpyAsync(
            shared_secrets, ctx->d_bytes_out, shared_secret_bytes,
            cudaMemcpyDeviceToHost, ctx->stream), "D2H(KEM shared secrets)"))
        rc = -1;
    if (rc == 0)
        rc = check(ctx, cudaStreamSynchronize(ctx->stream),
                   "KEM decapsulation sync");
    return rc;
}

extern "C" const char *smaugt_gpu_last_error(
    const smaugt_gpu_context *ctx) {
    return ctx == NULL ? NULL : ctx->error;
}

extern "C" int smaugt_gpu_synchronize(smaugt_gpu_context *ctx) {
    if (ctx == NULL)
        return -1;
    return check(ctx, cudaStreamSynchronize(ctx->stream), "context sync");
}

static int layout_device(smaugt_gpu_context *ctx, uint8_t *d_out,
                         const uint8_t *d_in, size_t item_bytes,
                         size_t batch, bool to_soa) {
    if (ctx == NULL || d_out == NULL || d_in == NULL || item_bytes == 0 ||
        batch == 0 || item_bytes > SIZE_MAX / batch)
        return -1;
    size_t total = item_bytes * batch;
    unsigned threads = 256;
    size_t block_count = (total + threads - 1) / threads;
    if (block_count > UINT_MAX)
        return -1;
    aos_soa_kernel<<<(unsigned)block_count, threads, 0, ctx->stream>>>(
        d_out, d_in, item_bytes, batch, to_soa);
    return check(ctx, cudaGetLastError(), to_soa ? "AoS to SoA launch"
                                                 : "SoA to AoS launch");
}

extern "C" int smaugt_gpu_aos_to_soa_device(
    smaugt_gpu_context *ctx, uint8_t *d_soa, const uint8_t *d_aos,
    size_t item_bytes, size_t batch) {
    return layout_device(ctx, d_soa, d_aos, item_bytes, batch, true);
}

extern "C" int smaugt_gpu_soa_to_aos_device(
    smaugt_gpu_context *ctx, uint8_t *d_aos, const uint8_t *d_soa,
    size_t item_bytes, size_t batch) {
    return layout_device(ctx, d_aos, d_soa, item_bytes, batch, false);
}

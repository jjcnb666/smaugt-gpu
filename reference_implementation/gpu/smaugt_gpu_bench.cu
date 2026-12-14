// SPDX-License-Identifier: MIT

#include "smaugt_gpu_api.h"

extern "C" {
#include "api.h"
#include "toomcook.h"
#include "poly.h"
#include "fips202.h"
#include "dg.h"
#include "indcpa.h"
#include "key.h"
}

#include <cuda_runtime.h>
#include <chrono>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned long long splitmix64(unsigned long long *state) {
    unsigned long long z;
    *state += 0x9e3779b97f4a7c15ULL;
    z = *state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double elapsed_ms(std::chrono::steady_clock::time_point start,
                         std::chrono::steady_clock::time_point stop) {
    return std::chrono::duration<double, std::milli>(stop - start).count();
}

static int kem_throughput(smaugt_gpu_context *ctx, size_t batch,
                          unsigned long long *seed) {
    uint8_t *d = (uint8_t *)malloc(batch * SMAUGT_T_BYTES);
    uint8_t *key_seeds = (uint8_t *)malloc(batch * SMAUGT_CRYPTO_BYTES);
    uint8_t *messages = (uint8_t *)malloc(batch * SMAUGT_MSG_BYTES);
    uint8_t *pks = (uint8_t *)malloc(batch * SMAUGT_PUBLICKEY_BYTES);
    uint8_t *sks = (uint8_t *)malloc(batch * SMAUGT_KEM_SECRETKEY_BYTES);
    uint8_t *cts = (uint8_t *)malloc(batch * SMAUGT_CIPHERTEXT_BYTES);
    uint8_t *ss_enc = (uint8_t *)malloc(batch * SMAUGT_CRYPTO_BYTES);
    uint8_t *ss_dec = (uint8_t *)malloc(batch * SMAUGT_CRYPTO_BYTES);
    if (!d || !key_seeds || !messages || !pks || !sks || !cts || !ss_enc ||
        !ss_dec)
        return -1;
    for (size_t i = 0; i < batch * SMAUGT_T_BYTES; ++i)
        d[i] = (uint8_t)splitmix64(seed);
    for (size_t i = 0; i < batch * SMAUGT_CRYPTO_BYTES; ++i)
        key_seeds[i] = (uint8_t)splitmix64(seed);
    for (size_t i = 0; i < batch * SMAUGT_MSG_BYTES; ++i)
        messages[i] = (uint8_t)splitmix64(seed);

    auto t0 = std::chrono::steady_clock::now();
    int rc = smaugt_gpu_kem_keypair_batch(ctx, pks, sks, d, key_seeds, batch);
    auto t1 = std::chrono::steady_clock::now();
    if (rc == 0)
        rc = smaugt_gpu_kem_enc_batch(ctx, cts, ss_enc, pks, messages, batch);
    auto t2 = std::chrono::steady_clock::now();
    if (rc == 0)
        rc = smaugt_gpu_kem_dec_batch(ctx, ss_dec, cts, sks, batch);
    auto t3 = std::chrono::steady_clock::now();
    double keygen_ms = elapsed_ms(t0, t1);
    double enc_ms = elapsed_ms(t1, t2);
    double dec_ms = elapsed_ms(t2, t3);
    size_t mismatches = 0;
    if (rc == 0)
        for (size_t i = 0; i < batch * SMAUGT_CRYPTO_BYTES; ++i)
            mismatches += ss_enc[i] != ss_dec[i];
    printf("kem_throughput batch=%zu keygen_ms=%.3f keygen_ops_s=%.0f "
           "enc_ms=%.3f enc_ops_s=%.0f dec_ms=%.3f dec_ops_s=%.0f "
           "ss_mismatches=%zu\n",
           batch, keygen_ms, batch * 1000.0 / keygen_ms,
           enc_ms, batch * 1000.0 / enc_ms,
           dec_ms, batch * 1000.0 / dec_ms, mismatches);
    free(d); free(key_seeds); free(messages); free(pks); free(sks); free(cts);
    free(ss_enc); free(ss_dec);
    return rc || mismatches ? -1 : 0;
}

static int kem_device_throughput(smaugt_gpu_context *ctx, size_t batch,
                                 unsigned long long *seed) {
    size_t d_bytes = batch * SMAUGT_T_BYTES;
    size_t seed_bytes = batch * SMAUGT_CRYPTO_BYTES;
    size_t message_bytes = batch * SMAUGT_MSG_BYTES;
    size_t public_bytes = batch * SMAUGT_PUBLICKEY_BYTES;
    size_t secret_bytes = batch * SMAUGT_KEM_SECRETKEY_BYTES;
    size_t ciphertext_bytes = batch * SMAUGT_CIPHERTEXT_BYTES;
    size_t shared_bytes = batch * SMAUGT_CRYPTO_BYTES;
    uint8_t *d_host = (uint8_t *)malloc(d_bytes);
    uint8_t *seed_host = (uint8_t *)malloc(seed_bytes);
    uint8_t *message_host = (uint8_t *)malloc(message_bytes);
    uint8_t *ss_enc_host = (uint8_t *)malloc(shared_bytes);
    uint8_t *ss_dec_host = (uint8_t *)malloc(shared_bytes);
    uint8_t *d_d = NULL, *d_seeds = NULL, *d_messages = NULL;
    uint8_t *d_pks = NULL, *d_sks = NULL, *d_cts = NULL;
    uint8_t *d_ss_enc = NULL, *d_ss_dec = NULL;
    if (!d_host || !seed_host || !message_host || !ss_enc_host ||
        !ss_dec_host)
        return -1;
    for (size_t i = 0; i < d_bytes; ++i)
        d_host[i] = (uint8_t)splitmix64(seed);
    for (size_t i = 0; i < seed_bytes; ++i)
        seed_host[i] = (uint8_t)splitmix64(seed);
    for (size_t i = 0; i < message_bytes; ++i)
        message_host[i] = (uint8_t)splitmix64(seed);

    cudaError_t err = cudaMalloc((void **)&d_d, d_bytes);
    if (err == cudaSuccess)
        err = cudaMalloc((void **)&d_seeds, seed_bytes);
    if (err == cudaSuccess)
        err = cudaMalloc((void **)&d_messages, message_bytes);
    if (err == cudaSuccess)
        err = cudaMalloc((void **)&d_pks, public_bytes);
    if (err == cudaSuccess)
        err = cudaMalloc((void **)&d_sks, secret_bytes);
    if (err == cudaSuccess)
        err = cudaMalloc((void **)&d_cts, ciphertext_bytes);
    if (err == cudaSuccess)
        err = cudaMalloc((void **)&d_ss_enc, shared_bytes);
    if (err == cudaSuccess)
        err = cudaMalloc((void **)&d_ss_dec, shared_bytes);
    if (err == cudaSuccess)
        err = cudaMemcpy(d_d, d_host, d_bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess)
        err = cudaMemcpy(d_seeds, seed_host, seed_bytes,
                         cudaMemcpyHostToDevice);
    if (err == cudaSuccess)
        err = cudaMemcpy(d_messages, message_host, message_bytes,
                         cudaMemcpyHostToDevice);

    auto t0 = std::chrono::steady_clock::now();
    int rc = err == cudaSuccess ? smaugt_gpu_kem_keypair_batch_device(
        ctx, d_pks, d_sks, d_d, d_seeds, batch) : -1;
    if (rc == 0)
        rc = smaugt_gpu_synchronize(ctx);
    auto t1 = std::chrono::steady_clock::now();
    if (rc == 0)
        rc = smaugt_gpu_kem_enc_batch_device(
            ctx, d_cts, d_ss_enc, d_pks, d_messages, batch);
    if (rc == 0)
        rc = smaugt_gpu_synchronize(ctx);
    auto t2 = std::chrono::steady_clock::now();
    if (rc == 0)
        rc = smaugt_gpu_kem_dec_batch_device(
            ctx, d_ss_dec, d_cts, d_sks, batch);
    if (rc == 0)
        rc = smaugt_gpu_synchronize(ctx);
    auto t3 = std::chrono::steady_clock::now();
    if (rc == 0)
        err = cudaMemcpy(ss_enc_host, d_ss_enc, shared_bytes,
                         cudaMemcpyDeviceToHost);
    if (rc == 0 && err == cudaSuccess)
        err = cudaMemcpy(ss_dec_host, d_ss_dec, shared_bytes,
                         cudaMemcpyDeviceToHost);
    size_t mismatches = 0;
    if (rc == 0 && err == cudaSuccess)
        for (size_t i = 0; i < shared_bytes; ++i)
            mismatches += ss_enc_host[i] != ss_dec_host[i];
    else
        mismatches = 1;
    double keygen_ms = elapsed_ms(t0, t1);
    double enc_ms = elapsed_ms(t1, t2);
    double dec_ms = elapsed_ms(t2, t3);
    printf("kem_device_pipeline batch=%zu keygen_ms=%.3f keygen_ops_s=%.0f "
           "enc_ms=%.3f enc_ops_s=%.0f dec_ms=%.3f dec_ops_s=%.0f "
           "ss_mismatches=%zu\n",
           batch, keygen_ms, batch * 1000.0 / keygen_ms,
           enc_ms, batch * 1000.0 / enc_ms,
           dec_ms, batch * 1000.0 / dec_ms, mismatches);

    cudaFree(d_d); cudaFree(d_seeds); cudaFree(d_messages); cudaFree(d_pks);
    cudaFree(d_sks); cudaFree(d_cts); cudaFree(d_ss_enc); cudaFree(d_ss_dec);
    free(d_host); free(seed_host); free(message_host);
    free(ss_enc_host); free(ss_dec_host);
    return rc || err != cudaSuccess || mismatches ? -1 : 0;
}

static const char *arithmetic_ablation_name(int mode) {
    switch (mode) {
    case 1: return "B0m-schoolbook-materialized";
    case 2: return "B1-Toom-materialized";
    case 3: return "B2-O1-fused-plus-vector-Toom-materialized";
    case 4: return "B3-O1-and-O4-fused-Toom";
    default: return "B0-fused-schoolbook";
    }
}

static int layout_test(smaugt_gpu_context *ctx, size_t batch,
                       unsigned long long *seed) {
    const size_t item_bytes = SMAUGT_MSG_BYTES;
    size_t bytes = batch * item_bytes;
    uint8_t *host = (uint8_t *)malloc(bytes);
    uint8_t *roundtrip = (uint8_t *)malloc(bytes);
    uint8_t *d_aos = NULL, *d_soa = NULL, *d_roundtrip = NULL;
    if (!host || !roundtrip)
        return -1;
    for (size_t i = 0; i < bytes; ++i)
        host[i] = (uint8_t)splitmix64(seed);
    cudaError_t err = cudaMalloc((void **)&d_aos, bytes);
    if (err == cudaSuccess)
        err = cudaMalloc((void **)&d_soa, bytes);
    if (err == cudaSuccess)
        err = cudaMalloc((void **)&d_roundtrip, bytes);
    if (err == cudaSuccess)
        err = cudaMemcpy(d_aos, host, bytes, cudaMemcpyHostToDevice);
    int rc = err == cudaSuccess ?
        smaugt_gpu_aos_to_soa_device(ctx, d_soa, d_aos, item_bytes, batch) : -1;
    if (rc == 0)
        rc = smaugt_gpu_soa_to_aos_device(ctx, d_roundtrip, d_soa,
                                          item_bytes, batch);
    if (rc == 0)
        rc = smaugt_gpu_synchronize(ctx);
    if (rc == 0)
        err = cudaMemcpy(roundtrip, d_roundtrip, bytes, cudaMemcpyDeviceToHost);
    size_t mismatches = 0;
    if (rc == 0 && err == cudaSuccess)
        for (size_t i = 0; i < bytes; ++i)
            mismatches += host[i] != roundtrip[i];
    else
        mismatches = 1;
    printf("layout batch=%zu mismatches=%zu\n", batch, mismatches);
    cudaFree(d_aos); cudaFree(d_soa); cudaFree(d_roundtrip);
    free(host); free(roundtrip);
    return rc || err != cudaSuccess || mismatches ? -1 : 0;
}

static void check_poly_reference(int16_t *out, const int16_t *a,
                                 const int16_t *b, size_t batch) {
    for (size_t n = 0; n < batch; ++n) {
        int16_t *dst = out + n * SMAUGT_N;
        memset(dst, 0, SMAUGT_N * sizeof(int16_t));
        poly_mul_acc(a + n * SMAUGT_N, b + n * SMAUGT_N, dst);
    }
}

static void check_matrix_reference(int16_t *out, const int16_t *a,
                                   const int16_t *b, size_t batch,
                                   int subtract, int transpose) {
    for (size_t n = 0; n < batch; ++n) {
        const polyvec *matrix = (const polyvec *)(a + n * SMAUGT_K * SMAUGT_K *
                                                   SMAUGT_N);
        const polyvec *vector =
            (const polyvec *)(b + n * SMAUGT_K * SMAUGT_N);
        polyvec *result = (polyvec *)(out + n * SMAUGT_K * SMAUGT_N);
        if (subtract)
            matrix_vec_mult_sub(result, matrix, vector);
        else if (transpose)
            matrix_vec_mult_add(result, matrix, vector);
    }
}

static int matrix_test(smaugt_gpu_context *ctx, size_t batch,
                       unsigned long long *seed) {
    size_t matrix_elements = batch * SMAUGT_K * SMAUGT_K * SMAUGT_N;
    size_t vector_elements = batch * SMAUGT_K * SMAUGT_N;
    int16_t *matrix = (int16_t *)malloc(matrix_elements * sizeof(int16_t));
    int16_t *vector = (int16_t *)malloc(vector_elements * sizeof(int16_t));
    int16_t *cpu = (int16_t *)calloc(vector_elements, sizeof(int16_t));
    int16_t *gpu = (int16_t *)calloc(vector_elements, sizeof(int16_t));
    if (!matrix || !vector || !cpu || !gpu)
        return -1;
    for (size_t i = 0; i < matrix_elements; ++i)
        matrix[i] = (int16_t)splitmix64(seed);
    for (size_t i = 0; i < vector_elements; ++i)
        vector[i] = (int16_t)splitmix64(seed);

    check_matrix_reference(cpu, matrix, vector, batch, 0, 1);
    int rc = smaugt_gpu_matrix_vec_batch(
        ctx, gpu, matrix, vector, batch, SMAUGT_MODULUS_16_LOG_Q, 0, 1);
    size_t mismatches = 0;
    if (rc == 0)
        for (size_t i = 0; i < vector_elements; ++i)
            mismatches += gpu[i] != cpu[i];
    printf("matrix_add batch=%zu mismatches=%zu\n", batch, mismatches);

    memset(cpu, 0, vector_elements * sizeof(int16_t));
    memset(gpu, 0, vector_elements * sizeof(int16_t));
    check_matrix_reference(cpu, matrix, vector, batch, 1, 0);
    if (rc == 0)
        rc = smaugt_gpu_matrix_vec_batch(
            ctx, gpu, matrix, vector, batch, SMAUGT_MODULUS_16_LOG_Q, 1, 0);
    size_t subtract_mismatches = 0;
    if (rc == 0)
        for (size_t i = 0; i < vector_elements; ++i)
            subtract_mismatches += gpu[i] != cpu[i];
    printf("matrix_sub batch=%zu mismatches=%zu\n", batch,
           subtract_mismatches);
    free(matrix); free(vector); free(cpu); free(gpu);
    return rc || mismatches || subtract_mismatches ? -1 : 0;
}

static int matrix_o1_benchmark(smaugt_gpu_context *ctx, size_t batch,
                               unsigned long long *seed) {
    size_t matrix_elements = batch * SMAUGT_K * SMAUGT_K * SMAUGT_N;
    size_t vector_elements = batch * SMAUGT_K * SMAUGT_N;
    int16_t *matrix = (int16_t *)malloc(matrix_elements * sizeof(int16_t));
    int16_t *vector = (int16_t *)malloc(vector_elements * sizeof(int16_t));
    int16_t *v0 = (int16_t *)calloc(vector_elements, sizeof(int16_t));
    int16_t *v2 = (int16_t *)calloc(vector_elements, sizeof(int16_t));
    if (!matrix || !vector || !v0 || !v2) {
        free(matrix); free(vector); free(v0); free(v2);
        return -1;
    }
    for (size_t i = 0; i < matrix_elements; ++i)
        matrix[i] = (int16_t)splitmix64(seed);
    for (size_t i = 0; i < vector_elements; ++i)
        vector[i] = (int16_t)splitmix64(seed);

    auto t0 = std::chrono::steady_clock::now();
    int rc = smaugt_gpu_matrix_vec_batch(
        ctx, v0, matrix, vector, batch, SMAUGT_MODULUS_16_LOG_Q, 0, 1);
    auto t1 = std::chrono::steady_clock::now();
    if (rc == 0)
        rc = smaugt_gpu_matrix_vec_toom_fused_batch(
            ctx, v2, matrix, vector, batch, SMAUGT_MODULUS_16_LOG_Q, 0, 1);
    auto t2 = std::chrono::steady_clock::now();
    size_t add_mismatches = 0;
    if (rc == 0)
        for (size_t i = 0; i < vector_elements; ++i)
            add_mismatches += v0[i] != v2[i];

    memset(v0, 0, vector_elements * sizeof(int16_t));
    memset(v2, 0, vector_elements * sizeof(int16_t));
    auto t3 = std::chrono::steady_clock::now();
    if (rc == 0)
        rc = smaugt_gpu_matrix_vec_batch(
            ctx, v0, matrix, vector, batch, SMAUGT_MODULUS_16_LOG_Q, 1, 0);
    auto t4 = std::chrono::steady_clock::now();
    if (rc == 0)
        rc = smaugt_gpu_matrix_vec_toom_fused_batch(
            ctx, v2, matrix, vector, batch, SMAUGT_MODULUS_16_LOG_Q, 1, 0);
    auto t5 = std::chrono::steady_clock::now();
    size_t sub_mismatches = 0;
    if (rc == 0)
        for (size_t i = 0; i < vector_elements; ++i)
            sub_mismatches += v0[i] != v2[i];

    double v0_add_ms = elapsed_ms(t0, t1);
    double v2_add_ms = elapsed_ms(t1, t2);
    double v0_sub_ms = elapsed_ms(t3, t4);
    double v2_sub_ms = elapsed_ms(t4, t5);
    printf("matrix_o1 batch=%zu add_v0_ms=%.3f add_fused_ms=%.3f "
           "sub_v0_ms=%.3f sub_fused_ms=%.3f add_mismatches=%zu "
           "sub_mismatches=%zu\n", batch, v0_add_ms, v2_add_ms,
           v0_sub_ms, v2_sub_ms, add_mismatches, sub_mismatches);
    free(matrix); free(vector); free(v0); free(v2);
    return rc || add_mismatches || sub_mismatches ? -1 : 0;
}

static int vec_o4_benchmark(smaugt_gpu_context *ctx, size_t batch,
                            unsigned long long *seed) {
    size_t verify_batch = batch < 64 ? batch : 64;
    size_t vector_elements = batch * SMAUGT_K * SMAUGT_N;
    size_t out_elements = batch * SMAUGT_N;
    int16_t *a = (int16_t *)malloc(vector_elements * sizeof(int16_t));
    int16_t *b = (int16_t *)malloc(vector_elements * sizeof(int16_t));
    int16_t *initial = (int16_t *)malloc(out_elements * sizeof(int16_t));
    int16_t *cpu = (int16_t *)malloc(out_elements * sizeof(int16_t));
    int16_t *v0 = (int16_t *)malloc(out_elements * sizeof(int16_t));
    int16_t *o4 = (int16_t *)malloc(out_elements * sizeof(int16_t));
    if (!a || !b || !initial || !cpu || !v0 || !o4) {
        free(a); free(b); free(initial); free(cpu); free(v0); free(o4);
        return -1;
    }
    for (size_t i = 0; i < vector_elements; ++i) {
        a[i] = (int16_t)splitmix64(seed);
        b[i] = (int16_t)splitmix64(seed);
    }
    for (size_t i = 0; i < out_elements; ++i)
        initial[i] = (int16_t)splitmix64(seed);
    memcpy(cpu, initial, out_elements * sizeof(int16_t));
    memcpy(v0, initial, out_elements * sizeof(int16_t));
    memcpy(o4, initial, out_elements * sizeof(int16_t));
    for (size_t n = 0; n < verify_batch; ++n)
        vec_vec_mult_add(
            (poly *)(cpu + n * SMAUGT_N),
            (const polyvec *)(a + n * SMAUGT_K * SMAUGT_N),
            (const polyvec *)(b + n * SMAUGT_K * SMAUGT_N),
            SMAUGT_MODULUS_16_LOG_Q);

    auto t0 = std::chrono::steady_clock::now();
    if (smaugt_gpu_set_o4_vec_toom_mode(ctx, 0)) {
        free(a); free(b); free(initial); free(cpu); free(v0); free(o4);
        return -1;
    }
    int rc = smaugt_gpu_vec_vec_batch(
        ctx, v0, a, b, batch, SMAUGT_MODULUS_16_LOG_Q);
    auto t1 = std::chrono::steady_clock::now();
    if (rc == 0 && smaugt_gpu_set_o4_vec_toom_mode(ctx, 1))
        rc = -1;
    if (rc == 0)
        rc = smaugt_gpu_vec_vec_toom_exact_batch(
            ctx, o4, a, b, batch, SMAUGT_MODULUS_16_LOG_Q);
    auto t2 = std::chrono::steady_clock::now();
    size_t v0_mismatches = 0, o4_mismatches = 0;
    if (rc == 0)
        for (size_t i = 0; i < verify_batch * SMAUGT_N; ++i) {
            v0_mismatches += v0[i] != cpu[i];
            o4_mismatches += o4[i] != cpu[i];
        }
    printf("vec_o4 batch=%zu verified=%zu v0_ms=%.3f o4_ms=%.3f "
           "v0_mismatches=%zu o4_mismatches=%zu\n",
           batch, verify_batch, elapsed_ms(t0, t1), elapsed_ms(t1, t2),
           v0_mismatches, o4_mismatches);
    free(a); free(b); free(initial); free(cpu); free(v0); free(o4);
    return rc || v0_mismatches || o4_mismatches ? -1 : 0;
}

static int expansion_test(smaugt_gpu_context *ctx, size_t batch,
                          unsigned long long *seed) {
    size_t seed_bytes = batch * SMAUGT_CRYPTO_BYTES;
    uint8_t *seeds = (uint8_t *)malloc(seed_bytes);
    size_t shake_stride = SMAUGT_CBDSEED_BYTES;
    uint8_t *shake_cpu = (uint8_t *)malloc(batch * shake_stride);
    uint8_t *shake_gpu = (uint8_t *)malloc(batch * shake_stride);
    size_t a_elements = batch * SMAUGT_K * SMAUGT_K * SMAUGT_N;
    size_t r_elements = batch * SMAUGT_K * SMAUGT_N;
    int16_t *a_cpu = (int16_t *)malloc(a_elements * sizeof(int16_t));
    int16_t *a_gpu = (int16_t *)malloc(a_elements * sizeof(int16_t));
    int16_t *r_cpu = (int16_t *)malloc(r_elements * sizeof(int16_t));
    int16_t *r_gpu = (int16_t *)malloc(r_elements * sizeof(int16_t));
    if (!seeds || !shake_cpu || !shake_gpu || !a_cpu || !a_gpu || !r_cpu ||
        !r_gpu)
        return -1;
    for (size_t i = 0; i < seed_bytes; ++i)
        seeds[i] = (uint8_t)splitmix64(seed);

    for (size_t i = 0; i < batch; ++i) {
        shake256(shake_cpu + i * shake_stride, shake_stride,
                 seeds + i * SMAUGT_CRYPTO_BYTES, SMAUGT_CRYPTO_BYTES);
        expand_A((polyvec *)(a_cpu + i * SMAUGT_K * SMAUGT_K * SMAUGT_N),
                 seeds + i * SMAUGT_CRYPTO_BYTES);
        expand_r((polyvec *)(r_cpu + i * SMAUGT_K * SMAUGT_N),
                 seeds + i * SMAUGT_CRYPTO_BYTES);
    }
    int rc = smaugt_gpu_shake256_batch(
        ctx, shake_gpu, shake_stride, seeds, SMAUGT_CRYPTO_BYTES,
        SMAUGT_CRYPTO_BYTES, shake_stride, batch);
    if (rc == 0)
        rc = smaugt_gpu_expand_a_batch(ctx, a_gpu, seeds,
                                       SMAUGT_CRYPTO_BYTES, batch);
    if (rc == 0)
        rc = smaugt_gpu_expand_r_batch(ctx, r_gpu, seeds,
                                       SMAUGT_CRYPTO_BYTES, batch);
    size_t shake_mismatch = rc == 0 ?
        (size_t)(memcmp(shake_cpu, shake_gpu, batch * shake_stride) != 0) : 1;
    size_t a_mismatch = 0, r_mismatch = 0;
    if (rc == 0) {
        for (size_t i = 0; i < a_elements; ++i)
            a_mismatch += a_cpu[i] != a_gpu[i];
        for (size_t i = 0; i < r_elements; ++i)
            r_mismatch += r_cpu[i] != r_gpu[i];
    }
    printf("shake256 batch=%zu mismatch=%zu\n", batch, shake_mismatch);
    printf("expand_a batch=%zu mismatches=%zu\n", batch, a_mismatch);
    printf("expand_r batch=%zu mismatches=%zu\n", batch, r_mismatch);
    free(seeds); free(shake_cpu); free(shake_gpu);
    free(a_cpu); free(a_gpu); free(r_cpu); free(r_gpu);
    return rc || shake_mismatch || a_mismatch || r_mismatch ? -1 : 0;
}

static int shake_boundary_test(smaugt_gpu_context *ctx, size_t batch,
                               unsigned long long *seed) {
    static const size_t input_lengths[] = {1, 32, 135, 136, 137, 200};
    static const size_t output_lengths[] = {1, 32, 135, 136, 137, 272};
    const size_t in_stride = 200;
    const size_t out_stride = 272;
    uint8_t *input = (uint8_t *)malloc(batch * in_stride);
    uint8_t *cpu = (uint8_t *)malloc(batch * out_stride);
    uint8_t *gpu = (uint8_t *)malloc(batch * out_stride);
    if (!input || !cpu || !gpu) {
        free(input); free(cpu); free(gpu);
        return -1;
    }
    for (size_t i = 0; i < batch * in_stride; ++i)
        input[i] = (uint8_t)splitmix64(seed);
    int rc = 0;
    size_t mismatches = 0;
    for (size_t test = 0;
         test < sizeof(input_lengths) / sizeof(input_lengths[0]); ++test) {
        memset(cpu, 0, batch * out_stride);
        memset(gpu, 0, batch * out_stride);
        for (size_t n = 0; n < batch; ++n)
            shake256(cpu + n * out_stride, output_lengths[test],
                     input + n * in_stride, input_lengths[test]);
        rc = smaugt_gpu_shake256_batch(
            ctx, gpu, out_stride, input, in_stride, input_lengths[test],
            output_lengths[test], batch);
        if (rc != 0)
            break;
        for (size_t n = 0; n < batch; ++n)
            for (size_t i = 0; i < output_lengths[test]; ++i)
                mismatches += gpu[n * out_stride + i] !=
                              cpu[n * out_stride + i];
    }
    printf("shake256_boundaries batch=%zu mismatches=%zu\n",
           batch, mismatches);
    free(input); free(cpu); free(gpu);
    return rc || mismatches ? -1 : 0;
}

static int sampler_test(smaugt_gpu_context *ctx, size_t batch,
                        unsigned long long *seed) {
    uint8_t *seeds = (uint8_t *)malloc(batch * SMAUGT_CRYPTO_BYTES);
    size_t elements = batch * SMAUGT_K * SMAUGT_N;
    int16_t *s_cpu = (int16_t *)malloc(elements * sizeof(int16_t));
    int16_t *s_gpu = (int16_t *)malloc(elements * sizeof(int16_t));
    int16_t *e_cpu = (int16_t *)malloc(elements * sizeof(int16_t));
    int16_t *e_gpu = (int16_t *)malloc(elements * sizeof(int16_t));
    if (!seeds || !s_cpu || !s_gpu || !e_cpu || !e_gpu)
        return -1;
    for (size_t i = 0; i < batch * SMAUGT_CRYPTO_BYTES; ++i)
        seeds[i] = (uint8_t)splitmix64(seed);
    for (size_t n = 0; n < batch; ++n) {
        expand_s((secret_key *)(s_cpu + n * SMAUGT_K * SMAUGT_N),
                 seeds + n * SMAUGT_CRYPTO_BYTES);
        d_gaussian((polyvec *)(e_cpu + n * SMAUGT_K * SMAUGT_N),
                   seeds + n * SMAUGT_CRYPTO_BYTES);
    }
    int rc = smaugt_gpu_expand_s_batch(ctx, s_gpu, seeds,
                                       SMAUGT_CRYPTO_BYTES, batch);
    if (rc == 0)
        rc = smaugt_gpu_d_gaussian_batch(ctx, e_gpu, seeds,
                                         SMAUGT_CRYPTO_BYTES, batch);
    size_t s_mismatches = 0, e_mismatches = 0;
    if (rc == 0) {
        for (size_t i = 0; i < elements; ++i) {
            s_mismatches += s_cpu[i] != s_gpu[i];
            e_mismatches += e_cpu[i] != e_gpu[i];
        }
    }
    printf("samplers batch=%zu hwt_mismatches=%zu gaussian_mismatches=%zu\n",
           batch, s_mismatches, e_mismatches);
    free(seeds); free(s_cpu); free(s_gpu); free(e_cpu); free(e_gpu);
    return rc || s_mismatches || e_mismatches ? -1 : 0;
}

static int indcpa_test(smaugt_gpu_context *ctx, size_t batch,
                       unsigned long long *seed) {
    uint8_t *pks = (uint8_t *)malloc(batch * SMAUGT_PUBLICKEY_BYTES);
    uint8_t *sks = (uint8_t *)malloc(batch * SMAUGT_PKE_SECRETKEY_BYTES);
    uint8_t *messages = (uint8_t *)malloc(batch * SMAUGT_MSG_BYTES);
    uint8_t *coins = (uint8_t *)malloc(batch * SMAUGT_DELTA_BYTES);
    uint8_t *cpu = (uint8_t *)malloc(batch * SMAUGT_CIPHERTEXT_BYTES);
    uint8_t *gpu = (uint8_t *)malloc(batch * SMAUGT_CIPHERTEXT_BYTES);
    if (!pks || !sks || !messages || !coins || !cpu || !gpu)
        return -1;
    for (size_t n = 0; n < batch; ++n) {
        uint8_t key_seed[SMAUGT_CRYPTO_BYTES];
        for (size_t i = 0; i < sizeof(key_seed); ++i)
            key_seed[i] = (uint8_t)splitmix64(seed);
        for (size_t i = 0; i < SMAUGT_MSG_BYTES; ++i)
            messages[n * SMAUGT_MSG_BYTES + i] = (uint8_t)splitmix64(seed);
        for (size_t i = 0; i < SMAUGT_DELTA_BYTES; ++i)
            coins[n * SMAUGT_DELTA_BYTES + i] = (uint8_t)splitmix64(seed);
        indcpa_keypair(pks + n * SMAUGT_PUBLICKEY_BYTES,
                       sks + n * SMAUGT_PKE_SECRETKEY_BYTES, key_seed);
        indcpa_enc(cpu + n * SMAUGT_CIPHERTEXT_BYTES,
                   pks + n * SMAUGT_PUBLICKEY_BYTES,
                   messages + n * SMAUGT_MSG_BYTES,
                   coins + n * SMAUGT_DELTA_BYTES);
    }
    int rc = smaugt_gpu_indcpa_enc_batch(ctx, gpu, pks, messages, coins, batch);
    size_t mismatches = 0;
    if (rc == 0)
        for (size_t i = 0; i < batch * SMAUGT_CIPHERTEXT_BYTES; ++i)
            mismatches += cpu[i] != gpu[i];
    printf("indcpa_enc batch=%zu mismatches=%zu\n", batch, mismatches);
    free(pks); free(sks); free(messages); free(coins); free(cpu); free(gpu);
    return rc || mismatches ? -1 : 0;
}

static int kem_enc_test(smaugt_gpu_context *ctx, size_t batch,
                        unsigned long long *seed) {
    uint8_t *pks = (uint8_t *)malloc(batch * SMAUGT_PUBLICKEY_BYTES);
    uint8_t *sks = (uint8_t *)malloc(batch * SMAUGT_KEM_SECRETKEY_BYTES);
    uint8_t *messages = (uint8_t *)malloc(batch * SMAUGT_MSG_BYTES);
    uint8_t *ct_cpu = (uint8_t *)malloc(batch * SMAUGT_CIPHERTEXT_BYTES);
    uint8_t *ct_gpu = (uint8_t *)malloc(batch * SMAUGT_CIPHERTEXT_BYTES);
    uint8_t *ss_cpu = (uint8_t *)malloc(batch * SMAUGT_CRYPTO_BYTES);
    uint8_t *ss_gpu = (uint8_t *)malloc(batch * SMAUGT_CRYPTO_BYTES);
    if (!pks || !sks || !messages || !ct_cpu || !ct_gpu || !ss_cpu || !ss_gpu)
        return -1;
    for (size_t n = 0; n < batch; ++n) {
        uint8_t d[SMAUGT_T_BYTES], key_seed[SMAUGT_CRYPTO_BYTES];
        for (size_t i = 0; i < sizeof(d); ++i)
            d[i] = (uint8_t)splitmix64(seed);
        for (size_t i = 0; i < sizeof(key_seed); ++i)
            key_seed[i] = (uint8_t)splitmix64(seed);
        for (size_t i = 0; i < SMAUGT_MSG_BYTES; ++i)
            messages[n * SMAUGT_MSG_BYTES + i] = (uint8_t)splitmix64(seed);
        crypto_kem_keypair_internal(pks + n * SMAUGT_PUBLICKEY_BYTES,
                                    sks + n * SMAUGT_KEM_SECRETKEY_BYTES,
                                    d, key_seed);
        crypto_kem_enc_internal(ct_cpu + n * SMAUGT_CIPHERTEXT_BYTES,
                                ss_cpu + n * SMAUGT_CRYPTO_BYTES,
                                pks + n * SMAUGT_PUBLICKEY_BYTES,
                                messages + n * SMAUGT_MSG_BYTES);
    }
    int rc = smaugt_gpu_kem_enc_batch(ctx, ct_gpu, ss_gpu, pks, messages,
                                      batch);
    size_t ct_mismatches = 0, ss_mismatches = 0;
    if (rc == 0) {
        for (size_t i = 0; i < batch * SMAUGT_CIPHERTEXT_BYTES; ++i)
            ct_mismatches += ct_cpu[i] != ct_gpu[i];
        for (size_t i = 0; i < batch * SMAUGT_CRYPTO_BYTES; ++i)
            ss_mismatches += ss_cpu[i] != ss_gpu[i];
    }
    printf("kem_enc batch=%zu ct_mismatches=%zu ss_mismatches=%zu\n", batch,
           ct_mismatches, ss_mismatches);
    free(pks); free(sks); free(messages); free(ct_cpu); free(ct_gpu);
    free(ss_cpu); free(ss_gpu);
    return rc || ct_mismatches || ss_mismatches ? -1 : 0;
}

static int kem_dec_test(smaugt_gpu_context *ctx, size_t batch,
                        unsigned long long *seed) {
    uint8_t *pks = (uint8_t *)malloc(batch * SMAUGT_PUBLICKEY_BYTES);
    uint8_t *sks = (uint8_t *)malloc(batch * SMAUGT_KEM_SECRETKEY_BYTES);
    uint8_t *messages = (uint8_t *)malloc(batch * SMAUGT_MSG_BYTES);
    uint8_t *cts = (uint8_t *)malloc(batch * SMAUGT_CIPHERTEXT_BYTES);
    uint8_t *cpu = (uint8_t *)malloc(batch * SMAUGT_CRYPTO_BYTES);
    uint8_t *gpu = (uint8_t *)malloc(batch * SMAUGT_CRYPTO_BYTES);
    if (!pks || !sks || !messages || !cts || !cpu || !gpu)
        return -1;
    for (size_t n = 0; n < batch; ++n) {
        uint8_t d[SMAUGT_T_BYTES], key_seed[SMAUGT_CRYPTO_BYTES];
        for (size_t i = 0; i < sizeof(d); ++i)
            d[i] = (uint8_t)splitmix64(seed);
        for (size_t i = 0; i < sizeof(key_seed); ++i)
            key_seed[i] = (uint8_t)splitmix64(seed);
        for (size_t i = 0; i < SMAUGT_MSG_BYTES; ++i)
            messages[n * SMAUGT_MSG_BYTES + i] = (uint8_t)splitmix64(seed);
        crypto_kem_keypair_internal(pks + n * SMAUGT_PUBLICKEY_BYTES,
                                    sks + n * SMAUGT_KEM_SECRETKEY_BYTES,
                                    d, key_seed);
        crypto_kem_enc_internal(cts + n * SMAUGT_CIPHERTEXT_BYTES,
                                cpu + n * SMAUGT_CRYPTO_BYTES,
                                pks + n * SMAUGT_PUBLICKEY_BYTES,
                                messages + n * SMAUGT_MSG_BYTES);
    }
    int rc = smaugt_gpu_kem_dec_batch(ctx, gpu, cts, sks, batch);
    size_t valid_mismatches = 0;
    if (rc == 0)
        for (size_t i = 0; i < batch * SMAUGT_CRYPTO_BYTES; ++i)
            valid_mismatches += cpu[i] != gpu[i];

    for (size_t n = 0; n < batch; ++n) {
        cts[n * SMAUGT_CIPHERTEXT_BYTES] ^= 1;
        crypto_kem_dec_internal(cpu + n * SMAUGT_CRYPTO_BYTES,
                                cts + n * SMAUGT_CIPHERTEXT_BYTES,
                                sks + n * SMAUGT_KEM_SECRETKEY_BYTES);
    }
    if (rc == 0)
        rc = smaugt_gpu_kem_dec_batch(ctx, gpu, cts, sks, batch);
    size_t invalid_mismatches = 0;
    if (rc == 0)
        for (size_t i = 0; i < batch * SMAUGT_CRYPTO_BYTES; ++i)
            invalid_mismatches += cpu[i] != gpu[i];
    printf("kem_dec batch=%zu valid_mismatches=%zu invalid_mismatches=%zu\n",
           batch, valid_mismatches, invalid_mismatches);
    free(pks); free(sks); free(messages); free(cts); free(cpu); free(gpu);
    return rc || valid_mismatches || invalid_mismatches ? -1 : 0;
}

static int o5_cache_identity_test(smaugt_gpu_context *ctx, size_t batch,
                                  unsigned long long *seed) {
    size_t d_bytes = batch * SMAUGT_T_BYTES;
    size_t seed_bytes = batch * SMAUGT_CRYPTO_BYTES;
    size_t message_bytes = batch * SMAUGT_MSG_BYTES;
    size_t public_bytes = batch * SMAUGT_PUBLICKEY_BYTES;
    size_t secret_bytes = batch * SMAUGT_KEM_SECRETKEY_BYTES;
    size_t ciphertext_bytes = batch * SMAUGT_CIPHERTEXT_BYTES;
    size_t shared_bytes = batch * SMAUGT_CRYPTO_BYTES;
    uint8_t *d = (uint8_t *)malloc(d_bytes);
    uint8_t *seeds1 = (uint8_t *)malloc(seed_bytes);
    uint8_t *seeds2 = (uint8_t *)malloc(seed_bytes);
    uint8_t *messages = (uint8_t *)malloc(message_bytes);
    uint8_t *pks1 = (uint8_t *)malloc(public_bytes);
    uint8_t *sks1 = (uint8_t *)malloc(secret_bytes);
    uint8_t *pks2 = (uint8_t *)malloc(public_bytes);
    uint8_t *sks2 = (uint8_t *)malloc(secret_bytes);
    uint8_t *pks_mixed = (uint8_t *)malloc(public_bytes);
    uint8_t *sks_mixed = (uint8_t *)malloc(secret_bytes);
    uint8_t *ct_cpu = (uint8_t *)malloc(ciphertext_bytes);
    uint8_t *ct_gpu = (uint8_t *)malloc(ciphertext_bytes);
    uint8_t *ss_cpu = (uint8_t *)malloc(shared_bytes);
    uint8_t *ss_enc_gpu = (uint8_t *)malloc(shared_bytes);
    uint8_t *ss_dec_gpu = (uint8_t *)malloc(shared_bytes);
    if (!d || !seeds1 || !seeds2 || !messages || !pks1 || !sks1 ||
        !pks2 || !sks2 || !pks_mixed || !sks_mixed || !ct_cpu || !ct_gpu ||
        !ss_cpu || !ss_enc_gpu || !ss_dec_gpu) {
        free(d); free(seeds1); free(seeds2); free(messages);
        free(pks1); free(sks1); free(pks2); free(sks2);
        free(pks_mixed); free(sks_mixed); free(ct_cpu); free(ct_gpu);
        free(ss_cpu); free(ss_enc_gpu); free(ss_dec_gpu);
        return -1;
    }
    for (size_t i = 0; i < d_bytes; ++i)
        d[i] = (uint8_t)splitmix64(seed);
    for (size_t i = 0; i < seed_bytes; ++i) {
        seeds1[i] = (uint8_t)splitmix64(seed);
        seeds2[i] = (uint8_t)splitmix64(seed);
    }
    for (size_t i = 0; i < message_bytes; ++i)
        messages[i] = (uint8_t)splitmix64(seed);

    int rc = smaugt_gpu_kem_keypair_batch(ctx, pks1, sks1, d, seeds1, batch);
    for (size_t n = 0; n < batch; ++n)
        crypto_kem_keypair_internal(
            pks2 + n * SMAUGT_PUBLICKEY_BYTES,
            sks2 + n * SMAUGT_KEM_SECRETKEY_BYTES,
            d + n * SMAUGT_T_BYTES,
            seeds2 + n * SMAUGT_CRYPTO_BYTES);
    for (size_t n = 0; n < batch; ++n) {
        const uint8_t *pk = (n & 1) != 0
            ? pks2 + n * SMAUGT_PUBLICKEY_BYTES
            : pks1 + n * SMAUGT_PUBLICKEY_BYTES;
        const uint8_t *sk = (n & 1) != 0
            ? sks2 + n * SMAUGT_KEM_SECRETKEY_BYTES
            : sks1 + n * SMAUGT_KEM_SECRETKEY_BYTES;
        memcpy(pks_mixed + n * SMAUGT_PUBLICKEY_BYTES, pk,
               SMAUGT_PUBLICKEY_BYTES);
        memcpy(sks_mixed + n * SMAUGT_KEM_SECRETKEY_BYTES, sk,
               SMAUGT_KEM_SECRETKEY_BYTES);
        crypto_kem_enc_internal(
            ct_cpu + n * SMAUGT_CIPHERTEXT_BYTES,
            ss_cpu + n * SMAUGT_CRYPTO_BYTES, pk,
            messages + n * SMAUGT_MSG_BYTES);
    }
    if (rc == 0)
        rc = smaugt_gpu_kem_enc_batch(ctx, ct_gpu, ss_enc_gpu, pks_mixed,
                                      messages, batch);
    size_t enc_ct_mismatches = 0, enc_ss_mismatches = 0;
    if (rc == 0) {
        for (size_t i = 0; i < ciphertext_bytes; ++i)
            enc_ct_mismatches += ct_cpu[i] != ct_gpu[i];
        for (size_t i = 0; i < shared_bytes; ++i)
            enc_ss_mismatches += ss_cpu[i] != ss_enc_gpu[i];
    }

    /* Reset the cache to the first key batch, then decapsulate the mixed
     * batch so the Decaps re-encryption path must refresh changed entries. */
    if (rc == 0)
        rc = smaugt_gpu_kem_keypair_batch(ctx, pks1, sks1, d, seeds1, batch);
    if (rc == 0)
        rc = smaugt_gpu_kem_dec_batch(ctx, ss_dec_gpu, ct_cpu, sks_mixed,
                                      batch);
    size_t dec_ss_mismatches = 0;
    if (rc == 0)
        for (size_t i = 0; i < shared_bytes; ++i)
            dec_ss_mismatches += ss_cpu[i] != ss_dec_gpu[i];
    printf("o5_cache_identity batch=%zu changed_instances=%zu "
           "enc_ct_mismatches=%zu enc_ss_mismatches=%zu "
           "dec_ss_mismatches=%zu\n",
           batch, batch / 2, enc_ct_mismatches, enc_ss_mismatches,
           dec_ss_mismatches);

    free(d); free(seeds1); free(seeds2); free(messages);
    free(pks1); free(sks1); free(pks2); free(sks2);
    free(pks_mixed); free(sks_mixed); free(ct_cpu); free(ct_gpu);
    free(ss_cpu); free(ss_enc_gpu); free(ss_dec_gpu);
    return rc || enc_ct_mismatches || enc_ss_mismatches || dec_ss_mismatches
        ? -1 : 0;
}

static int keypair_test(smaugt_gpu_context *ctx, size_t batch,
                        unsigned long long *seed) {
    uint8_t *d = (uint8_t *)malloc(batch * SMAUGT_T_BYTES);
    uint8_t *seeds = (uint8_t *)malloc(batch * SMAUGT_CRYPTO_BYTES);
    uint8_t *pk_cpu = (uint8_t *)malloc(batch * SMAUGT_PUBLICKEY_BYTES);
    uint8_t *pk_gpu = (uint8_t *)malloc(batch * SMAUGT_PUBLICKEY_BYTES);
    uint8_t *sk_cpu = (uint8_t *)malloc(batch * SMAUGT_KEM_SECRETKEY_BYTES);
    uint8_t *sk_gpu = (uint8_t *)malloc(batch * SMAUGT_KEM_SECRETKEY_BYTES);
    if (!d || !seeds || !pk_cpu || !pk_gpu || !sk_cpu || !sk_gpu)
        return -1;
    for (size_t i = 0; i < batch * SMAUGT_T_BYTES; ++i)
        d[i] = (uint8_t)splitmix64(seed);
    for (size_t i = 0; i < batch * SMAUGT_CRYPTO_BYTES; ++i)
        seeds[i] = (uint8_t)splitmix64(seed);
    for (size_t n = 0; n < batch; ++n)
        crypto_kem_keypair_internal(pk_cpu + n * SMAUGT_PUBLICKEY_BYTES,
                                    sk_cpu + n * SMAUGT_KEM_SECRETKEY_BYTES,
                                    d + n * SMAUGT_T_BYTES,
                                    seeds + n * SMAUGT_CRYPTO_BYTES);
    int rc = smaugt_gpu_kem_keypair_batch(ctx, pk_gpu, sk_gpu, d, seeds,
                                          batch);
    size_t pk_mismatches = 0, sk_mismatches = 0;
    if (rc == 0) {
        for (size_t i = 0; i < batch * SMAUGT_PUBLICKEY_BYTES; ++i)
            pk_mismatches += pk_cpu[i] != pk_gpu[i];
        for (size_t i = 0; i < batch * SMAUGT_KEM_SECRETKEY_BYTES; ++i)
            sk_mismatches += sk_cpu[i] != sk_gpu[i];
    }
    printf("keypair batch=%zu pk_mismatches=%zu sk_mismatches=%zu\n", batch,
           pk_mismatches, sk_mismatches);
    free(d); free(seeds); free(pk_cpu); free(pk_gpu); free(sk_cpu); free(sk_gpu);
    return rc || pk_mismatches || sk_mismatches ? -1 : 0;
}

int main(int argc, char **argv) {
    size_t batch = argc > 1 ? (size_t)strtoull(argv[1], NULL, 10) : 1024;
    if (batch == 0)
        return 2;
    int full_kem_verify = getenv("SMAUGT_FULL_KEM_VERIFY") != NULL;

    size_t elements = batch * SMAUGT_N;
    size_t bytes = elements * sizeof(int16_t);
    size_t verify_batch = batch < 64 ? batch : 64;
    int16_t *a = (int16_t *)malloc(bytes);
    int16_t *b = (int16_t *)malloc(bytes);
    int16_t *gpu = (int16_t *)malloc(bytes);
    int16_t *cpu =
        (int16_t *)malloc(verify_batch * SMAUGT_N * sizeof(int16_t));
    if (!a || !b || !gpu || !cpu)
        return 2;

    unsigned long long seed = 1;
    for (size_t i = 0; i < elements; ++i) {
        a[i] = (int16_t)splitmix64(&seed);
        b[i] = (int16_t)splitmix64(&seed);
    }
    check_poly_reference(cpu, a, b, verify_batch);

    const char *option = argc > 2 ? argv[2] : "";
    if (strncmp(option, "--c", 3) == 0 || strcmp(option, "--linear") == 0 ||
        strcmp(option, "--acache") == 0) {
        fprintf(stderr,
                "retired optimization flag '%s'; use --o1/--o2/--o3/--o4/--o5 or --exact\n",
                option);
        return 2;
    }
    int serial = strcmp(option, "--serial") == 0;
    int exact = strcmp(option, "--exact") == 0;
    int optimization_option = strncmp(option, "--o", 3) == 0;
    int factor_option = strncmp(option, "--b", 3) == 0;
    int o1 = (optimization_option || factor_option) &&
             strstr(option, "o1") != NULL;
    int o2 = (optimization_option || factor_option) &&
             strstr(option, "o2") != NULL;
    int o3 = (optimization_option || factor_option) &&
             strstr(option, "o3") != NULL;
    int o5 = strcmp(option, "--o5") == 0 ||
             (optimization_option && strstr(option, "o5") != NULL);
    int o4 = (optimization_option || factor_option) &&
             strstr(option, "o4") != NULL;
    int arithmetic_ablation = 0;
    if (strncmp(option, "--b0m", 5) == 0)
        arithmetic_ablation = 1;
    else if (strncmp(option, "--b1", 4) == 0)
        arithmetic_ablation = 2;
    else if (strncmp(option, "--b2", 4) == 0)
        arithmetic_ablation = 3;
    else if (strncmp(option, "--b3", 4) == 0)
        arithmetic_ablation = 4;

    smaugt_gpu_context *ctx = NULL;
    if (smaugt_gpu_context_create(&ctx, 0)) {
        fprintf(stderr, "GPU initialization failed\n");
        free(a); free(b); free(gpu); free(cpu);
        return 1;
    }
    if (o1 && smaugt_gpu_set_o1_matrix_mode(ctx, 1)) {
        fprintf(stderr, "failed to enable O1 matrix path\n");
        smaugt_gpu_context_destroy(ctx);
        free(a); free(b); free(gpu); free(cpu);
        return 1;
    }
    if (o2 && smaugt_gpu_set_o2_stream_mode(ctx, 1)) {
        fprintf(stderr, "failed to enable O2 streaming path\n");
        smaugt_gpu_context_destroy(ctx);
        free(a); free(b); free(gpu); free(cpu);
        return 1;
    }
    if (o3 && smaugt_gpu_set_o3_hash_split_mode(ctx, 1)) {
        fprintf(stderr, "failed to enable O3 hash split path\n");
        smaugt_gpu_context_destroy(ctx);
        free(a); free(b); free(gpu); free(cpu);
        return 1;
    }
    if (o4 && smaugt_gpu_set_o4_vec_toom_mode(ctx, 1)) {
        fprintf(stderr, "failed to enable O4 vec_vec Toom path\n");
        smaugt_gpu_context_destroy(ctx);
        free(a); free(b); free(gpu); free(cpu);
        return 1;
    }
    if (o5 && smaugt_gpu_set_o5_matrix_residency_mode(ctx, 1)) {
        fprintf(stderr, "failed to enable O5 matrix residency path\n");
        smaugt_gpu_context_destroy(ctx);
        free(a); free(b); free(gpu); free(cpu);
        return 1;
    }
    if (arithmetic_ablation != 0) {
        int matrix_mode = SMAUGT_GPU_FUSED_SCHOOLBOOK;
        int vector_mode = SMAUGT_GPU_FUSED_SCHOOLBOOK;
        if (arithmetic_ablation == 1) {
            matrix_mode = SMAUGT_GPU_MATERIALIZED_SCHOOLBOOK;
            vector_mode = SMAUGT_GPU_MATERIALIZED_SCHOOLBOOK;
        } else if (arithmetic_ablation == 2) {
            matrix_mode = SMAUGT_GPU_MATERIALIZED_TOOM;
            vector_mode = SMAUGT_GPU_MATERIALIZED_TOOM;
        } else if (arithmetic_ablation == 3) {
            matrix_mode = SMAUGT_GPU_FUSED_TOOM;
            vector_mode = SMAUGT_GPU_MATERIALIZED_TOOM;
        } else {
            matrix_mode = SMAUGT_GPU_FUSED_TOOM;
            vector_mode = SMAUGT_GPU_FUSED_TOOM;
        }
        if (smaugt_gpu_set_matrix_product_mode(ctx, matrix_mode) ||
            smaugt_gpu_set_vector_product_mode(ctx, vector_mode)) {
            fprintf(stderr, "failed to set arithmetic ablation mode\n");
            smaugt_gpu_context_destroy(ctx);
            free(a); free(b); free(gpu); free(cpu);
            return 1;
        }
        printf("arithmetic_ablation=%s O2=%s O3=%s O5=%s\n",
               arithmetic_ablation_name(arithmetic_ablation),
               o2 ? "on" : "off", o3 ? "on" : "off", o5 ? "on" : "off");
    }
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    int rc = serial ? smaugt_gpu_poly_mul_batch_serial(ctx, gpu, a, b, batch)
                    : exact ? smaugt_gpu_poly_mul_batch_exact(ctx, gpu, a, b,
                                                              batch)
                            : smaugt_gpu_poly_mul_batch(ctx, gpu, a, b, batch);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    size_t mismatches = 0;
    if (rc == 0) {
        for (size_t i = 0; i < verify_batch * SMAUGT_N; ++i)
            mismatches += gpu[i] != cpu[i];
    }
    printf("mode=%s N=%d K=%d execution=%s batch=%zu time_ms=%.3f throughput=%.0f ops/s mismatches=%zu\n",
           CRYPTO_ALGNAME, SMAUGT_N, SMAUGT_K,
           serial ? "batch-thread" : exact ? "exact-warp" : "operator-block",
           batch, ms,
           ms > 0.0f ? (double)batch * 1000.0 / ms : 0.0, mismatches);
    if (rc != 0)
        fprintf(stderr, "error: %s\n", smaugt_gpu_last_error(ctx));

    if (rc == 0 && batch <= 64)
        rc = matrix_test(ctx, batch, &seed);
    if (rc == 0 && o1)
        rc = matrix_o1_benchmark(ctx, batch, &seed);
    if (rc == 0 && o4)
        rc = vec_o4_benchmark(ctx, batch, &seed);
    if (rc == 0 && batch <= 64)
        rc = expansion_test(ctx, batch, &seed);
    if (rc == 0 && batch <= 64)
        rc = shake_boundary_test(ctx, batch, &seed);
    if (rc == 0 && batch <= 64)
        rc = sampler_test(ctx, batch, &seed);
    if (rc == 0 && batch <= 64)
        rc = indcpa_test(ctx, batch, &seed);
    if (rc == 0 && batch <= 64)
        rc = kem_enc_test(ctx, batch, &seed);
    if (rc == 0 && (batch <= 64 || full_kem_verify))
        rc = kem_dec_test(ctx, batch, &seed);
    if (rc == 0 && batch <= 64)
        rc = keypair_test(ctx, batch, &seed);
    if (rc == 0 && o5)
        rc = o5_cache_identity_test(ctx, verify_batch, &seed);
    if (rc == 0 && batch <= 64)
        rc = layout_test(ctx, batch, &seed);
    if (rc == 0)
        rc = kem_throughput(ctx, batch, &seed);
    if (rc == 0)
        rc = kem_device_throughput(ctx, batch, &seed);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    smaugt_gpu_context_destroy(ctx);
    free(a); free(b); free(gpu); free(cpu);
    return rc || mismatches != 0;
}

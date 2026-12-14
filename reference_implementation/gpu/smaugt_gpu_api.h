// SPDX-License-Identifier: MIT
#ifndef SMAUGT_GPU_API_H
#define SMAUGT_GPU_API_H

#include "params.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct smaugt_gpu_context smaugt_gpu_context;

/* Product schedules for controlled end-to-end arithmetic ablations. The
 * materialized modes store each component product to a reusable device buffer
 * before a separate reduction; the fused modes accumulate inside the product
 * kernel. */
enum smaugt_gpu_product_mode {
    SMAUGT_GPU_FUSED_SCHOOLBOOK = 0,
    SMAUGT_GPU_MATERIALIZED_SCHOOLBOOK = 1,
    SMAUGT_GPU_MATERIALIZED_TOOM = 2,
    SMAUGT_GPU_FUSED_TOOM = 3
};

/* Creates a CUDA context and reusable device buffers. */
int smaugt_gpu_context_create(smaugt_gpu_context **ctx, int device);
void smaugt_gpu_context_destroy(smaugt_gpu_context *ctx);
/* Enables O1 fused matrix-vector path for internal IND-CPA/KEM
 * pipelines. Disabled by default; standalone matrix APIs are unaffected. */
int smaugt_gpu_set_o1_matrix_mode(smaugt_gpu_context *ctx, int enabled);
/* Enables O2 streaming FO verification for KEM decapsulation. Disabled by
 * default; the regular path retains the complete re-encrypted ciphertext. */
int smaugt_gpu_set_o2_stream_mode(smaugt_gpu_context *ctx, int enabled);
/* Enables O3 hash-G output splitting for KEM encapsulation. Disabled by
 * default; the regular path retains the expanded 64-byte intermediate. */
int smaugt_gpu_set_o3_hash_split_mode(smaugt_gpu_context *ctx, int enabled);
/* Enables O4 exact Toom-Cook for vector inner products used by IND-CPA
 * encryption/decryption. Disabled by default; schoolbook remains fallback. */
int smaugt_gpu_set_o4_vec_toom_mode(smaugt_gpu_context *ctx, int enabled);
int smaugt_gpu_set_matrix_product_mode(smaugt_gpu_context *ctx, int mode);
int smaugt_gpu_set_vector_product_mode(smaugt_gpu_context *ctx, int mode);
/* Reuse expanded public matrices across KEM stages. The context retains each
 * public-key matrix seed, refreshes changed instances asynchronously, and
 * re-expands the full cache when the batch shape changes. */
int smaugt_gpu_set_o5_matrix_residency_mode(smaugt_gpu_context *ctx,
                                            int enabled);

/* Batch polynomial multiplication. Inputs and output use [batch][N] layout. */
int smaugt_gpu_poly_mul_batch(smaugt_gpu_context *ctx, int16_t *out,
                              const int16_t *a, const int16_t *b,
                              size_t batch);

/* Reference batch mode: one CUDA thread executes one complete polynomial.
 * It is useful for small batches and for comparing launch/transfer overhead
 * against the operator-parallel kernel above. */
int smaugt_gpu_poly_mul_batch_serial(smaugt_gpu_context *ctx, int16_t *out,
                                     const int16_t *a, const int16_t *b,
                                     size_t batch);

/* Batch matrix-vector multiplication. A is [batch][K][K][N], b is
 * [batch][K][N], and out is [batch][K][N]. The operation computes
 * out = out +/- A*b after shifting A by `shift` bits and restoring the
 * reference scaling. Set transpose=1 for matrix_vec_mult_add semantics. */
int smaugt_gpu_matrix_vec_batch(smaugt_gpu_context *ctx, int16_t *out,
                                const int16_t *a, const int16_t *b,
                                size_t batch, uint8_t shift, int subtract,
                                int transpose);

/* Batch vector dot product with reference scaling. Vectors are [batch][K][N]
 * and output is [batch][N]. */
int smaugt_gpu_vec_vec_batch(smaugt_gpu_context *ctx, int16_t *out,
                             const int16_t *a, const int16_t *b,
                             size_t batch, uint8_t shift);
int smaugt_gpu_vec_vec_toom_exact_batch(smaugt_gpu_context *ctx,
                                        int16_t *out, const int16_t *a,
                                        const int16_t *b, size_t batch,
                                        uint8_t shift);

/* A device-resident batch operation for callers that already own device
 * pointers. It is intentionally separate from the byte-oriented KEM API so
 * ML-KEM/AIGIS backends can reuse the same arithmetic layer. */
int smaugt_gpu_poly_mul_batch_device(smaugt_gpu_context *ctx, int16_t *d_out,
                                     const int16_t *d_a,
                                     const int16_t *d_b, size_t batch);
int smaugt_gpu_poly_mul_batch_exact_device(smaugt_gpu_context *ctx,
                                           int16_t *d_out,
                                           const int16_t *d_a,
                                           const int16_t *d_b, size_t batch);
int smaugt_gpu_poly_mul_batch_exact(smaugt_gpu_context *ctx, int16_t *out,
                                    const int16_t *a, const int16_t *b,
                                    size_t batch);
int smaugt_gpu_matrix_vec_batch_device(smaugt_gpu_context *ctx,
                                       int16_t *d_out, const int16_t *d_a,
                                       const int16_t *d_b, size_t batch,
                                       uint8_t shift, int subtract,
                                       int transpose);
int smaugt_gpu_matrix_vec_toom_fused_batch_device(
    smaugt_gpu_context *ctx, int16_t *d_out, const int16_t *d_a,
    const int16_t *d_b, size_t batch, uint8_t shift, int subtract,
    int transpose);
int smaugt_gpu_matrix_vec_toom_fused_batch(
    smaugt_gpu_context *ctx, int16_t *out, const int16_t *a,
    const int16_t *b, size_t batch, uint8_t shift, int subtract,
    int transpose);
int smaugt_gpu_vec_vec_batch_device(smaugt_gpu_context *ctx, int16_t *d_out,
                                    const int16_t *d_a, const int16_t *d_b,
                                    size_t batch, uint8_t shift);
int smaugt_gpu_vec_vec_toom_exact_batch_device(
    smaugt_gpu_context *ctx, int16_t *d_out, const int16_t *d_a,
    const int16_t *d_b, size_t batch, uint8_t shift);

/* Device-resident serialization primitives. Coefficient arrays use
 * [batch][K][N] for keys/c1 and [batch][N] for c2. Byte arrays use the
 * standard SMAUG-T AoS wire format. Calls enqueue work on the context stream. */
int smaugt_gpu_pack_public_key_batch_device(smaugt_gpu_context *ctx,
                                            uint8_t *d_public_keys,
                                            const uint8_t *d_a_seeds,
                                            const int16_t *d_b, size_t batch);
int smaugt_gpu_unpack_public_key_batch_device(smaugt_gpu_context *ctx,
                                              uint8_t *d_a_seeds,
                                              int16_t *d_b,
                                              const uint8_t *d_public_keys,
                                              size_t batch);
int smaugt_gpu_pack_secret_key_batch_device(smaugt_gpu_context *ctx,
                                            uint8_t *d_secret_keys,
                                            const int16_t *d_s, size_t batch);
int smaugt_gpu_unpack_secret_key_batch_device(smaugt_gpu_context *ctx,
                                              int16_t *d_s,
                                              const uint8_t *d_secret_keys,
                                              size_t batch);
int smaugt_gpu_pack_ciphertext_batch_device(smaugt_gpu_context *ctx,
                                            uint8_t *d_ciphertexts,
                                            const int16_t *d_c1,
                                            const int16_t *d_c2, size_t batch);
int smaugt_gpu_unpack_ciphertext_batch_device(smaugt_gpu_context *ctx,
                                              int16_t *d_c1, int16_t *d_c2,
                                              const uint8_t *d_ciphertexts,
                                              size_t batch);
int smaugt_gpu_round_ciphertext_batch_device(smaugt_gpu_context *ctx,
                                             int16_t *d_c1, int16_t *d_c2,
                                             size_t batch);
int smaugt_gpu_encode_message_batch_device(smaugt_gpu_context *ctx,
                                           int16_t *d_polys,
                                           const uint8_t *d_messages,
                                           size_t batch);
int smaugt_gpu_decode_message_batch_device(smaugt_gpu_context *ctx,
                                           uint8_t *d_messages,
                                           const int16_t *d_polys,
                                           size_t batch);

/* Batch SHAKE256 with AoS byte layout: instance i starts at i*in_stride and
 * output i starts at i*out_stride. Inputs and outputs are copied once through
 * the reusable context buffers. */
int smaugt_gpu_shake256_batch(smaugt_gpu_context *ctx, uint8_t *out,
                              size_t out_stride, const uint8_t *in,
                              size_t in_stride, size_t inlen, size_t outlen,
                              size_t batch);

/* Batch centered-binomial samplers for eta=1/2/3. The input contains the
 * exact per-instance random byte buffer expected by the CPU sampler. */
int smaugt_gpu_cbd_batch(smaugt_gpu_context *ctx, int16_t *out,
                         const uint8_t *random_bytes, size_t random_stride,
                         size_t batch, int eta);

/* Device expansion helpers. A is [batch][K][K][N], r is [batch][K][N]. */
int smaugt_gpu_expand_a_batch(smaugt_gpu_context *ctx, int16_t *out,
                              const uint8_t *seeds, size_t seed_stride,
                              size_t batch);
int smaugt_gpu_expand_r_batch(smaugt_gpu_context *ctx, int16_t *out,
                              const uint8_t *seeds, size_t seed_stride,
                              size_t batch);
int smaugt_gpu_expand_a_batch_device(smaugt_gpu_context *ctx, int16_t *d_out,
                                     const uint8_t *d_seeds,
                                     size_t seed_stride, size_t batch);
int smaugt_gpu_expand_r_batch_device(smaugt_gpu_context *ctx, int16_t *d_out,
                                     const uint8_t *d_seeds,
                                     size_t seed_stride, size_t batch);
int smaugt_gpu_expand_s_batch_device(smaugt_gpu_context *ctx, int16_t *d_out,
                                     const uint8_t *d_seeds,
                                     size_t seed_stride, size_t batch);
int smaugt_gpu_d_gaussian_batch_device(smaugt_gpu_context *ctx,
                                       int16_t *d_out,
                                       const uint8_t *d_seeds,
                                       size_t seed_stride, size_t batch);

/* Synchronizes the context stream after a sequence of device-resident calls. */
int smaugt_gpu_synchronize(smaugt_gpu_context *ctx);

/* Generic device-side byte layout conversion. AoS uses [batch][item_bytes],
 * SoA uses [item_bytes][batch]. */
int smaugt_gpu_aos_to_soa_device(smaugt_gpu_context *ctx, uint8_t *d_soa,
                                 const uint8_t *d_aos, size_t item_bytes,
                                 size_t batch);
int smaugt_gpu_soa_to_aos_device(smaugt_gpu_context *ctx, uint8_t *d_aos,
                                 const uint8_t *d_soa, size_t item_bytes,
                                 size_t batch);
int smaugt_gpu_expand_s_batch(smaugt_gpu_context *ctx, int16_t *out,
                              const uint8_t *seeds, size_t seed_stride,
                              size_t batch);
int smaugt_gpu_d_gaussian_batch(smaugt_gpu_context *ctx, int16_t *out,
                                const uint8_t *seeds, size_t seed_stride,
                                size_t batch);

/* Complete device-resident deterministic IND-CPA pipelines. The context owns
 * reusable coefficient workspace, so one context may execute one such
 * pipeline at a time. Independent contexts can run on independent streams. */
int smaugt_gpu_indcpa_enc_batch_device(smaugt_gpu_context *ctx,
                                       uint8_t *d_ciphertexts,
                                       const uint8_t *d_public_keys,
                                       const uint8_t *d_messages,
                                       const uint8_t *d_seeds, size_t batch);
int smaugt_gpu_indcpa_enc_batch_device_stream_verify(
    smaugt_gpu_context *ctx, uint32_t *verify_diff,
    const uint8_t *verify_target, const uint8_t *d_public_keys,
    const uint8_t *d_messages, const uint8_t *d_seeds, size_t batch);
int smaugt_gpu_indcpa_keypair_batch_device(smaugt_gpu_context *ctx,
                                           uint8_t *d_public_keys,
                                           uint8_t *d_secret_keys,
                                           const uint8_t *d_seeds,
                                           size_t batch);
int smaugt_gpu_indcpa_dec_batch_device(smaugt_gpu_context *ctx,
                                       uint8_t *d_messages,
                                       const uint8_t *d_secret_keys,
                                       const uint8_t *d_ciphertexts,
                                       size_t batch);

/* Complete device-resident deterministic KEM pipelines, including FO hashes,
 * re-encryption verification, and constant-time shared-secret selection. */
int smaugt_gpu_kem_keypair_batch_device(smaugt_gpu_context *ctx,
                                        uint8_t *d_public_keys,
                                        uint8_t *d_secret_keys,
                                        const uint8_t *d_d,
                                        const uint8_t *d_seeds,
                                        size_t batch);
int smaugt_gpu_kem_enc_batch_device(smaugt_gpu_context *ctx,
                                    uint8_t *d_ciphertexts,
                                    uint8_t *d_shared_secrets,
                                    const uint8_t *d_public_keys,
                                    const uint8_t *d_messages,
                                    size_t batch);
int smaugt_gpu_kem_dec_batch_device(smaugt_gpu_context *ctx,
                                    uint8_t *d_shared_secrets,
                                    const uint8_t *d_ciphertexts,
                                    const uint8_t *d_secret_keys,
                                    size_t batch);

/* Host-facing wrappers stage each input array once, execute the same
 * device-resident pipeline, and copy each output array once. */
int smaugt_gpu_indcpa_enc_batch(smaugt_gpu_context *ctx, uint8_t *ciphertexts,
                                const uint8_t *public_keys,
                                const uint8_t *messages,
                                const uint8_t *seeds, size_t batch);

int smaugt_gpu_indcpa_keypair_batch(smaugt_gpu_context *ctx,
                                    uint8_t *public_keys,
                                    uint8_t *secret_keys,
                                    const uint8_t *seeds, size_t batch);

int smaugt_gpu_kem_keypair_batch(smaugt_gpu_context *ctx,
                                 uint8_t *public_keys, uint8_t *secret_keys,
                                 const uint8_t *d, const uint8_t *seeds,
                                 size_t batch);

/* Deterministic batch KEM encapsulation. `messages` supplies the per-instance
 * mu input used by crypto_kem_enc_internal. */
int smaugt_gpu_kem_enc_batch(smaugt_gpu_context *ctx, uint8_t *ciphertexts,
                             uint8_t *shared_secrets,
                             const uint8_t *public_keys,
                             const uint8_t *messages, size_t batch);

int smaugt_gpu_indcpa_dec_batch(smaugt_gpu_context *ctx, uint8_t *messages,
                                const uint8_t *secret_keys,
                                const uint8_t *ciphertexts, size_t batch);

int smaugt_gpu_kem_dec_batch(smaugt_gpu_context *ctx, uint8_t *shared_secrets,
                             const uint8_t *ciphertexts,
                             const uint8_t *secret_keys, size_t batch);

/* Returns the last CUDA error observed by the context, or NULL. */
const char *smaugt_gpu_last_error(const smaugt_gpu_context *ctx);

#ifdef __cplusplus
}
#endif

#endif

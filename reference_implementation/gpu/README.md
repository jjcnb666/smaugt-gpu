# SMAUG-T CUDA backend

This directory contains the CUDA migration layer for SMAUG-T. The CPU
implementation remains the normative implementation and is built unchanged.

Two execution granularities are provided:

* `smaugt_gpu_poly_mul_batch_serial`: one CUDA thread executes one complete
  polynomial. This is useful for small batches and for measuring launch and
  transfer overhead.
* `smaugt_gpu_poly_mul_batch`: one CUDA block executes one polynomial and 256
  threads compute its coefficients in parallel. Blocks process independent
  batch instances concurrently.

`smaugt_gpu_matrix_vec_batch` uses the same two-dimensional organization at the
matrix level: one block per output polynomial and one thread per coefficient.
The layout is `[batch][K][K][N]` for matrices and `[batch][K][N]` for vectors.
Its `transpose` flag reproduces the two reference paths: `transpose=1` for
`matrix_vec_mult_add`, and `transpose=0` for `matrix_vec_mult_sub`.

Build on a Linux machine with CUDA using the repository Makefile:

```text
make all
build-make-cuda/bin/smaugt-gpu-mode1-bench 1024
build-make-cuda/bin/smaugt-gpu-mode1-bench 1024 --serial
build-make-cuda/bin/smaugt-gpu-mode1-bench 64 --o1o2o3o4o5
build-make-cuda/bin/smaugt-gpu-mode1-bench 4096 --b1
build-make-cuda/bin/smaugt-gpu-mode1-bench 4096 --b2
make bench-arithmetic-ablation BATCH=4096 RUNS=30
make bench-main-followup BATCHES="256 1024 4096 16384" RUNS=30
make test-o5-identity
make bench-o5-repeat BATCH=4096 RUNS=30
```

The current kernels preserve the reference ring operation explicitly in
`Z_2^16[x]/(x^N + 1)`. The complete KEM pipeline is device-resident; the
operator-block schoolbook ring kernel is the matched B0 baseline.

The factorized arithmetic ablation adds four explicit schedules: `--b0m`
materializes schoolbook component products before reduction; `--b1`
materializes exact Toom--Cook component products before reduction; `--b2`
uses fused O1 matrix--vector arithmetic but keeps vector Toom products
materialized; and `--b3` enables both fused O1 and O4. These controls preserve
the same ring semantics and device-resident timing boundary. The
`bench-arithmetic-ablation` target writes one raw log per run under
`gpu-results/arithmetic-ablation-<RUNS>/` and runs an untimed warm-up for each
mode/configuration pair.
`bench-main-followup` repeats the default main configuration across all
configured batch sizes and writes a machine-readable summary beside its raw
per-process logs.

## Migration coverage

The following operations have CUDA implementations:

* SHAKE128/SHAKE256, SHA3-256/SHA3-512, and Keccak-f1600;
* `expand_A`, `expand_r`, sparse HWT secret sampling, and discrete Gaussian
  error sampling;
* negacyclic polynomial multiplication, matrix-vector multiplication, and
  vector dot products;
* public/secret-key and ciphertext packing/unpacking, ciphertext rounding,
  and message encoding/decoding;
* deterministic batch IND-CPA KeyGen/Enc/Dec;
* deterministic batch KEM KeyGen/Encaps/Decaps, including FO hashing,
  re-encryption verification, and constant-time secret selection;
* valid and modified-ciphertext differential tests against the CPU reference.

The byte-oriented host APIs stage each complete input batch once, execute all
cryptographic operations on the context stream, and copy each complete output
batch back once. They do not allocate per-call host workspaces. The `*_device`
KEM APIs keep public keys, secret keys, ciphertexts, and shared secrets on the
GPU across KeyGen, Encaps, and Decaps. The benchmark reports this path as
`kem_device_pipeline`.

Reusable coefficient, byte, and pipeline scratch workspaces are owned by the
context. Generic device-side AoS/SoA conversion is included, and independent
contexts can be used as independent CUDA streams. Potential future work
includes CUDA Graph capture, SoA-native arithmetic, pinned host memory, and
profile-guided kernel tuning.

O5 retains the expanded public matrix together with its 32-byte seed for every
instance. Encaps and Decaps compare current seeds on the context stream and
regenerate only changed entries, so a same-sized batch containing different
public keys cannot silently consume stale matrices. The O5 benchmark also runs
a mixed-key cache-identity regression before reporting throughput.

For batches up to 64, the benchmark runs CPU/GPU differential checks for every
migrated layer. For all batch sizes it reports end-to-end KeyGen, Encaps, and
Decaps throughput and verifies every shared secret.

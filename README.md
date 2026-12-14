# SMAUG-T-GPU

SMAUG-T-GPU is a CUDA implementation of the complete SMAUG-T KEM workflow:
KeyGen, Encaps, and Decaps. The implementation supports SMAUG-T128, SMAUG-T192,
SMAUG-T256, and TiMER parameter modes and includes device-resident APIs,
reference-compatible arithmetic, FO verification, and optional validated public
matrix reuse.

## Requirements

- Linux x86-64
- NVIDIA GPU with CUDA support
- CUDA Toolkit with `nvcc`
- GNU Make and a C compiler
- Python 3 for summarizing repeated experiment runs
- Compute Sanitizer for the sanitizer targets

The supplied benchmark results were recorded on an RTX 4090 with CUDA 11.8.
The exact run environment is recorded alongside the raw logs under
[`gpu-results`](gpu-results/).

## Build

From the repository root, build all four parameter modes:

```sh
make all
```

Run the correctness checks at batch size 4:

```sh
make test
```

Run one benchmark, for example SMAUG-T128 with batch size 4096:

```sh
build-make-cuda/bin/smaugt-gpu-mode1-bench 4096 --o1o2o3o4
```

The GPU API and CUDA implementation are in
[`reference_implementation/gpu`](reference_implementation/gpu/). The CPU
reference implementation and headers are in `reference_implementation/src/` and
`reference_implementation/include/`. The source checksum manifest is
[`reference_implementation/SHA256SUMS.source.txt`](reference_implementation/SHA256SUMS.source.txt).

## Reproducing the reported measurements

The repository includes raw benchmark logs and environment records under
[`gpu-results`](gpu-results/), plus the summary scripts used by the Makefile.
The main repeated measurements can be rerun with:

```sh
make bench-main-followup BATCHES="256 1024 4096 16384" RUNS=30
make bench-arithmetic-ablation BATCH=4096 RUNS=30
make bench-o1o4-switch BATCH=4096 RUNS=10
make bench-o5-repeat BATCH=4096 RUNS=30
```

Each benchmark writes per-run logs and a summary under `gpu-results/`. Results
depend on GPU model, CUDA driver, compiler, and clock state. The timing boundary
and interpretation for each experiment are described in the accompanying
manuscript.

## License

The source files identify the MIT License with SPDX headers. See [LICENSE](LICENSE).

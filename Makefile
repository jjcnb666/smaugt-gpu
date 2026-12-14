# SPDX-License-Identifier: MIT

.DEFAULT_GOAL := all

SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c

NVCC ?= nvcc
ifeq ($(origin CC),default)
CC := gcc
endif

# Recompile objects when build rules or flags in this file change.  Use the
# loaded filename so this also works when the file is named "makefile".
BUILD_MAKEFILE := $(firstword $(MAKEFILE_LIST))

CUDA_ARCH ?= 89
BUILD_DIR ?= build-make-cuda
BATCH ?= 4096
BATCHES ?= 256 1024 4096 16384
RUNS ?= 30

SRC_ROOT := reference_implementation
INCLUDES := -I$(SRC_ROOT)/include -I$(SRC_ROOT)/gpu
CPU_SRCS := $(wildcard $(SRC_ROOT)/src/*.c)
MODES := mode1 mode3 mode5 modeT

MODE_DEFINE_mode1 := SMAUGT_MODE1
MODE_DEFINE_mode3 := SMAUGT_MODE3
MODE_DEFINE_mode5 := SMAUGT_MODE5
MODE_DEFINE_modeT := SMAUGT_MODET
MODE_DEFINE := $(MODE_DEFINE_$(MODE))

COMMON_DEFS := -DSMAUGT_CONFIG_MODE=$(MODE_DEFINE)
CFLAGS ?= -O3 -DNDEBUG -std=c11 -Wall -Wextra -fPIC
NVCCFLAGS ?= -O3 -DNDEBUG -std=c++14 -lineinfo
NVCC_ARCH := -gencode arch=compute_$(CUDA_ARCH),code=sm_$(CUDA_ARCH)

MODE_BUILD_DIR := $(BUILD_DIR)/$(MODE)
OBJ_DIR := $(MODE_BUILD_DIR)/obj
BIN_DIR := $(BUILD_DIR)/bin
TARGET := $(BIN_DIR)/smaugt-gpu-$(MODE)-bench
CPU_OBJS := $(patsubst $(SRC_ROOT)/src/%.c,$(OBJ_DIR)/cpu/%.o,$(CPU_SRCS))
GPU_OBJ := $(OBJ_DIR)/gpu/smaugt_gpu.o
BENCH_OBJ := $(OBJ_DIR)/gpu/smaugt_gpu_bench.o
DEPS := $(CPU_OBJS:.o=.d) $(GPU_OBJ:.o=.d) $(BENCH_OBJ:.o=.d)

.PHONY: all build-mode mode1 mode3 mode5 modeT test test-main test-o5-identity bench bench-a2 bench-o1 bench-o2 bench-o1o2 bench-o3 bench-o1o2o3 bench-o4 bench-o5 bench-o5-repeat bench-main bench-arithmetic-ablation bench-o1o4-switch bench-main-followup \
        bench-all sanitizer sanitizer-main reproduce-main reproduce-ablation reproduce-o5 reproduce-sanitizer-main info rebuild rebuild-test clean help

all:
	@set -e; \
	for mode in $(MODES); do \
	  $(MAKE) -f "$(BUILD_MAKEFILE)" --no-print-directory \
	    MODE=$$mode build-mode; \
	done

build-mode: $(TARGET)
	@echo "built $(TARGET) (sm_$(CUDA_ARCH))"

mode1:
	@$(MAKE) -f "$(BUILD_MAKEFILE)" --no-print-directory MODE=mode1 build-mode

mode3:
	@$(MAKE) -f "$(BUILD_MAKEFILE)" --no-print-directory MODE=mode3 build-mode

mode5:
	@$(MAKE) -f "$(BUILD_MAKEFILE)" --no-print-directory MODE=mode5 build-mode

modeT:
	@$(MAKE) -f "$(BUILD_MAKEFILE)" --no-print-directory MODE=modeT build-mode

$(TARGET): $(CPU_OBJS) $(GPU_OBJ) $(BENCH_OBJ)
	@mkdir -p $(@D)
	$(NVCC) $(NVCC_ARCH) -o $@ $^ -Xcompiler -pthread

$(OBJ_DIR)/cpu/%.o: $(SRC_ROOT)/src/%.c $(BUILD_MAKEFILE)
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $(COMMON_DEFS) $(INCLUDES) -MMD -MP -c $< -o $@

$(GPU_OBJ): $(SRC_ROOT)/gpu/smaugt_gpu.cu $(BUILD_MAKEFILE)
	@mkdir -p $(@D)
	$(NVCC) $(NVCCFLAGS) $(NVCC_ARCH) $(COMMON_DEFS) $(INCLUDES) \
	  -Xcompiler -fPIC -MMD -MP -c $< -o $@

$(BENCH_OBJ): $(SRC_ROOT)/gpu/smaugt_gpu_bench.cu $(BUILD_MAKEFILE)
	@mkdir -p $(@D)
	$(NVCC) $(NVCCFLAGS) $(NVCC_ARCH) $(COMMON_DEFS) $(INCLUDES) \
	  -Xcompiler -fPIC -MMD -MP -c $< -o $@

test: all
	@set -e; \
	for mode in $(MODES); do \
	  echo "===== correctness $$mode batch=4 ====="; \
	  $(BIN_DIR)/smaugt-gpu-$$mode-bench 4; \
	done

test-main: all
	@mkdir -p gpu-results/main-o1-o2-o3-o4-validation
	@set -e; \
	for mode in $(MODES); do \
	  for batch in $(BATCHES); do \
	    echo "===== B0+O1+O2+O3+O4 valid/invalid $$mode batch=$$batch ====="; \
	    SMAUGT_FULL_KEM_VERIFY=1 \
	      $(BIN_DIR)/smaugt-gpu-$$mode-bench $$batch --o1o2o3o4 2>&1 \
	      | tee gpu-results/main-o1-o2-o3-o4-validation/$$mode-batch$$batch.log; \
	  done; \
	done

test-o5-identity: all
	@mkdir -p gpu-results/o5-identity-validation
	@set -e; \
	for mode in $(MODES); do \
	  echo "===== O5 mixed-key cache identity $$mode batch=64 ====="; \
	  $(BIN_DIR)/smaugt-gpu-$$mode-bench 64 --o1o2o3o4o5 2>&1 \
	    | tee gpu-results/o5-identity-validation/$$mode.log; \
	done

bench: test
	@mkdir -p gpu-results
	@set -e; \
	for mode in $(MODES); do \
	  echo "===== performance $$mode batch=$(BATCH) ====="; \
	  $(BIN_DIR)/smaugt-gpu-$$mode-bench $(BATCH) 2>&1 \
      | tee gpu-results/$$mode-performance-batch$(BATCH).log; \
	done; \
	grep 'kem_device_pipeline' \
	  gpu-results/*-performance-batch$(BATCH).log \
	  | tee gpu-results/kem-device-summary.txt

bench-a2: all
	@mkdir -p gpu-results
	@set -e; \
	for mode in $(MODES); do \
		  echo "===== A2 exact-warp performance $$mode batch=$(BATCH) ====="; \
	  $(BIN_DIR)/smaugt-gpu-$$mode-bench $(BATCH) --exact 2>&1 \
	    | tee gpu-results/$$mode-exact-warp-performance-batch$(BATCH).log; \
	done

bench-o1: all
	@mkdir -p gpu-results
	@set -e; \
	for mode in $(MODES); do \
	  echo "===== O1 fused matrix performance $$mode batch=$(BATCH) ====="; \
	  $(BIN_DIR)/smaugt-gpu-$$mode-bench $(BATCH) --o1 2>&1 \
	    | tee gpu-results/$$mode-o1-fused-performance-batch$(BATCH).log; \
	done

bench-o2: all
	@mkdir -p gpu-results
	@set -e; \
	for mode in $(MODES); do \
	  echo "===== O2 streaming FO verify $$mode batch=$(BATCH) ====="; \
	  $(BIN_DIR)/smaugt-gpu-$$mode-bench $(BATCH) --o2 2>&1 \
	    | tee gpu-results/$$mode-o2-stream-performance-batch$(BATCH).log; \
	done

bench-o1o2: all
	@mkdir -p gpu-results
	@set -e; \
	for mode in $(MODES); do \
	  echo "===== O1+O2 combined $$mode batch=$(BATCH) ====="; \
	  $(BIN_DIR)/smaugt-gpu-$$mode-bench $(BATCH) --o1o2 2>&1 \
	    | tee gpu-results/$$mode-o1o2-performance-batch$(BATCH).log; \
	done

bench-o3: all
	@mkdir -p gpu-results
	@set -e; \
	for mode in $(MODES); do \
	  echo "===== O3 fused hash split $$mode batch=$(BATCH) ====="; \
	  $(BIN_DIR)/smaugt-gpu-$$mode-bench $(BATCH) --o3 2>&1 \
	    | tee gpu-results/$$mode-o3-fused-hash-performance-batch$(BATCH).log; \
	done

bench-o1o2o3: all
	@mkdir -p gpu-results
	@set -e; \
	for mode in $(MODES); do \
	  echo "===== O1+O2+O3 combined $$mode batch=$(BATCH) ====="; \
	  $(BIN_DIR)/smaugt-gpu-$$mode-bench $(BATCH) --o1o2o3 2>&1 \
	    | tee gpu-results/$$mode-o1o2o3-performance-batch$(BATCH).log; \
	done

bench-o4: all
	@mkdir -p gpu-results
	@set -e; \
	for mode in $(MODES); do \
	  echo "===== O4 exact Toom vector inner product $$mode batch=$(BATCH) ====="; \
	  $(BIN_DIR)/smaugt-gpu-$$mode-bench $(BATCH) --o4 2>&1 \
	    | tee gpu-results/$$mode-o4-vec-toom-batch$(BATCH).log; \
	done

bench-o5: all
	@mkdir -p gpu-results
	@set -e; \
	for mode in $(MODES); do \
	  echo "===== O5 matrix residency $$mode batch=$(BATCH) ====="; \
	  $(BIN_DIR)/smaugt-gpu-$$mode-bench $(BATCH) --o1o2o3o4o5 2>&1 \
	    | tee gpu-results/$$mode-o1o2o3o4o5-batch$(BATCH).log; \
	done

bench-o5-repeat: all
	@mkdir -p gpu-results/o5-seed-validated-repeat-$(RUNS)
	@set -e; \
	for mode in $(MODES); do \
	  mkdir -p gpu-results/o5-seed-validated-repeat-$(RUNS)/$$mode; \
	  for run in $$(seq 1 $(RUNS)); do \
	    echo "===== seed-validated O5 $$mode batch=$(BATCH) run=$$run/$(RUNS) ====="; \
	    $(BIN_DIR)/smaugt-gpu-$$mode-bench $(BATCH) --o1o2o3o4o5 2>&1 \
	      | tee gpu-results/o5-seed-validated-repeat-$(RUNS)/$$mode/run-$$run.log; \
	  done; \
	done

bench-main: all
	@mkdir -p gpu-results
	@set -e; \
	for mode in $(MODES); do \
	  echo "===== B0+O1+O2+O3+O4 combined $$mode batch=$(BATCH) ====="; \
	  $(BIN_DIR)/smaugt-gpu-$$mode-bench $(BATCH) --o1o2o3o4 2>&1 \
	    | tee gpu-results/$$mode-o1o2o3o4-batch$(BATCH).log; \
	done

# Factorized arithmetic experiment: B0 baseline, B0-M materialized
# schoolbook, B1 materialized Toom, B2 O1 matrix fusion only, and B3 O1+O4
# fusion. Each configuration is repeated in a dedicated raw log.
bench-arithmetic-ablation: all
	@set -e; \
	for mode in $(MODES); do \
	  mkdir -p gpu-results/arithmetic-ablation-$(RUNS)/$$mode; \
	  for cfg in b0 b0m b1 b2 b3 main; do \
	    option=; \
	    case $$cfg in \
	      b0) option=;; \
	      b0m) option=--b0m;; \
	      b1) option=--b1;; \
	      b2) option=--b2;; \
	      b3) option=--b3;; \
	      main) option=--o1o2o3o4;; \
	    esac; \
	    echo "===== arithmetic ablation warm-up mode=$$mode config=$$cfg batch=$(BATCH) ====="; \
	    $(BIN_DIR)/smaugt-gpu-$$mode-bench $(BATCH) $$option >/dev/null 2>&1; \
	    for run in $$(seq 1 $(RUNS)); do \
	      out=gpu-results/arithmetic-ablation-$(RUNS)/$$mode/$$cfg-run-$$run.log; \
	      echo "===== arithmetic ablation mode=$$mode config=$$cfg batch=$(BATCH) run=$$run/$(RUNS) ====="; \
	      $(BIN_DIR)/smaugt-gpu-$$mode-bench $(BATCH) $$option 2>&1 | tee $$out; \
	    done; \
	  done; \
	done
	@python3 summarize_arithmetic_ablation.py \
	  --input-dir gpu-results/arithmetic-ablation-$(RUNS) \
	  --batch $(BATCH) --expected-runs $(RUNS)
	@{ \
	  nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,power.limit --format=csv; \
	  nvcc --version | tail -n 1; \
	  gcc --version | head -n 1; \
	  uname -a; \
	  lscpu | grep -E '^Model name|^CPU\\(s\\):' | head -n 2; \
	} > gpu-results/arithmetic-ablation-$(RUNS)/environment.txt

# Full-pipeline O1/O4 switch experiment. O2/O3 remain enabled in every cell;
# disabling O1/O4 selects the corresponding fused-schoolbook fallback.
bench-o1o4-switch: all
	@set -e; \
	outdir=gpu-results/combined-o1o4-ablation-$(RUNS); \
	mkdir -p "$$outdir"; \
	{ \
	  date -Is; \
	  nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,power.limit --format=csv; \
	  $(NVCC) --version | tail -n 1; \
	  uname -a; \
	  printf 'batch=$(BATCH) runs=$(RUNS) modes=mode1,mode3,mode5,modeT configs=full,no_o1,no_o4,no_o1_o4\\n'; \
	} > "$$outdir/environment.txt"; \
	configs=(full no_o1 no_o4 no_o1_o4); \
	flags=(--o1o2o3o4 --o2o3o4 --o1o2o3 --o2o3); \
	for mode in $(MODES); do \
	  mkdir -p "$$outdir/$$mode"; \
	  for i in 0 1 2 3; do \
	    $(BIN_DIR)/smaugt-gpu-$$mode-bench $(BATCH) "$${flags[$$i]}" >/dev/null 2>&1; \
	  done; \
	  for run in $$(seq 1 $(RUNS)); do \
	    shift=$$(( (run - 1) % 4 )); \
	    for step in 0 1 2 3; do \
	      idx=$$(( (step + shift) % 4 )); \
	      cfg=$${configs[$$idx]}; \
	      $(BIN_DIR)/smaugt-gpu-$$mode-bench $(BATCH) "$${flags[$$idx]}" > "$$outdir/$$mode/$$cfg-run-$$run.log" 2>&1; \
	    done; \
	  done; \
	done
	@python3 summarize_o1o4_combination.py \
	  --input-dir gpu-results/combined-o1o4-ablation-$(RUNS) \
	  --batch $(BATCH) --expected-runs $(RUNS)

# Refreshed main-configuration batch curve on the active measurement host.
bench-main-followup: all
	@set -e; \
	for mode in $(MODES); do \
	  mkdir -p gpu-results/main-followup-$(RUNS)/$$mode; \
	  for batch in $(BATCHES); do \
	    echo "===== main follow-up warm-up mode=$$mode batch=$$batch ====="; \
	    $(BIN_DIR)/smaugt-gpu-$$mode-bench $$batch --o1o2o3o4 >/dev/null 2>&1; \
	    for run in $$(seq 1 $(RUNS)); do \
	      out=gpu-results/main-followup-$(RUNS)/$$mode/batch$$batch-run$$run.log; \
	      $(BIN_DIR)/smaugt-gpu-$$mode-bench $$batch --o1o2o3o4 > $$out 2>&1; \
	    done; \
	  done; \
	done
	@python3 summarize_main_followup.py \
	  --input-dir gpu-results/main-followup-$(RUNS) \
	  --expected-runs $(RUNS)
	@{ \
	  nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,power.limit --format=csv; \
	  nvcc --version | tail -n 1; \
	  gcc --version | head -n 1; \
	  uname -a; \
	} > gpu-results/main-followup-$(RUNS)/environment.txt

bench-all: test
	@mkdir -p gpu-results
	@set -e; \
	$(BIN_DIR)/smaugt-gpu-mode1-bench 256 >/dev/null; \
	for mode in $(MODES); do \
	  for batch in $(BATCHES); do \
	    echo "===== performance $$mode batch=$$batch ====="; \
	    $(BIN_DIR)/smaugt-gpu-$$mode-bench $$batch --o1o2o3o4 2>&1 \
	      | tee gpu-results/$$mode-performance-batch$$batch.log; \
	  done; \
	done; \
	grep 'kem_device_pipeline' gpu-results/*-performance-batch*.log \
	  | tee gpu-results/kem-device-summary.txt

sanitizer: all
	@mkdir -p gpu-results
	@set -e; \
	for mode in $(MODES); do \
	  echo "===== memcheck $$mode batch=4 ====="; \
	  compute-sanitizer --tool memcheck \
	    $(BIN_DIR)/smaugt-gpu-$$mode-bench 4 2>&1 \
	    | tee gpu-results/$$mode-memcheck.log; \
	done

sanitizer-main: all
	@mkdir -p gpu-results/sanitizer-b64-o1o2o3o4
	@set -e; \
	for mode in $(MODES); do \
	  echo "===== main-path memcheck $$mode batch=64 ====="; \
	  compute-sanitizer --tool memcheck \
	    $(BIN_DIR)/smaugt-gpu-$$mode-bench 64 --o1o2o3o4 2>&1 \
	    | tee gpu-results/sanitizer-b64-o1o2o3o4/$$mode.log; \
	done

reproduce-main: bench-main-followup

reproduce-ablation: bench-arithmetic-ablation

reproduce-o5: bench-o5-repeat

reproduce-sanitizer-main: sanitizer-main

info:
	@nvidia-smi
	@$(NVCC) --version
	@$(CC) --version | head -n 1
	@echo "CUDA_ARCH=$(CUDA_ARCH)"

rebuild:
	@$(MAKE) -f "$(BUILD_MAKEFILE)" --no-print-directory clean
	@$(MAKE) -f "$(BUILD_MAKEFILE)" --no-print-directory all

rebuild-test:
	@$(MAKE) -f "$(BUILD_MAKEFILE)" --no-print-directory clean
	@$(MAKE) -f "$(BUILD_MAKEFILE)" --no-print-directory test

clean:
	rm -rf $(BUILD_DIR)

help:
	@echo "make                 Build all four parameter modes for RTX 4090"
	@echo "make test            Run full batch=4 CPU/GPU correctness checks"
	@echo "make test-main     Run B3+O2+O3 valid/invalid checks"
	@echo "make bench BATCH=4096"
	@echo "make bench-a2 BATCH=4096   (A2 exact-warp microbenchmark)"
	@echo "make bench-o1 BATCH=4096   (O1 fused matrix-vector + Toom-Cook)"
	@echo "make bench-o2 BATCH=4096   (O2 streaming FO verify)"
	@echo "make bench-o1o2o3 BATCH=4096 (O1+O2+O3 combined)"
	@echo "make bench-o4 BATCH=4096   (O4 exact Toom vector inner product)"
	@echo "make bench-o5 BATCH=4096   (O5 cross-stage matrix residency)"
	@echo "make bench-o5-repeat BATCH=4096 RUNS=30 (hardened O5 repeated series)"
	@echo "make test-o5-identity      (O5 same-size mixed-key refresh checks)"
	@echo "make bench-main BATCH=4096 (B3+O2+O3 main path)"
	@echo "make bench-o1o4-switch BATCH=4096 RUNS=10 (full-pipeline O1/O4 switch check)"
	@echo "make bench-all       Run main configuration at batches: $(BATCHES)"
	@echo "make sanitizer       Run Compute Sanitizer memcheck"
	@echo "make sanitizer-main  Run main-path memcheck at batch=64"
	@echo "make reproduce-main/reproduce-ablation/reproduce-o5/reproduce-sanitizer-main"
	@echo "make rebuild         Clean and rebuild all four modes"
	@echo "make rebuild-test    Clean, rebuild, and run correctness checks"
	@echo "make mode1           Build only mode1 (also mode3/mode5/modeT)"
	@echo "make clean           Remove $(BUILD_DIR)"

ifneq ($(MODE),)
ifeq ($(MODE_DEFINE),)
$(error Unsupported MODE '$(MODE)'; use one of: $(MODES))
endif
-include $(DEPS)
endif

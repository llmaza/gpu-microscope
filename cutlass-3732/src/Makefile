# Minimal build for mma_bench (same flags as the measured binary). SPDX-License-Identifier: Apache-2.0
# Run from the package root:  make -f src/Makefile
NVCC  ?= /usr/local/cuda/bin/nvcc
CUDA  ?= /usr/local/cuda
FLAGS := -O3 -std=c++17 -lineinfo -gencode arch=compute_120a,code=[sm_120a,compute_120a] -Isrc
build/mma_bench: src/mma_bench.cu src/mscope/harness.cuh
	@mkdir -p build
	$(NVCC) $(FLAGS) $< -o $@ -L$(CUDA)/lib64/stubs -lnvidia-ml -Xptxas -v

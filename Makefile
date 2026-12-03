CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra
SRCS      = src/main_seq.cpp src/bpe.cpp
DEPS      = src/bpe.hpp src/unicode_tables.inc

all: bin/bpe_seq bin/bpe_seq_warm bin/bpe_omp bin/test_pretok_split bin/util_gpu_lanes

bin/bpe_seq: $(SRCS) $(DEPS)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) $(SRCS) -o $@ $(LDFLAGS)

# Warm variant of bpe_seq (Task 8): same flags, timed part run twice, second reported.
bin/bpe_seq_warm: src/main_seq_warm.cpp src/bpe.cpp $(DEPS)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/main_seq_warm.cpp src/bpe.cpp -o $@ $(LDFLAGS)

# OpenMP version. bpe.cpp is shared with bpe_seq; bpe_omp.cpp / pretok_par.cpp hold the OpenMP-only parts.
OMP_SRCS = src/main_omp.cpp src/bpe.cpp src/bpe_omp.cpp src/pretok_par.cpp
OMP_DEPS = $(DEPS) src/pretok_par.hpp src/thread_trace.hpp

bin/bpe_omp: $(OMP_SRCS) $(OMP_DEPS)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -fopenmp $(OMP_SRCS) -o $@ $(LDFLAGS)

# Checks that parallel pre-tokenization gives exactly the sequential Span sequence.
TEST_SRCS = src/test_pretok_split.cpp src/bpe.cpp src/pretok_par.cpp

bin/test_pretok_split: $(TEST_SRCS) $(OMP_DEPS)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -fopenmp $(TEST_SRCS) -o $@ $(LDFLAGS)

# GPU lane utilization replayed on the CPU (Task 11): k_short / k_long work per thread, no GPU needed.
bin/util_gpu_lanes: src/util_gpu_lanes.cpp src/bpe.cpp $(DEPS)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -fopenmp src/util_gpu_lanes.cpp src/bpe.cpp -o $@ $(LDFLAGS)

# CUDA version (REVIEW.md D26-D34). nvcc comes from the conda env PP_project (cuda-nvcc 12.9).
# Build WITHOUT activating the env: activation sets CXX/CXXFLAGS/LDFLAGS to conda's own gcc, which
# would also change how bpe_seq / bpe_omp are compiled. The host compiler is the system g++.
# Not part of `all`, so machines without nvcc can still build the CPU versions.
NVCC       ?= $(HOME)/miniconda3/envs/PP_project/bin/nvcc
CUDA_ARCH  ?= sm_75
NVCCFLAGS  ?= -std=c++17 -O3 -arch=$(CUDA_ARCH) -lineinfo -Xcompiler -fopenmp,-Wall,-Wextra
CUDA_SRCS   = src/main_cuda.cu src/bpe_cuda.cu
CUDA_HOST   = src/bpe.cpp src/pretok_par.cpp
CUDA_DEPS   = $(OMP_DEPS) src/bpe_cuda.hpp src/default_init.hpp

cuda: bin/bpe_cuda

bin/bpe_cuda: $(CUDA_SRCS) $(CUDA_HOST) $(CUDA_DEPS)
	@mkdir -p bin
	$(NVCC) -ccbin g++ $(NVCCFLAGS) $(CUDA_SRCS) $(CUDA_HOST) -o $@

# Same optimization level as the baseline, plus debug info / frame pointers so that
# perf and valgrind can attribute time to functions and source lines. See docs/profiling.md.
profile: bin/bpe_seq_prof

bin/bpe_seq_prof: $(SRCS) $(DEPS)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -g -fno-omit-frame-pointer $(SRCS) -o $@ $(LDFLAGS)

clean:
	rm -rf bin

.PHONY: all profile clean cuda

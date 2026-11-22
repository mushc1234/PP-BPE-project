CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra
SRCS      = src/main_seq.cpp src/bpe.cpp
DEPS      = src/bpe.hpp src/unicode_tables.inc

all: bin/bpe_seq bin/bpe_omp bin/test_pretok_split

bin/bpe_seq: $(SRCS) $(DEPS)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) $(SRCS) -o $@ $(LDFLAGS)

# OpenMP version. bpe.cpp is shared with bpe_seq; bpe_omp.cpp / pretok_par.cpp hold the OpenMP-only parts.
OMP_SRCS = src/main_omp.cpp src/bpe.cpp src/bpe_omp.cpp src/pretok_par.cpp
OMP_DEPS = $(DEPS) src/pretok_par.hpp

bin/bpe_omp: $(OMP_SRCS) $(OMP_DEPS)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -fopenmp $(OMP_SRCS) -o $@ $(LDFLAGS)

# Checks that parallel pre-tokenization gives exactly the sequential Span sequence.
TEST_SRCS = src/test_pretok_split.cpp src/bpe.cpp src/pretok_par.cpp

bin/test_pretok_split: $(TEST_SRCS) $(OMP_DEPS)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -fopenmp $(TEST_SRCS) -o $@ $(LDFLAGS)

# Same optimization level as the baseline, plus debug info / frame pointers so that
# perf and valgrind can attribute time to functions and source lines. See docs/profiling.md.
profile: bin/bpe_seq_prof

bin/bpe_seq_prof: $(SRCS) $(DEPS)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -g -fno-omit-frame-pointer $(SRCS) -o $@ $(LDFLAGS)

clean:
	rm -rf bin

.PHONY: all profile clean

// Per-thread, per-stage busy intervals for the OpenMP version (Task 11, bpe_omp --thread-trace FILE).
//
// Off by default: g_trace is null and every hook is one pointer test per parallel region (not per word).
// When on, each thread records omp_get_wtime() at the start and end of its own work in every parallel
// region, and the master records each stage's wall interval (from just before the region to just after
// it). Utilization of a stage = sum of busy time of all threads / (T x stage wall); the rest is time
// spent waiting at the region's barrier or not yet started. Serial stages are recorded as busy on
// thread 0 only.
//
// File format (CSV, times in ms from the start of pretokenize):
//   kind,stage,tid,start_ms,end_ms      kind = busy (one thread's work) or wall (the stage, master)
#pragma once

#include <omp.h>

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

enum TraceStage
{
    TS_PRETOK_CUT,    // serial: find the safe cut points
    TS_PRETOK_PIECES, // parallel: copy + pretokenize one piece per thread
    TS_PRETOK_ALLOC,  // serial: allocate the concatenated Span array
    TS_PRETOK_CONCAT, // parallel: copy each piece's Spans into it
    TS_PRETOK_SEQ,    // serial: sequential pretokenize (1 thread or --pretok seq)
    TS_ENC_ALLOC,     // serial: per-word arrays
    TS_ENCODE,        // parallel: encode loop (schedule(runtime))
    TS_SCAN,          // parallel: two-pass exclusive scan (the middle step is one thread)
    TS_RESIZE,        // serial: output array
    TS_COPY,          // parallel: copy tokens to their final position
    TS_COUNT
};

inline const char *trace_stage_name(int s)
{
    static const char *names[TS_COUNT] = {"pretok_cut", "pretok_pieces", "pretok_alloc", "pretok_concat",
                                          "pretok_seq", "enc_alloc", "encode", "scan", "resize", "copy"};
    return names[s];
}

struct ThreadTrace
{
    struct Ev
    {
        int stage;
        double t0, t1;
    };
    double origin;
    std::vector<std::vector<Ev>> busy_; // per thread (only that thread appends to its own vector)
    std::vector<Ev> wall_;              // master only

    explicit ThreadTrace(int threads) : origin(omp_get_wtime()), busy_(threads)
    {
        for (auto &v : busy_)
            v.reserve(64);
        wall_.reserve(64);
    }
    void reset() // start of the reported pass
    {
        origin = omp_get_wtime();
        for (auto &v : busy_)
            v.clear();
        wall_.clear();
    }
    void busy(int stage, double t0, double t1)
    {
        const int t = omp_get_thread_num();
        if (t < int(busy_.size()))
            busy_[t].push_back({stage, t0, t1});
    }
    void wall(int stage, double t0, double t1) { wall_.push_back({stage, t0, t1}); }
    void serial(int stage, double t0, double t1) // a serial stage: wall, and busy on thread 0
    {
        wall_.push_back({stage, t0, t1});
        busy_[0].push_back({stage, t0, t1});
    }
    void write(const std::string &path) const
    {
        FILE *f = std::fopen(path.c_str(), "w");
        if (!f)
            throw std::runtime_error("cannot write " + path);
        std::fprintf(f, "kind,stage,tid,start_ms,end_ms\n");
        for (const Ev &e : wall_)
            std::fprintf(f, "wall,%s,-1,%.4f,%.4f\n", trace_stage_name(e.stage), (e.t0 - origin) * 1e3,
                         (e.t1 - origin) * 1e3);
        for (size_t t = 0; t < busy_.size(); t++)
            for (const Ev &e : busy_[t])
                std::fprintf(f, "busy,%s,%zu,%.4f,%.4f\n", trace_stage_name(e.stage), t, (e.t0 - origin) * 1e3,
                             (e.t1 - origin) * 1e3);
        std::fclose(f);
    }
};

// Set by bpe_omp --thread-trace; null everywhere else (bpe_cuda, tests).
inline ThreadTrace *g_trace = nullptr;

// OpenMP BPE encoder.
//
// Usage: bpe_omp <input.txt> [-o ids.bin] [--algo naive|heap] [--threads N]
//                [--schedule static|dynamic|guided] [--chunk K] [--pretok seq|par]
//                [--scratch on|off] [--warm] [--thread-trace FILE] [--vocab path] [--merges path]
//   --warm: run pretokenize + encode once untimed first, report the second run (Task 8).
//   --thread-trace FILE: write every thread's busy interval in every parallel region of the reported
//                        run to FILE (Task 11, src/thread_trace.hpp). Off by default.
//   Same output (ids.bin) as `bpe_seq --algo naive`, byte for byte.
//   Prints the same timing lines as bpe_seq (so scripts/bench.sh works), plus per-thread
//   encode time / word count for the load-balance analysis.
//
// Encode stage (all of it is inside the "encode" time):
//   1. parallel for over words, schedule(runtime) = --schedule / --chunk.
//      Each thread appends the tokens of the words it gets to its OWN buffer, and records for
//      every word i: which thread encoded it, where in that thread's buffer, and how many tokens.
//      Nothing is shared between threads in this phase except the per-word arrays, which are
//      written at distinct indices.
//   2. Exclusive prefix sum of the per-word token counts -> position of every word in the output.
//      Parallel two-pass block scan.
//   3. parallel for over words (static): copy each word's tokens from its thread buffer to its
//      final position.
//   This keeps the output order independent of the schedule, so --schedule / --chunk change only
//   how the words are distributed, which is exactly what the experiment measures (REVIEW.md D20).
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "bpe.hpp"
#include "default_init.hpp"
#include "pretok_par.hpp"
#include "thread_trace.hpp"

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static void usage(const char *prog)
{
    std::cerr << "usage: " << prog
              << " <input.txt> [-o ids.bin] [--algo naive|heap] [--threads N]"
                 " [--schedule static|dynamic|guided] [--chunk K] [--pretok seq|par]"
                 " [--scratch on|off] [--warm] [--thread-trace FILE] [--vocab p] [--merges p]\n";
}

// In-place exclusive prefix sum of a[0..n-1]; a[n] receives the total. Parallel two-pass scan:
// each thread sums its contiguous block, the block sums are scanned sequentially (T values),
// then each thread rescans its block starting from its offset.
static void exclusive_scan(UninitVec<uint32_t> &a, size_t n)
{
    const int T = omp_get_max_threads();
    std::vector<uint64_t> block_sum(T + 1, 0);
    ThreadTrace *const tr = g_trace; // Task 11: null unless --thread-trace
    const double w0 = tr ? omp_get_wtime() : 0;
#pragma omp parallel num_threads(T)
    {
        const int t = omp_get_thread_num(), nt = omp_get_num_threads();
        const size_t lo = n * t / nt, hi = n * (t + 1) / nt;
        double b0 = tr ? omp_get_wtime() : 0;
        uint64_t s = 0;
        for (size_t i = lo; i < hi; i++)
            s += a[i];
        block_sum[t + 1] = s;
        if (tr)
            tr->busy(TS_SCAN, b0, omp_get_wtime());
#pragma omp barrier
#pragma omp single
        {
            b0 = tr ? omp_get_wtime() : 0;
            for (int k = 1; k <= nt; k++)
                block_sum[k] += block_sum[k - 1];
            if (tr)
                tr->busy(TS_SCAN, b0, omp_get_wtime());
        }
        // (implicit barrier after single)
        b0 = tr ? omp_get_wtime() : 0;
        uint64_t run = block_sum[t];
        for (size_t i = lo; i < hi; i++)
        {
            uint32_t v = a[i];
            a[i] = uint32_t(run);
            run += v;
        }
        if (tr)
            tr->busy(TS_SCAN, b0, omp_get_wtime());
    }
    if (tr)
        tr->wall(TS_SCAN, w0, omp_get_wtime());
    if (block_sum[T] > std::numeric_limits<uint32_t>::max())
        throw std::runtime_error("more than 2^32 tokens; widen the position array");
    a[n] = uint32_t(block_sum[T]);
}

int main(int argc, char **argv)
{
    std::string input, out_path, algo = "naive", schedule = "static", pretok = "seq", scratch = "on", trace_path;
    std::string vocab = "data/gpt2/vocab.json", merges = "data/gpt2/merges.txt";
    int threads = omp_get_max_threads();
    int chunk = 0; // 0 = OpenMP's default chunk size for the chosen schedule
    bool warm = false;
    for (int i = 1; i < argc; i++)
    {
        if (!strcmp(argv[i], "-o") && i + 1 < argc)
            out_path = argv[++i];
        else if (!strcmp(argv[i], "--vocab") && i + 1 < argc)
            vocab = argv[++i];
        else if (!strcmp(argv[i], "--merges") && i + 1 < argc)
            merges = argv[++i];
        else if (!strcmp(argv[i], "--algo") && i + 1 < argc)
            algo = argv[++i];
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc)
            threads = std::atoi(argv[++i]);
        else if (!strcmp(argv[i], "--schedule") && i + 1 < argc)
            schedule = argv[++i];
        else if (!strcmp(argv[i], "--chunk") && i + 1 < argc)
            chunk = std::atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pretok") && i + 1 < argc)
            pretok = argv[++i];
        else if (!strcmp(argv[i], "--scratch") && i + 1 < argc)
            scratch = argv[++i];
        else if (!strcmp(argv[i], "--warm"))
            warm = true;
        else if (!strcmp(argv[i], "--thread-trace") && i + 1 < argc)
            trace_path = argv[++i];
        else
            input = argv[i];
    }
    if (input.empty() || (algo != "naive" && algo != "heap") || threads < 1 || threads > 255 || chunk < 0 ||
        (schedule != "static" && schedule != "dynamic" && schedule != "guided") ||
        (pretok != "seq" && pretok != "par") || (scratch != "on" && scratch != "off"))
    {
        usage(argv[0]);
        return 1;
    }

    try
    {
        Tokenizer tok;
        tok.load(vocab, merges);

        std::ifstream f(input, std::ios::binary);
        if (!f)
            throw std::runtime_error("cannot open " + input);
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string text = ss.str();

        omp_set_dynamic(0); // always use exactly `threads` threads
        omp_set_num_threads(threads);
        // schedule(runtime) below picks this up. chunk <= 0 means "implementation default".
        const omp_sched_t kind_req = schedule == "static"    ? omp_sched_static
                                     : schedule == "dynamic" ? omp_sched_dynamic
                                                             : omp_sched_guided;
        omp_set_schedule(kind_req, chunk);

        // --warm (Task 8, D48): run the whole pretokenize + encode once in this process without
        // reporting it, then time the second run (OpenMP thread team created, allocator and caches warm,
        // as in a long-running server). Without --warm there is one pass, exactly as before.
        const int passes = warm ? 2 : 1;
        std::unique_ptr<ThreadTrace> trace;
        if (!trace_path.empty())
        {
            trace.reset(new ThreadTrace(threads));
            g_trace = trace.get();
        }
        ThreadTrace *const tr = g_trace;
        for (int pass = 0; pass < passes; pass++)
        {
            if (tr)
                tr->reset(); // only the reported (last) pass is kept
            // ---------------- pretokenize ----------------
            auto t0 = Clock::now();
            PretokTimes ptm;
            // With one thread "par" is the same as "seq" (one piece), so call the sequential function
            // directly instead of copying its result into a SpanVec.
            std::vector<Span> words_seq;
            SpanVec words_par;
            if (pretok == "par" && threads > 1)
                words_par = pretokenize_parallel(text, threads, nullptr, &ptm);
            else
            {
                const double a = tr ? omp_get_wtime() : 0;
                words_seq = Tokenizer::pretokenize(text);
                if (tr)
                    tr->serial(TS_PRETOK_SEQ, a, omp_get_wtime());
            }
            const Span *words = words_par.empty() ? words_seq.data() : words_par.data();
            const size_t n_words = words_par.empty() ? words_seq.size() : words_par.size();
            double t_pre = ms_since(t0);

            // ---------------- encode ----------------
            const int algo_id = algo == "heap" ? 2 : (scratch == "on" ? 0 : 1); // 0 naive+scratch, 1 naive, 2 heap
            std::vector<double> thread_ms(threads, 0.0);
            std::vector<size_t> thread_words(threads, 0);
            UninitVec<int32_t> ids; // not zero-filled: every element is written by the parallel copy

            t0 = Clock::now();
            double e_alloc = 0, e_phase1 = 0, e_scan = 0, e_copy = 0; // encode stages (D24)
            auto ts0 = Clock::now();
            double w0 = tr ? omp_get_wtime() : 0;

            std::vector<std::vector<int32_t>> tbuf(threads); // per-thread token buffer
            // Not zero-filled (D24): phase 1 writes every index, so the pages are first touched in parallel.
            UninitVec<uint32_t> cnt(n_words + 1);            // tokens per word -> later: output position
            UninitVec<uint32_t> off(n_words);                // start of word i in its thread's buffer
            UninitVec<uint8_t> owner(n_words);               // thread that encoded word i
            e_alloc = ms_since(ts0);
            if (tr)
            {
                tr->serial(TS_ENC_ALLOC, w0, omp_get_wtime());
                w0 = omp_get_wtime();
            }
            ts0 = Clock::now();

    #pragma omp parallel
            {
                const double b0 = tr ? omp_get_wtime() : 0;
                const int tid = omp_get_thread_num();
                std::vector<int32_t> &out = tbuf[tid];
                // Each thread will hold ~ its share of the tokens; ~1.15 tokens per word on WikiText.
                out.reserve(size_t(1.25 * n_words / threads) + 1024);
                std::vector<int32_t> work; // reusable scratch for encode_word_scratch
                size_t my_words = 0;
                const double ts = omp_get_wtime();

    #pragma omp for schedule(runtime) nowait
                for (size_t i = 0; i < n_words; i++)
                {
                    const Span &w = words[i];
                    const size_t before = out.size();
                    if (algo_id == 0)
                        tok.encode_word_scratch(text.data() + w.offset, w.length, work, out);
                    else if (algo_id == 1)
                        tok.encode_word(text.data() + w.offset, w.length, out);
                    else
                        tok.encode_word_heap(text.data() + w.offset, w.length, out);
                    off[i] = uint32_t(before);
                    cnt[i] = uint32_t(out.size() - before);
                    owner[i] = uint8_t(tid);
                    my_words++;
                }
                // nowait: measure this thread's own work, not the wait for the slowest thread.
                thread_ms[tid] = (omp_get_wtime() - ts) * 1000.0;
                thread_words[tid] = my_words;
                if (tr)
                    tr->busy(TS_ENCODE, b0, omp_get_wtime());
            }
            if (tr)
                tr->wall(TS_ENCODE, w0, omp_get_wtime());

            for (int t = 0; t < threads; t++)
                if (tbuf[t].size() > std::numeric_limits<uint32_t>::max())
                    throw std::runtime_error("thread buffer larger than 2^32 tokens");

            e_phase1 = ms_since(ts0);
            ts0 = Clock::now();
            exclusive_scan(cnt, n_words); // cnt[i] = output position of word i, cnt[n] = total
            e_scan = ms_since(ts0);
            ts0 = Clock::now();
            w0 = tr ? omp_get_wtime() : 0;
            ids.resize(cnt[n_words]);
            if (tr)
            {
                tr->serial(TS_RESIZE, w0, omp_get_wtime());
                w0 = omp_get_wtime();
            }

    #pragma omp parallel
            {
                const double b0 = tr ? omp_get_wtime() : 0;
    #pragma omp for schedule(static) nowait
                for (size_t i = 0; i < n_words; i++)
                {
                    const int32_t *src = tbuf[owner[i]].data() + off[i];
                    std::copy(src, src + (cnt[i + 1] - cnt[i]), ids.data() + cnt[i]);
                }
                if (tr)
                    tr->busy(TS_COPY, b0, omp_get_wtime());
            }
            if (tr)
                tr->wall(TS_COPY, w0, omp_get_wtime());

            e_copy = ms_since(ts0); // includes ids.resize (zero-fill)
            double t_enc = ms_since(t0);

            if (pass + 1 < passes)
                continue; // warm-up pass: nothing is reported or written

            // ---------------- report ----------------
            omp_sched_t kind;
            int got_chunk;
            omp_get_schedule(&kind, &got_chunk);
            // libgomp may report the monotonic modifier bit; strip it before comparing.
            kind = omp_sched_t(int(kind) & ~int(omp_sched_monotonic));
            const char *kind_name = kind == omp_sched_static    ? "static"
                                    : kind == omp_sched_dynamic ? "dynamic"
                                    : kind == omp_sched_guided  ? "guided"
                                                                : "other";

            double total = t_pre + t_enc;
            std::printf("algorithm  : %s%s\n", algo.c_str(), algo == "naive" ? (scratch == "on" ? " (scratch)" : " (alloc per word)") : "");
            std::printf("threads    : %d\n", threads);
            std::printf("schedule   : %s (requested %s, chunk %d)\n", kind_name, schedule.c_str(), got_chunk);
            std::printf("pretok mode: %s\n", pretok.c_str());
            if (warm)
                std::printf("warm       : on (second run in this process is reported)\n");
            std::printf("bytes      : %zu\n", text.size());
            std::printf("words      : %zu\n", n_words);
            std::printf("tokens     : %zu\n", ids.size());
            std::printf("pretokenize: %.2f ms\n", t_pre);
            std::printf("encode     : %.2f ms\n", t_enc);
            std::printf("total      : %.2f ms  (%.0f tokens/s)\n", total, ids.size() / (total / 1000.0));

            // Stage breakdown. Keys do not start with "pretokenize"/"encode"/"total", so bench.sh ignores them.
            if (!words_par.empty())
                std::printf("stage pretok: cut %.2f | parallel %.2f (max piece: copy %.2f, scan %.2f) | alloc %.2f | concat %.2f ms\n",
                            ptm.cut_ms, ptm.parallel_ms, ptm.copy_ms, ptm.scan_ms, ptm.alloc_ms, ptm.concat_ms);
            std::printf("stage encode: alloc %.2f | phase1 %.2f | scan %.2f | resize+copy %.2f ms\n",
                        e_alloc, e_phase1, e_scan, e_copy);

            // Per-thread lines use the prefix "thread" so bench.sh does not mistake them for timing keys.
            double sum_ms = 0, max_ms = 0;
            size_t sum_words = 0;
            for (int t = 0; t < threads; t++)
            {
                std::printf("thread %-3d : %10.2f ms  %12zu words\n", t, thread_ms[t], thread_words[t]);
                sum_ms += thread_ms[t];
                max_ms = std::max(max_ms, thread_ms[t]);
                sum_words += thread_words[t];
            }
            double mean_ms = sum_ms / threads;
            std::printf("imbalance  : %.3f (max/mean thread encode time)\n", mean_ms > 0 ? max_ms / mean_ms : 0.0);
            if (sum_words != n_words)
                std::fprintf(stderr, "warning: per-thread word counts sum to %zu, expected %zu\n", sum_words, n_words);

            if (!out_path.empty())
            {
                std::ofstream o(out_path, std::ios::binary);
                o.write(reinterpret_cast<const char *>(ids.data()), ids.size() * sizeof(int32_t));
            }
            if (tr)
            {
                tr->write(trace_path);
                std::printf("thread trace: %s\n", trace_path.c_str());
            }
        }
    }
    catch (const std::exception &e)
    {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}

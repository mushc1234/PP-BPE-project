// GPU lane utilization from the data (Task 11): no profiler (no ncu / nsys on ws-2080ti-01, and
// perf_event_paranoid = 4), so the work of every GPU thread is computed on the CPU by replaying the
// kernels' loops on the same input. This is the fraction of lanes that HAVE work, not a hardware
// counter such as warp execution efficiency (divergence inside a round, memory stalls are not seen).
//
// Usage: util_gpu_lanes <input.txt> [--threshold 64] [--vocab p] [--merges p]
//
// k_short (src/bpe_cuda.cu): one thread per word, launch order j = 0..n-1 (all words, words longer than
//   the threshold return at once), or the D34 order (--sort length: stable counting sort by
//   min(len, threshold + 1)). A warp = 32 consecutive j. Work of a lane:
//     iters   = iterations of the `while (n >= 2)` merge loop (including the last one that finds no pair)
//     lookups = sum over those iterations of (n - 1) = hash lookups in the inner loop
//   warp utilization = sum of lane work / (32 x max lane work); reported as the average over warps
//   weighted by 32 x max (= the share of lane-slots that do work while the warp runs).
// k_long: one block of 256 threads per word longer than the threshold. In each round's lookup loop
//   (`for k = threadIdx.x; k + 1 < n; k += 256`) min(n - 1, 256) threads have a pair to look up.
//   utilization = sum over rounds of min(n - 1, 256) / (256 x rounds), rounds including the last one.
// Self-check: the replayed merge loop must give exactly Tokenizer::encode_word's tokens for every word.
#include <omp.h>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "bpe.hpp"

namespace
{
constexpr int LONG_BLOCK = 256;

struct Work
{
    uint32_t iters = 0;
    uint64_t lookups = 0;
    uint64_t long_active = 0; // sum of min(n - 1, 256) over rounds
};

// The merge loop of k_short / k_long (same rounds: best pair, all its occurrences left to right).
Work replay(const Tokenizer &tok, const unsigned char *s, int len, std::vector<int32_t> &ids)
{
    const auto &M = tok.merge_table();
    const int32_t *byte_id = tok.byte_ids();
    ids.resize(len);
    for (int k = 0; k < len; k++)
        ids[k] = byte_id[s[k]];
    int n = len;
    Work w;
    while (n >= 2)
    {
        w.iters++;
        w.lookups += uint64_t(n - 1);
        w.long_active += uint64_t(std::min(n - 1, LONG_BLOCK));
        int best = INT_MAX, ba = 0, bb = 0, br = 0;
        for (int k = 0; k + 1 < n; k++)
        {
            const auto it = M.find((uint64_t(uint32_t(ids[k])) << 32) | uint32_t(ids[k + 1]));
            if (it != M.end() && it->second.rank < best)
            {
                best = it->second.rank;
                ba = ids[k];
                bb = ids[k + 1];
                br = it->second.result;
            }
        }
        if (best == INT_MAX)
            break;
        int o = 0;
        for (int k = 0; k < n;)
        {
            if (k + 1 < n && ids[k] == ba && ids[k + 1] == bb)
            {
                ids[o++] = br;
                k += 2;
            }
            else
                ids[o++] = ids[k++];
        }
        n = o;
    }
    ids.resize(n);
    return w;
}

struct WarpStat
{
    double iters_util, lookups_util; // weighted averages
    size_t warps;
};

template <class Get>
WarpStat warps(size_t n, Get work_of) // work_of(j) -> (iters, lookups) of lane j in launch order
{
    double si = 0, mi = 0, sl = 0, ml = 0;
    size_t cnt = 0;
#pragma omp parallel for reduction(+ : si, mi, sl, ml, cnt) schedule(static)
    for (size_t w0 = 0; w0 < n; w0 += 32)
    {
        uint64_t sumi = 0, maxi = 0, suml = 0, maxl = 0;
        for (size_t j = w0; j < std::min(n, w0 + 32); j++)
        {
            const auto [it, lk] = work_of(j);
            sumi += it;
            maxi = std::max<uint64_t>(maxi, it);
            suml += lk;
            maxl = std::max<uint64_t>(maxl, lk);
        }
        if (maxi == 0)
            continue; // no lane has work (e.g. 32 long words): the warp exits at once
        si += double(sumi);
        mi += 32.0 * double(maxi);
        sl += double(suml);
        ml += 32.0 * double(maxl);
        cnt++;
    }
    return {mi > 0 ? si / mi : 0, ml > 0 ? sl / ml : 0, cnt};
}
} // namespace

int main(int argc, char **argv)
{
    std::string input, vocab = "data/gpt2/vocab.json", merges = "data/gpt2/merges.txt";
    int threshold = 64;
    for (int i = 1; i < argc; i++)
    {
        if (!strcmp(argv[i], "--threshold") && i + 1 < argc)
            threshold = std::atoi(argv[++i]);
        else if (!strcmp(argv[i], "--vocab") && i + 1 < argc)
            vocab = argv[++i];
        else if (!strcmp(argv[i], "--merges") && i + 1 < argc)
            merges = argv[++i];
        else
            input = argv[i];
    }
    if (input.empty() || threshold < 1 || threshold > 64)
    {
        std::cerr << "usage: " << argv[0] << " <input.txt> [--threshold 64] [--vocab p] [--merges p]\n";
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
        const auto words = Tokenizer::pretokenize(text);
        const size_t n = words.size();

        std::vector<uint32_t> iters(n);
        std::vector<uint64_t> lookups(n);
        uint64_t long_words = 0, long_rounds = 0, long_active = 0, mismatches = 0, tokens = 0;
#pragma omp parallel reduction(+ : long_words, long_rounds, long_active, mismatches, tokens)
        {
            std::vector<int32_t> ids, ref;
#pragma omp for schedule(dynamic, 4096)
            for (size_t i = 0; i < n; i++)
            {
                const Span &w = words[i];
                const Work r = replay(tok, reinterpret_cast<const unsigned char *>(text.data()) + w.offset,
                                      int(w.length), ids);
                ref.clear();
                tok.encode_word(text.data() + w.offset, w.length, ref);
                if (ref != ids)
                    mismatches++;
                tokens += ids.size();
                if (w.length > size_t(threshold))
                {
                    iters[i] = 0; // k_short returns at once for long words
                    lookups[i] = 0;
                    long_words++;
                    long_rounds += r.iters;
                    long_active += r.long_active;
                }
                else
                {
                    iters[i] = r.iters;
                    lookups[i] = r.lookups;
                }
            }
        }

        // D34 order: stable counting sort by min(len, threshold + 1)
        const int B = threshold + 2;
        std::vector<size_t> start(B + 1, 0);
        for (size_t i = 0; i < n; i++)
            start[std::min<size_t>(words[i].length, threshold + 1) + 1]++;
        for (int b = 0; b < B; b++)
            start[b + 1] += start[b];
        std::vector<uint32_t> order(n);
        for (size_t i = 0; i < n; i++)
            order[start[std::min<size_t>(words[i].length, threshold + 1)]++] = uint32_t(i);

        const WarpStat un = warps(n, [&](size_t j) { return std::pair<uint64_t, uint64_t>(iters[j], lookups[j]); });
        const WarpStat so = warps(n, [&](size_t j) {
            const uint32_t i = order[j];
            return std::pair<uint64_t, uint64_t>(iters[i], lookups[i]);
        });

        std::printf("input      : %s\n", input.c_str());
        std::printf("bytes      : %zu\n", text.size());
        std::printf("words      : %zu  (short %zu, long %llu; threshold %d)\n", n, n - size_t(long_words),
                    (unsigned long long)long_words, threshold);
        std::printf("tokens     : %llu\n", (unsigned long long)tokens);
        std::printf("self-check : %llu mismatches vs encode_word\n", (unsigned long long)mismatches);
        std::printf("k_short unsorted: warps %zu  lane util (iterations) %.4f  (lookups) %.4f\n", un.warps,
                    un.iters_util, un.lookups_util);
        std::printf("k_short sorted  : warps %zu  lane util (iterations) %.4f  (lookups) %.4f\n", so.warps,
                    so.iters_util, so.lookups_util);
        if (long_rounds)
            std::printf("k_long          : words %llu  rounds %llu  active threads in lookup loop %.4f  (mean %.1f of %d)\n",
                        (unsigned long long)long_words, (unsigned long long)long_rounds,
                        double(long_active) / (double(LONG_BLOCK) * double(long_rounds)),
                        double(long_active) / double(long_rounds), LONG_BLOCK);
        else
            std::printf("k_long          : no long words\n");
        return mismatches ? 2 : 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}

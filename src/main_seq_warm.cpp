// Sequential BPE baseline, warm variant (Task 8, REVIEW.md D48).
//
// Usage: bpe_seq_warm <input.txt> [-o ids.bin] [--algo naive|heap] [--vocab path] [--merges path]
//   Same as bpe_seq (src/main_seq.cpp, unchanged), but the timed part (pretokenize + encode loop,
//   copied from main_seq.cpp) runs twice in the same process and only the second run is reported:
//   allocator, page tables and caches are warm, as in a long-running server.
//   Kept as a separate file so the teammate's main_seq.cpp is not modified.
//   Copied from src/main_seq.cpp as of commit 2d804c4 (its last change):
//     main_seq.cpp lines 15-54 (ms_since, option parsing, loading)  -> here lines 24-63
//     main_seq.cpp lines 57-72 (timed part: pretokenize, encode)    -> here lines 67-82, inside the pass loop
//     main_seq.cpp lines 74-87 (report lines, writing ids.bin)      -> here lines 86-100
//   Differences: the pass loop, `if (pass == 0) continue;`, the "warm" report line, and two trailing
//   comments dropped (algo = "naive" and the std::ios::binary comment); the code is otherwise identical.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "bpe.hpp"

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

int main(int argc, char **argv)
{
    std::string input, out_path, algo = "naive";
    std::string vocab = "data/gpt2/vocab.json", merges = "data/gpt2/merges.txt";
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
        else
            input = argv[i];
    }
    if (input.empty() || (algo != "naive" && algo != "heap"))
    {
        std::cerr << "usage: " << argv[0] << " <input.txt> [-o ids.bin] [--algo naive|heap] [--vocab p] [--merges p]\n";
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

        for (int pass = 0; pass < 2; pass++) // pass 0: warm-up, not reported
        {
            auto t0 = Clock::now();
            auto words = Tokenizer::pretokenize(text);
            double t_pre = ms_since(t0);

            t0 = Clock::now();
            std::vector<int32_t> ids;
            ids.reserve(text.size() / 3);
            const bool use_heap = (algo == "heap");
            for (const Span &w : words)
            {
                if (use_heap)
                    tok.encode_word_heap(text.data() + w.offset, w.length, ids);
                else
                    tok.encode_word(text.data() + w.offset, w.length, ids);
            }
            double t_enc = ms_since(t0);
            if (pass == 0)
                continue;

            double total = t_pre + t_enc;
            std::printf("algorithm  : %s\n", algo.c_str());
            std::printf("warm       : on (second run in this process is reported)\n");
            std::printf("bytes      : %zu\n", text.size());
            std::printf("words      : %zu\n", words.size());
            std::printf("tokens     : %zu\n", ids.size());
            std::printf("pretokenize: %.2f ms\n", t_pre);
            std::printf("encode     : %.2f ms\n", t_enc);
            std::printf("total      : %.2f ms  (%.0f tokens/s)\n", total, ids.size() / (total / 1000.0));

            if (!out_path.empty())
            {
                std::ofstream o(out_path, std::ios::binary);
                o.write(reinterpret_cast<const char *>(ids.data()), ids.size() * sizeof(int32_t));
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

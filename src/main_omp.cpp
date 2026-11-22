// OpenMP BPE encoder.
//
// Usage: bpe_omp <input.txt> [-o ids.bin] [--algo naive|heap] [--threads N]
//                [--schedule static|dynamic|guided] [--chunk K] [--pretok seq|par]
//                [--vocab path] [--merges path]
//   Same output (ids.bin) as `bpe_seq --algo naive`, byte for byte.
//   Prints the same timing lines as bpe_seq (so scripts/bench.sh works), plus per-thread
//   encode time / word count for the load-balance analysis.
//
// =====================================================================================
// 骨架說明（寫完後可刪掉這段與所有「提示」）
//   * CLI、讀檔、計時、輸出格式、寫 ids.bin 都已寫好，不用動。
//   * 目前每個 TODO 都有一個「sequential fallback」，所以程式現在就能編譯、跑出正確結果
//     （但完全沒有平行）。一次換掉一個 TODO，每換一個就跑一次 cmp，比較好除錯。
//   * 驗證：
//       bin/bpe_seq data/wikitext-103/test.txt --algo naive -o /tmp/ref.bin
//       bin/bpe_omp data/wikitext-103/test.txt --threads 8 -o /tmp/omp.bin
//       cmp /tmp/ref.bin /tmp/omp.bin && echo identical
// =====================================================================================
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "bpe.hpp"
#include "pretok_par.hpp"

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
                 " [--vocab p] [--merges p]\n";
}

int main(int argc, char **argv)
{
    std::string input, out_path, algo = "naive", schedule = "static", pretok = "seq";
    std::string vocab = "data/gpt2/vocab.json", merges = "data/gpt2/merges.txt";
    int threads = omp_get_max_threads();
    int chunk = 0; // 0 = let OpenMP pick its default chunk size for the chosen schedule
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
        else
            input = argv[i];
    }
    if (input.empty() || (algo != "naive" && algo != "heap") || threads < 1 || chunk < 0 ||
        (schedule != "static" && schedule != "dynamic" && schedule != "guided") ||
        (pretok != "seq" && pretok != "par"))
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

        omp_set_num_threads(threads);

        // TODO(scheduling, 設計點 3): 讓 --schedule / --chunk 真的生效。
        //   提示：
        //   - `schedule(...)` 子句裡的種類是編譯期寫死的，不能直接放一個執行期的字串。
        //     查一下 OpenMP 的 `schedule(runtime)` 和 `omp_set_schedule()` / `omp_sched_t`。
        //   - chunk = 0 代表「用預設值」，看規格裡 omp_set_schedule 對 chunk <= 0 怎麼處理。
        //   - 實驗時思考：train 有約 1.04 億個 word、平均 5 bytes，dynamic 搭配 chunk=1 的話，
        //     每個 word 都要去搶一次共用計數器，排程開銷和 encode 一個 word 的時間相比如何？
        //   - 寫完後印出 omp_get_schedule() 的結果確認真的有設定成功。

        // ---------------- pretokenize ----------------
        auto t0 = Clock::now();
        std::vector<Span> words;
        if (pretok == "par")
            words = pretokenize_parallel(text, threads); // 設計點 4，實作在 src/pretok_par.cpp
        else
            words = Tokenizer::pretokenize(text);
        double t_pre = ms_since(t0);

        // ---------------- encode ----------------
        const bool use_heap = (algo == "heap");
        const size_t n_words = words.size();
        std::vector<double> thread_ms(threads, 0.0);  // per-thread encode time (load balance)
        std::vector<size_t> thread_words(threads, 0); // per-thread number of words encoded
        std::vector<int32_t> ids;

        t0 = Clock::now();

        // TODO(輸出順序, 設計點 1): 平行 encode 所有 word，結果 `ids` 要和 sequential 的順序完全相同。
        //   多個 thread 不能同時 push_back 到同一個 vector（data race；就算加 critical 順序也會亂）。
        //   兩種作法選一種（報告裡要寫為什麼選它，可以兩種都做來比較）：
        //   (a) 兩趟：
        //       第一趟平行算出每個 word 的 token 數 → 對這個陣列做 prefix sum，得到每個 word 在 ids 裡的
        //       起始位置 → ids.resize(總數) → 第二趟平行把每個 word 的 token 寫到自己的位置。
        //       想一想：第一趟要不要把 token 先存起來？如果不存，第二趟要重新 encode 一次，代價多大？
        //       prefix sum 本身要不要平行？（1 億個元素的 sequential scan 大概多少 ms？）
        //   (b) 每個「區塊」自己的 buffer：
        //       把 word 切成區塊，每個區塊 encode 到自己的 vector<int32_t>，最後依區塊順序串接。
        //       注意：區塊要對應「連續的 word 範圍」。schedule(static, K) 時一個 thread 拿到的是
        //       好幾段不相鄰的 word，所以 buffer 應該對應區塊而不是對應 thread。
        //       串接本身也可以平行（先算每個區塊的大小與起始位置……其實又回到 prefix sum）。
        //
        // TODO(暫存配置, 設計點 2): 每個 thread 準備一個可重用的 scratch buffer，改呼叫
        //   tok.encode_word_scratch(...)（實作在 src/bpe_omp.cpp，也是 TODO）。
        //   用 `--threads 1` 和 bpe_seq 比較，再看 8 / 16 threads 時差多少，就知道 malloc 是不是瓶頸。
        //   heap 版目前沒有 scratch 版本，--algo heap 直接呼叫 encode_word_heap 即可（要不要做自己決定）。
        //
        // TODO(load balance): 每個 thread 記錄自己 encode 花的時間與處理的 word 數，
        //   寫進 thread_ms[tid] / thread_words[tid]（下面印出的部分已寫好）。
        //   提示：用 omp_get_thread_num()、omp_get_wtime()；量的是「這個 thread 做完自己那份工作」
        //   的時間，想一想迴圈結尾的隱含 barrier 會不會讓每個 thread 量到的時間都一樣（`nowait`）。
        //
        // ---- sequential fallback：上面都寫完後刪掉這段 ----
        ids.reserve(text.size() / 3);
        for (size_t i = 0; i < n_words; i++)
        {
            const Span &w = words[i];
            if (use_heap)
                tok.encode_word_heap(text.data() + w.offset, w.length, ids);
            else
                tok.encode_word(text.data() + w.offset, w.length, ids);
        }
        thread_ms[0] = ms_since(t0);
        thread_words[0] = n_words;
        // ---- fallback 結束 ----

        double t_enc = ms_since(t0);

        // ---------------- report (already done) ----------------
        omp_sched_t kind;
        int got_chunk;
        omp_get_schedule(&kind, &got_chunk);
        const char *kind_name = kind == omp_sched_static ? "static"
                                : kind == omp_sched_dynamic ? "dynamic"
                                : kind == omp_sched_guided  ? "guided"
                                                            : "other";

        double total = t_pre + t_enc;
        std::printf("algorithm  : %s\n", algo.c_str());
        std::printf("threads    : %d\n", threads);
        std::printf("schedule   : %s (requested %s, chunk %d)\n", kind_name, schedule.c_str(), got_chunk);
        std::printf("pretok mode: %s\n", pretok.c_str());
        std::printf("bytes      : %zu\n", text.size());
        std::printf("words      : %zu\n", n_words);
        std::printf("tokens     : %zu\n", ids.size());
        std::printf("pretokenize: %.2f ms\n", t_pre);
        std::printf("encode     : %.2f ms\n", t_enc);
        std::printf("total      : %.2f ms  (%.0f tokens/s)\n", total, ids.size() / (total / 1000.0));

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
    }
    catch (const std::exception &e)
    {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}

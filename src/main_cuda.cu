// CUDA BPE encoder: CPU pre-tokenization (OpenMP) + GPU encoding.
//
// Usage: bpe_cuda <input.txt> [-o ids.bin] [--threads N] [--pretok seq|par] [--long-threshold K]
//                 [--sort none|length] [--batch-words N] [--pageable] [--no-selftest] [--warm] [--vocab path] [--merges path]
//                 [--kernel hybrid|blockbpe] [--bbpe-block 128|256|512|1024]
//   --kernel blockbpe: every word is encoded by k_blockbpe (one block per word, BlockBPE Algorithm 1,
//   ported from github.com/venugopalkadamba/gpu-tokenizer); --long-threshold and --sort are ignored.
//   Same output (ids.bin) as `bpe_seq --algo naive`, byte for byte.
//   Timing lines: pretokenize / encode / total as bpe_seq (bench.sh works); encode = pack + H2D +
//   kernels + D2H (+ sort). One-off costs (CUDA context, table upload, pinning, allocation) are
//   printed separately, and "end-to-end" adds them to total.
//   --warm: run pretokenize + encode once untimed first, report the second run (Task 8).
#include <omp.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "bpe.hpp"
#include "bpe_cuda.hpp"
#include "pretok_par.hpp"

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

int main(int argc, char **argv)
{
    std::string input, out_path, pretok = "par", sort = "none", kernel = "hybrid";
    int bbpe_block = 512;
    std::string vocab = "data/gpt2/vocab.json", merges = "data/gpt2/merges.txt";
    int threads = omp_get_max_threads(), long_threshold = 64;
    size_t batch_words = 0; // 0 = whole input in one batch
    bool selftest = true, pinned = true, warm = false;
    for (int i = 1; i < argc; i++)
    {
        if (!strcmp(argv[i], "-o") && i + 1 < argc)
            out_path = argv[++i];
        else if (!strcmp(argv[i], "--vocab") && i + 1 < argc)
            vocab = argv[++i];
        else if (!strcmp(argv[i], "--merges") && i + 1 < argc)
            merges = argv[++i];
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc)
            threads = std::atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pretok") && i + 1 < argc)
            pretok = argv[++i];
        else if (!strcmp(argv[i], "--long-threshold") && i + 1 < argc)
            long_threshold = std::atoi(argv[++i]);
        else if (!strcmp(argv[i], "--sort") && i + 1 < argc)
            sort = argv[++i];
        else if (!strcmp(argv[i], "--batch-words") && i + 1 < argc)
            batch_words = std::strtoull(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "--kernel") && i + 1 < argc)
            kernel = argv[++i];
        else if (!strcmp(argv[i], "--bbpe-block") && i + 1 < argc)
            bbpe_block = std::atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pageable"))
            pinned = false;
        else if (!strcmp(argv[i], "--no-selftest"))
            selftest = false;
        else if (!strcmp(argv[i], "--warm"))
            warm = true;
        else
            input = argv[i];
    }
    if (input.empty() || threads < 1 || (pretok != "seq" && pretok != "par") || (sort != "none" && sort != "length") ||
        long_threshold < 1 || long_threshold > 64 || (kernel != "hybrid" && kernel != "blockbpe") ||
        (bbpe_block != 128 && bbpe_block != 256 && bbpe_block != 512 && bbpe_block != 1024))
    {
        std::cerr << "usage: " << argv[0]
                  << " <input.txt> [-o ids.bin] [--threads N] [--pretok seq|par] [--long-threshold 1..64]"
                     " [--sort none|length] [--batch-words N] [--pageable] [--no-selftest] [--warm] [--vocab p] [--merges p]"
                     " [--kernel hybrid|blockbpe] [--bbpe-block 128|256|512|1024]\n";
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

        // ---- one-off setup: CUDA context + hash table upload ----
        auto t0 = Clock::now();
        cudaFree(nullptr); // create the context
        double t_ctx = ms_since(t0);
        t0 = Clock::now();
        CudaEncoder enc(tok, pinned);
        enc.kernel = kernel == "blockbpe" ? GpuKernel::BlockBPE : GpuKernel::Hybrid;
        enc.bbpe_block = bbpe_block;
        double t_table = ms_since(t0);
        if (selftest && enc.self_test(tok) != 0)
            throw std::runtime_error("GPU hash table self-test failed");

        // --warm (Task 8, D48): pretokenize + encode the same input once in this process without
        // reporting it, then time the second run. The OpenMP thread team, the device and pinned host
        // buffers (grown on demand, so the second run allocates nothing) and the caches are warm; the
        // text is pinned again on every encode() call (cudaHostRegister / Unregister), so "pin" stays.
        const int passes = warm ? 2 : 1;
        for (int pass = 0; pass < passes; pass++)
        {
            // ---- pretokenize (CPU) ----
            t0 = Clock::now();
            std::vector<Span> words_seq;
            SpanVec words_par;
            if (pretok == "par" && threads > 1)
                words_par = pretokenize_parallel(text, threads);
            else
                words_seq = Tokenizer::pretokenize(text);
            const Span *words = words_par.empty() ? words_seq.data() : words_par.data();
            const size_t n_words = words_par.empty() ? words_seq.size() : words_par.size();
            double t_pre = ms_since(t0);

            // ---- encode (GPU) ----
            CudaTimes tm;
            CudaStats st;
            enc.encode(text, words, n_words, long_threshold, sort == "length", batch_words, tm, st);
            const double t_enc = tm.pack + tm.sort + tm.h2d + tm.k_short + tm.k_long + tm.scan + tm.compact + tm.d2h;
            const double total = t_pre + t_enc;
            if (pass + 1 < passes)
                continue; // warm-up pass: nothing is reported or written

            const auto &hs = enc.hash_stats;

            cudaDeviceProp prop;
            cudaGetDeviceProperties(&prop, 0);
            std::printf("algorithm  : cuda (%s, sm_%d%d)\n", prop.name, prop.major, prop.minor);
            std::printf("pretok mode: %s, %d CPU threads\n", pretok.c_str(), threads);
            if (kernel == "blockbpe")
                std::printf("kernel     : blockbpe (every word -> one block of %d threads; k_long column = k_blockbpe); "
                            "host memory: %s\n",
                            bbpe_block, pinned ? "pinned" : "pageable");
            else
                std::printf("long words : > %d bytes -> block kernel; sort: %s; host memory: %s\n", long_threshold,
                            sort.c_str(), pinned ? "pinned" : "pageable");
            if (warm)
                std::printf("warm       : on (second run in this process is reported)\n");
            std::printf("hash table : %zu slots, %zu entries, load %.3f, max probe %d, avg probes hit %.3f / miss %.3f\n",
                        hs.slots, hs.entries, hs.load_factor, hs.max_probe, hs.avg_probe_hit, hs.avg_probe_miss);
            std::printf("bytes      : %zu\n", text.size());
            std::printf("words      : %zu  (short %zu, long %zu)\n", n_words, st.n_short, st.n_long);
            std::printf("tokens     : %zu\n", enc.num_ids());
            std::printf("long rounds: %llu  (a == b: %llu)\n", st.long_rounds, st.long_eq_rounds);
            std::printf("batches    : %zu x %zu words; per-batch GPU time (H2D+kernels+D2H) median %.3f ms, max %.3f ms\n",
                        st.batches, st.batch_words, st.batch_ms_median, st.batch_ms_max);
            std::printf("pretokenize: %.2f ms\n", t_pre);
            std::printf("encode     : %.2f ms\n", t_enc);
            std::printf("total      : %.2f ms  (%.0f tokens/s)\n", total, enc.num_ids() / (total / 1000.0));
            std::printf("stage gpu  : pack %.2f | sort %.2f | h2d %.2f | k_short %.2f | k_long %.2f | scan %.2f | "
                        "compact %.2f | d2h %.2f ms\n",
                        tm.pack, tm.sort, tm.h2d, tm.k_short, tm.k_long, tm.scan, tm.compact, tm.d2h);
            std::printf("setup      : context %.2f | table %.2f | pin %.2f | alloc %.2f ms\n", t_ctx, t_table, tm.pin,
                        tm.alloc);
            std::printf("end-to-end : %.2f ms  (total + pin + alloc; context and table excluded)\n",
                        total + tm.pin + tm.alloc);

            if (!out_path.empty())
            {
                std::ofstream o(out_path, std::ios::binary);
                o.write(reinterpret_cast<const char *>(enc.ids()), enc.num_ids() * sizeof(int32_t));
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

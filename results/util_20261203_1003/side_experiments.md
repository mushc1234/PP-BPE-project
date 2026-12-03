# Side experiments (Task 11, 2026-12-03, after run_util.sh; implementer)

Not part of run_util.sh. Built from temporary copies of the sources in the scratchpad (not committed);
the patches are below so they can be redone. Machine: ws-2080ti-01, train, 8 threads, guided 1024,
--pretok par. These ran right after run_util.sh, with load 2.7-5.8 (mostly these runs themselves), so
the numbers are indicative; each comparison alternates the variants in the same loop.

## A. Why "trace on" was faster than "trace off" (trace.csv: train8 -2.80%, train16 -2.15%)

1. Reversed order (on first, then off), 4 pairs, encode phase1 ms:
   on 4422.80 / off 4598.41, on 4447.28 / off 4636.34, on 4560.66 / off 4633.09, on 4457.04 / off 4605.46
   -> not an order effect.
2. Alignment of the per-thread buffer headers (`std::vector<std::vector<int32_t>> tbuf(threads)`;
   every push_back in the encode loop writes the owning thread's header, 24 bytes each, so 8 headers
   share 3-4 cache lines): printed `tbuf.data() % 64` on test.txt:
   trace off: 0, trace on: 48 (the trace's own allocations shift the heap).
3. Padded headers (one 64-byte line per thread), 3 rounds, encode phase1 ms:
   round 1: orig_off 4618.16  orig_on 4428.68  pad_off 4278.52  pad_on 4260.91
   round 2: orig_off 4584.19  orig_on 4457.19  pad_off 4290.23  pad_on 4341.01
   round 3: orig_off 4563.99  orig_on 4433.17  pad_off 4280.35  pad_on 4317.34
   -> padded: on and off within ~1.5% of each other, and ~7% faster than the current code with the
      trace off. The current code has false sharing on the tbuf headers; how much it costs depends on
      where the heap happens to place the array. The trace itself adds no measurable cost.
   The padded build's output was checked with cmp against bpe_seq (test.txt): identical.
   Patch (src/main_omp.cpp):
     -            std::vector<std::vector<int32_t>> tbuf(threads); // per-thread token buffer
     +            struct alignas(64) PadVec { std::vector<int32_t> v; };
     +            std::vector<PadVec> tbuf(threads); // padded: one cache line per header
     and tbuf[x] -> tbuf[x].v in the three places that use it.

## B. The serial gap after the concat (trace: ~58 ms between pretok_concat and enc_alloc)

Explicitly freeing `parts` (the per-piece Span vectors, ~1.66 GB in total) at the end of
pretokenize_parallel, timed: 62.86 ms, 63.26 ms (2 runs). This is the gap: the destructor runs on the
master thread while the other threads wait.
   Patch (src/pretok_par.cpp, before `if (times) *times = tm; return out;`):
     {
         const double f0 = omp_get_wtime();
         std::vector<std::vector<Span>>().swap(parts);
         std::fprintf(stderr, "free parts: %.2f ms\n", (omp_get_wtime() - f0) * 1000);
     }

// CUDA BPE encoder (REVIEW.md D27-D34). Pre-tokenization stays on the CPU; this class takes the
// Span list and returns exactly the token ids of Tokenizer::encode_word (naive), word by word.
//
// No Thrust / CUB / CCCL / cuCollections: the hash table, reductions and scans are written here.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "bpe.hpp"

struct HashStats
{
    size_t slots = 0, entries = 0;
    double load_factor = 0;
    int max_probe = 0;            // longest distance from home slot among inserted keys
    double avg_probe_hit = 0;     // average slots examined by a successful lookup
    double avg_probe_miss = 0;    // average slots examined by an unsuccessful lookup (uniform home slot)
};

// All times in ms.
struct CudaTimes
{
    double pin = 0;      // cudaHostRegister of the input text (one-off, not in "encode")
    double alloc = 0;    // cudaMalloc / cudaMallocHost of the per-input buffers (not in "encode")
    double pack = 0;     // CPU: Span -> uint32 offsets, long-word list (in "encode")
    double h2d = 0;      // text + offsets (+ order, long list) host -> device (in "encode")
    double k_short = 0;  // kernel: one thread per short word
    double k_long = 0;   // kernel: one block per long word
    double scan = 0;     // kernels: exclusive scan of token counts
    double compact = 0;  // kernel: copy tokens to their final position
    double d2h = 0;      // ids device -> host (pinned) (in "encode")
    double sort = 0;     // CPU counting sort by length (D34; in "encode" when used)
};

// Which merge kernel encodes the words.
//   Hybrid   (default) k_short (thread per word <= threshold) + k_long (block per longer word).
//   BlockBPE every word goes to k_blockbpe: one block per word, BlockBPE's Algorithm 1 as in
//            github.com/venugopalkadamba/gpu-tokenizer (gputok_blockbpe_optimized.cu, Apache-2.0):
//            per round a shared-memory tree argmin over (rank, position), merge the single left-most
//            best pair, shift the rest left by one. Same pack / H2D / scan / compact / D2H as Hybrid,
//            so the comparison isolates the kernel design.
enum class GpuKernel
{
    Hybrid,
    BlockBPE
};

struct CudaStats
{
    size_t n_short = 0, n_long = 0;
    unsigned long long long_rounds = 0;    // merge rounds executed by the block kernel
    unsigned long long long_eq_rounds = 0; // ... of which merged a pair (a, a) sequentially (D30)
    size_t batches = 0, batch_words = 0;
    double batch_ms_median = 0, batch_ms_max = 0; // per-batch H2D + kernels + D2H
};

class CudaEncoder
{
public:
    // Builds the merge hash table on the host and copies it (and the byte table) to the GPU.
    // pinned = false: host buffers are ordinary pageable memory and the text is not registered
    // (A/B for pinned memory; H2D/D2H then go through the driver's staging buffer).
    explicit CudaEncoder(const Tokenizer &tok, bool pinned = true);
    ~CudaEncoder();
    CudaEncoder(const CudaEncoder &) = delete;
    CudaEncoder &operator=(const CudaEncoder &) = delete;

    // GPU lookup of every merge (must be found with the right rank / result) and of as many pairs
    // that are not in the table (must not be found). Returns the number of errors (0 = OK).
    size_t self_test(const Tokenizer &tok);

    // Encode all words. `words` must cover `text` contiguously (true for Tokenizer::pretokenize).
    // long_threshold: words longer than this (bytes, <= 64) go to the block-per-word kernel.
    // sort_by_length: D34, assign short words to threads in order of length (counting sort).
    // batch_words: process the words in consecutive batches of this many words (0 = one batch);
    // every batch does H2D -> kernels -> D2H in turn; device and pinned buffers are allocated once.
    // Result: ids() / num_ids(), valid until the next call.
    void encode(const std::string &text, const Span *words, size_t n_words, int long_threshold,
                bool sort_by_length, size_t batch_words, CudaTimes &times, CudaStats &stats);

    const int32_t *ids() const { return h_ids_; }
    size_t num_ids() const { return n_ids_; }

    HashStats hash_stats;

    // Kernel choice; set before encode(). bbpe_block: threads per block of k_blockbpe (128, 256,
    // 512 or 1024; 512 is the reference repo's BLOCK_SIZE). With BlockBPE, long_threshold and
    // sort_by_length are ignored (every word is "long"); its rounds are reported as long_rounds.
    GpuKernel kernel = GpuKernel::Hybrid;
    int bbpe_block = 512;

private:
    void free_buffers();

    bool pinned_ = true;
    void *d_table_ = nullptr; // Slot[slots]
    unsigned mask_ = 0;

    // per-input buffers (grown on demand)
    unsigned char *d_text_ = nullptr;
    uint32_t *d_off_ = nullptr, *d_count_ = nullptr, *d_order_ = nullptr, *d_long_ = nullptr;
    unsigned long long *d_long_ws_off_ = nullptr, *d_stats_ = nullptr;
    int32_t *d_scratch_ = nullptr, *d_ids_ = nullptr, *d_ws_ = nullptr;
    uint32_t *d_scan_tmp_ = nullptr;
    uint32_t *h_off_ = nullptr, *h_order_ = nullptr;
    int32_t *h_ids_ = nullptr;
    // capacities in elements: device (cap_d*, cap_text_, ...) and pinned host (cap_words_, cap_order_, cap_ids_)
    size_t cap_text_ = 0, cap_scratch_ = 0, cap_dids_ = 0, cap_doff_ = 0, cap_dcount_ = 0, cap_dorder_ = 0;
    size_t cap_long_ = 0, cap_long_ws_ = 0, cap_ws_ = 0, cap_scan_ = 0;
    size_t cap_words_ = 0, cap_order_ = 0, cap_ids_ = 0, n_ids_ = 0;
};

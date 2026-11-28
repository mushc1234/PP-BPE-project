// CUDA BPE encoder. See bpe_cuda.hpp and REVIEW.md D27-D34.
//
// Pipeline for one input (all on the GPU except "pack"):
//   pack     (CPU)  Span list -> uint32 offsets off[0..n] (words are contiguous), list of long words
//   k_short         one thread per word with length <= threshold: naive merge loop in a local array
//   k_long          one block per long word: block min-reduction + block prefix scan per merge round
//   k_blockbpe      (--kernel blockbpe, replaces both) one block per word, BlockBPE Algorithm 1
//   Both kernels write word i's tokens to scratch[off[i] ..] (a word has at most as many tokens as
//   bytes, so the regions never overlap) and its token count to count[i].
//   scan            exclusive scan of count[0..n] -> output position of every word, count[n] = total
//   k_compact       copy each word's tokens from scratch to ids[pos[i] ..]
// The output order therefore never depends on how words are assigned to threads (D31).
#include "bpe_cuda.hpp"

#include <cuda_runtime.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(x)                                                                                  \
    do                                                                                                 \
    {                                                                                                  \
        cudaError_t e_ = (x);                                                                          \
        if (e_ != cudaSuccess)                                                                         \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e_) + " at " +  \
                                     __FILE__ + ":" + std::to_string(__LINE__));                       \
    } while (0)

namespace
{
constexpr unsigned long long EMPTY = ~0ull;
constexpr int SHORT_MAX = 64;    // size of the per-thread token array; max long_threshold
constexpr int LONG_BLOCK = 256;  // threads per block for long words
constexpr int SMEM_WORD = 2048;  // long words up to this length keep their buffers in shared memory
constexpr int SCAN_BLOCK = 256;  // device-wide scan: threads per block
constexpr int SCAN_ITEMS = 8;    // ... items per thread
constexpr int SCAN_TILE = SCAN_BLOCK * SCAN_ITEMS;
constexpr int TABLE_BITS = 17;   // 131072 slots for 50000 merges -> load factor 0.38 (D27)

struct Slot
{
    unsigned long long key;
    int rank;
    int result;
};

__constant__ int c_byte_id[256];
__constant__ unsigned c_mask;
__constant__ int c_max_probe;

__host__ __device__ inline unsigned long long fmix64(unsigned long long k) // MurmurHash3 finalizer
{
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

__host__ __device__ inline unsigned long long pair_key(int a, int b)
{
    return ((unsigned long long)(unsigned)a << 32) | (unsigned)b;
}

// Linear probing; at most max_probe+1 slots are examined (no key is farther from its home slot).
__device__ inline bool lookup(const Slot *__restrict__ T, unsigned long long key, int &rank, int &result)
{
    const unsigned h = unsigned(fmix64(key)) & c_mask;
    for (int p = 0; p <= c_max_probe; p++)
    {
        const unsigned i = (h + p) & c_mask;
        const unsigned long long k = __ldg(&T[i].key);
        if (k == key)
        {
            rank = __ldg(&T[i].rank);
            result = __ldg(&T[i].result);
            return true;
        }
        if (k == EMPTY)
            return false;
    }
    return false;
}

// ------------------------------------------------------------------ block-level primitives
// Minimum of v over the block; every thread gets the result. Uses s_warp[32].
__device__ inline int block_min(int v, int *s_warp)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = (blockDim.x + 31) >> 5;
    for (int d = 16; d > 0; d >>= 1)
        v = min(v, __shfl_down_sync(0xffffffffu, v, d));
    if (lane == 0)
        s_warp[warp] = v;
    __syncthreads();
    if (warp == 0)
    {
        v = lane < nwarps ? s_warp[lane] : INT_MAX;
        for (int d = 16; d > 0; d >>= 1)
            v = min(v, __shfl_down_sync(0xffffffffu, v, d));
        if (lane == 0)
            s_warp[0] = v;
    }
    __syncthreads();
    v = s_warp[0];
    __syncthreads(); // s_warp may be reused right after
    return v;
}

// Exclusive scan of thread-local values over the block; returns this thread's prefix and the total.
template <class T>
__device__ inline T block_exclusive_scan_value(T v, T &total, T *s_warp)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = (blockDim.x + 31) >> 5;
    T inc = v;
    for (int d = 1; d < 32; d <<= 1)
    {
        T y = __shfl_up_sync(0xffffffffu, inc, d);
        if (lane >= d)
            inc += y;
    }
    if (lane == 31)
        s_warp[warp] = inc;
    __syncthreads();
    if (warp == 0)
    {
        T w = lane < nwarps ? s_warp[lane] : T(0);
        T winc = w;
        for (int d = 1; d < 32; d <<= 1)
        {
            T y = __shfl_up_sync(0xffffffffu, winc, d);
            if (lane >= d)
                winc += y;
        }
        if (lane < nwarps)
            s_warp[lane] = winc - w; // exclusive prefix of warp totals
        if (lane == nwarps - 1)
            s_warp[31] = winc; // block total (nwarps <= 31 for blocks <= 992 threads)
    }
    __syncthreads();
    const T prefix = s_warp[warp] + (inc - v);
    total = s_warp[31];
    __syncthreads();
    return prefix;
}

// In-place exclusive scan of a[0..n) (shared or global); a[n] receives the total.
// Each thread scans one contiguous chunk.
__device__ inline void block_exclusive_scan_array(int *a, int n, int *s_warp)
{
    const int chunk = (n + blockDim.x - 1) / blockDim.x;
    const int lo = min(n, int(threadIdx.x) * chunk), hi = min(n, lo + chunk);
    int s = 0;
    for (int k = lo; k < hi; k++)
        s += a[k];
    int total;
    int run = block_exclusive_scan_value<int>(s, total, s_warp);
    for (int k = lo; k < hi; k++)
    {
        const int v = a[k];
        a[k] = run;
        run += v;
    }
    if (threadIdx.x == 0)
        a[n] = total;
    __syncthreads();
}

// ------------------------------------------------------------------ kernels
__global__ void k_self_test(const Slot *__restrict__ T, const unsigned long long *keys, const int *rank,
                            const int *result, int n_hit, int n_miss, unsigned long long *errors)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_hit + n_miss)
        return;
    int r = -1, res = -1;
    const bool found = lookup(T, keys[j], r, res);
    const bool ok = j < n_hit ? (found && r == rank[j] && res == result[j]) : !found;
    if (!ok)
        atomicAdd(errors, 1ull);
}

// One thread per word (D28). Same algorithm as Tokenizer::encode_word.
__global__ void k_short(const unsigned char *__restrict__ text, const uint32_t *__restrict__ off,
                        const uint32_t *__restrict__ order, size_t n_items, uint32_t base, int threshold,
                        const Slot *__restrict__ T, int32_t *__restrict__ scratch, uint32_t *__restrict__ count)
{
    __shared__ int s_byte[256];
    for (int k = threadIdx.x; k < 256; k += blockDim.x)
        s_byte[k] = c_byte_id[k];
    __syncthreads();

    const size_t j = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= n_items)
        return;
    const uint32_t i = order ? order[j] : uint32_t(j);
    const uint32_t o = off[i] - base; // off[] holds offsets in the whole text; text/scratch hold this batch
    const int len = int(off[i + 1] - off[i]);
    if (len > threshold)
        return; // handled by k_long

    int ids[SHORT_MAX];
    int n = len;
    for (int k = 0; k < n; k++)
        ids[k] = s_byte[text[o + k]];

    while (n >= 2)
    {
        int best = INT_MAX, ba = 0, bb = 0, br = 0;
        for (int k = 0; k + 1 < n; k++)
        {
            int r, res;
            if (lookup(T, pair_key(ids[k], ids[k + 1]), r, res) && r < best)
            {
                best = r;
                ba = ids[k];
                bb = ids[k + 1];
                br = res;
            }
        }
        if (best == INT_MAX)
            break;
        int w = 0;
        for (int k = 0; k < n;)
        {
            if (k + 1 < n && ids[k] == ba && ids[k + 1] == bb)
            {
                ids[w++] = br;
                k += 2;
            }
            else
                ids[w++] = ids[k++];
        }
        n = w;
    }
    for (int k = 0; k < n; k++)
        scratch[o + k] = ids[k];
    count[i] = uint32_t(n);
}

// One block per long word (D29, D30). Each round:
//   1. every thread looks up its pairs (stride blockDim) and keeps its lowest rank
//   2. block min-reduction -> best rank; a thread holding it publishes (a, b, result)
//   3. keep[k] = 0 for the right half of every merged occurrence (a != b: all in parallel, they
//      cannot overlap; a == b: thread 0 pairs runs left to right)
//   4. exclusive scan of keep -> new positions; write the merged sequence to the other buffer
__global__ void __launch_bounds__(LONG_BLOCK)
    k_long(const unsigned char *__restrict__ text, const uint32_t *__restrict__ off,
           const uint32_t *__restrict__ long_idx, const unsigned long long *__restrict__ ws_off, uint32_t base,
           int32_t *__restrict__ ws, const Slot *__restrict__ T, int32_t *__restrict__ scratch,
           uint32_t *__restrict__ count, unsigned long long *stats)
{
    __shared__ int s_buf[3 * SMEM_WORD + 1];
    __shared__ int s_warp[32];
    __shared__ int s_a, s_b, s_res;

    const uint32_t i = long_idx[blockIdx.x];
    const uint32_t o = off[i] - base;
    int n = int(off[i + 1] - off[i]);
    int *cur, *nxt, *pos;
    if (n <= SMEM_WORD)
    {
        cur = s_buf;
        nxt = s_buf + SMEM_WORD;
        pos = s_buf + 2 * SMEM_WORD; // SMEM_WORD + 1 entries
    }
    else
    {
        int32_t *w = ws + ws_off[blockIdx.x]; // 3n + 1 ints reserved for this word
        cur = w;
        nxt = w + n;
        pos = w + 2 * n;
    }
    for (int k = threadIdx.x; k < n; k += blockDim.x)
        cur[k] = c_byte_id[text[o + k]];
    __syncthreads();

    unsigned long long rounds = 0, eq_rounds = 0;
    while (n >= 2)
    {
        int best = INT_MAX, ba = 0, bb = 0, br = 0;
        for (int k = threadIdx.x; k + 1 < n; k += blockDim.x)
        {
            int r, res;
            if (lookup(T, pair_key(cur[k], cur[k + 1]), r, res) && r < best)
            {
                best = r;
                ba = cur[k];
                bb = cur[k + 1];
                br = res;
            }
        }
        const int m = block_min(best, s_warp);
        if (m == INT_MAX)
            break; // uniform: every thread sees the same m
        if (best == m) // one rank <-> one pair, so all writers write the same values
        {
            s_a = ba;
            s_b = bb;
            s_res = br;
        }
        __syncthreads();
        const int a = s_a, b = s_b, res = s_res;
        rounds++;

        for (int k = threadIdx.x; k < n; k += blockDim.x)
            pos[k] = 1;
        __syncthreads();
        if (a != b)
        {
            for (int k = threadIdx.x; k + 1 < n; k += blockDim.x)
                if (cur[k] == a && cur[k + 1] == b)
                    pos[k + 1] = 0;
        }
        else
        {
            eq_rounds++;
            if (threadIdx.x == 0)
                for (int k = 0; k + 1 < n;)
                {
                    if (cur[k] == a && cur[k + 1] == a)
                    {
                        pos[k + 1] = 0;
                        k += 2;
                    }
                    else
                        k++;
                }
        }
        __syncthreads();
        block_exclusive_scan_array(pos, n, s_warp); // pos[n] = new length

        // keep[k] = pos[k+1] - pos[k]; k was merged iff k+1 exists and was dropped.
        for (int k = threadIdx.x; k < n; k += blockDim.x)
            if (pos[k + 1] != pos[k])
            {
                const bool merged = k + 1 < n && pos[k + 2] == pos[k + 1];
                nxt[pos[k]] = merged ? res : cur[k];
            }
        const int new_n = pos[n];
        __syncthreads();
        int *t = cur;
        cur = nxt;
        nxt = t;
        n = new_n;
    }
    for (int k = threadIdx.x; k < n; k += blockDim.x)
        scratch[o + k] = cur[k];
    if (threadIdx.x == 0)
    {
        count[i] = uint32_t(n);
        atomicAdd(&stats[0], rounds);
        atomicAdd(&stats[1], eq_rounds);
    }
}

// BlockBPE (--kernel blockbpe): one block of BB threads per word, every word. Ported from
// bpe_merge_kernel_blockbpe in github.com/venugopalkadamba/gpu-tokenizer,
// gputok_blockbpe_optimized.cu (Apache-2.0), which implements Algorithm 1 of BlockBPE
// (arXiv:2507.11941). Kept as in the reference:
//   - each thread looks up a strided subset of pairs and keeps its lowest (rank, position)
//   - shared-memory tree argmin over (rank, position), ties -> left-most position
//   - thread 0 looks the best pair up again for its result token
//   - exactly one merge per round (the left-most occurrence), then a double-buffered shift left by one
// Changed for our pipeline:
//   - input: our pretokenized words (bytes -> ids via c_byte_id) instead of fixed 2048-token chunks
//     of un-pretokenized text, so the output equals bpe_seq --algo naive (D31 checker applies)
//   - hash table: our open-addressing table (lookup()) instead of cuco::static_map
//   - words longer than SMEM_WORD use the global workspace of k_long instead of being skipped
//   - output: scratch / count like k_short and k_long, so scan + compact are shared
// Merging one left-most occurrence per round gives the same ids as merging all occurrences of the
// best pair left to right (what encode_word does): a pair created by the merge has a larger rank.
template <int BB>
__global__ void __launch_bounds__(BB)
    k_blockbpe(const unsigned char *__restrict__ text, const uint32_t *__restrict__ off,
               const uint32_t *__restrict__ word_idx, const unsigned long long *__restrict__ ws_off, uint32_t base,
               int32_t *__restrict__ ws, const Slot *__restrict__ T, int32_t *__restrict__ scratch,
               uint32_t *__restrict__ count, unsigned long long *stats)
{
    __shared__ int s_buf[2 * SMEM_WORD];
    __shared__ int s_rank[BB];
    __shared__ int s_pos[BB];
    __shared__ int s_res;

    const int tid = threadIdx.x;
    const uint32_t i = word_idx[blockIdx.x];
    const uint32_t o = off[i] - base;
    int n = int(off[i + 1] - off[i]);
    int *cur, *nxt;
    if (n <= SMEM_WORD)
    {
        cur = s_buf;
        nxt = s_buf + SMEM_WORD;
    }
    else
    {
        int32_t *w = ws + ws_off[blockIdx.x]; // 3n + 1 ints reserved (same plan as k_long)
        cur = w;
        nxt = w + n;
    }
    for (int k = tid; k < n; k += BB)
        cur[k] = c_byte_id[text[o + k]];
    __syncthreads();

    unsigned long long rounds = 0;
    while (n >= 2)
    {
        // 1. local best (rank, position) over a strided subset of pairs
        int best = INT_MAX, bpos = -1;
        for (int k = tid; k + 1 < n; k += BB)
        {
            int r, res;
            if (lookup(T, pair_key(cur[k], cur[k + 1]), r, res) && r < best)
            {
                best = r;
                bpos = k;
            }
        }
        // 2. block-wide tree argmin, ties -> left-most valid position
        s_rank[tid] = best;
        s_pos[tid] = bpos;
        __syncthreads();
        for (int stride = BB / 2; stride > 0; stride >>= 1)
        {
            if (tid < stride)
            {
                const int r1 = s_rank[tid], p1 = s_pos[tid], r2 = s_rank[tid + stride], p2 = s_pos[tid + stride];
                if (r2 < r1 || (r2 == r1 && p2 >= 0 && (p1 < 0 || p2 < p1)))
                {
                    s_rank[tid] = r2;
                    s_pos[tid] = p2;
                }
            }
            __syncthreads();
        }
        const int best_rank = s_rank[0], best_pos = s_pos[0];
        // 3. no mergeable pair left (uniform: every thread reads the same s_rank[0])
        if (best_pos < 0 || best_rank == INT_MAX)
            break;
        // 4. result token of the best pair
        if (tid == 0)
        {
            int r, res;
            s_res = lookup(T, pair_key(cur[best_pos], cur[best_pos + 1]), r, res) ? res : cur[best_pos];
        }
        __syncthreads();
        // 5. double-buffered shift: best_pos gets the merged token, best_pos + 1 is dropped
        const int res = s_res;
        for (int k = tid; k < n; k += BB)
        {
            if (k == best_pos + 1)
                continue;
            nxt[k <= best_pos ? k : k - 1] = k == best_pos ? res : cur[k];
        }
        __syncthreads(); // nxt complete; everyone done reading cur, s_rank, s_pos, s_res
        int *t = cur;
        cur = nxt;
        nxt = t;
        n--;
        rounds++;
    }
    for (int k = tid; k < n; k += BB)
        scratch[o + k] = cur[k];
    if (tid == 0)
    {
        count[i] = uint32_t(n);
        atomicAdd(&stats[0], rounds);
    }
}

void launch_blockbpe(int bb, unsigned grid, const unsigned char *text, const uint32_t *off, const uint32_t *idx,
                     const unsigned long long *ws_off, uint32_t base, int32_t *ws, const Slot *T, int32_t *scratch,
                     uint32_t *count, unsigned long long *stats)
{
    switch (bb)
    {
    case 128: k_blockbpe<128><<<grid, 128>>>(text, off, idx, ws_off, base, ws, T, scratch, count, stats); break;
    case 256: k_blockbpe<256><<<grid, 256>>>(text, off, idx, ws_off, base, ws, T, scratch, count, stats); break;
    case 512: k_blockbpe<512><<<grid, 512>>>(text, off, idx, ws_off, base, ws, T, scratch, count, stats); break;
    case 1024: k_blockbpe<1024><<<grid, 1024>>>(text, off, idx, ws_off, base, ws, T, scratch, count, stats); break;
    default: throw std::runtime_error("--bbpe-block must be 128, 256, 512 or 1024");
    }
}

// Device-wide exclusive scan, pass 1: scan each tile of SCAN_TILE elements, write tile totals.
__global__ void __launch_bounds__(SCAN_BLOCK) k_scan_tiles(uint32_t *a, size_t n, uint32_t *tile_sums)
{
    __shared__ uint32_t s_warp[32];
    const size_t base = size_t(blockIdx.x) * SCAN_TILE + size_t(threadIdx.x) * SCAN_ITEMS;
    uint32_t v[SCAN_ITEMS], s = 0;
    for (int k = 0; k < SCAN_ITEMS; k++)
    {
        v[k] = base + k < n ? a[base + k] : 0u;
        s += v[k];
    }
    uint32_t total;
    uint32_t run = block_exclusive_scan_value<uint32_t>(s, total, s_warp);
    for (int k = 0; k < SCAN_ITEMS; k++)
        if (base + k < n)
        {
            a[base + k] = run;
            run += v[k];
        }
    if (threadIdx.x == 0)
        tile_sums[blockIdx.x] = total;
}

// Pass 3: add the scanned tile totals.
__global__ void k_scan_add(uint32_t *a, size_t n, const uint32_t *tile_prefix)
{
    const size_t j = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j < n)
        a[j] += tile_prefix[j / SCAN_TILE];
}

// Temporary space (in elements) needed by device_exclusive_scan for n elements.
size_t scan_temp_size(size_t n)
{
    const size_t tiles = (n + SCAN_TILE - 1) / SCAN_TILE;
    return tiles + (tiles > 1 ? scan_temp_size(tiles) : 0);
}

// d_tmp: scan_temp_size(n) elements, allocated once by the caller.
void device_exclusive_scan(uint32_t *d_a, size_t n, uint32_t *d_tmp)
{
    const size_t tiles = (n + SCAN_TILE - 1) / SCAN_TILE;
    uint32_t *d_sums = d_tmp;
    k_scan_tiles<<<unsigned(tiles), SCAN_BLOCK>>>(d_a, n, d_sums);
    CUDA_CHECK(cudaGetLastError());
    if (tiles > 1)
    {
        device_exclusive_scan(d_sums, tiles, d_tmp + tiles); // recursive: 104M words -> 50.8K tiles -> 25 -> 1
        k_scan_add<<<unsigned((n + 255) / 256), 256>>>(d_a, n, d_sums);
        CUDA_CHECK(cudaGetLastError());
    }
}

__global__ void k_compact(const uint32_t *__restrict__ off, const uint32_t *__restrict__ pos, size_t n_words,
                          uint32_t base, const int32_t *__restrict__ scratch, int32_t *__restrict__ ids)
{
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_words)
        return;
    const uint32_t o = off[i] - base, p = pos[i], c = pos[i + 1] - p;
    for (uint32_t k = 0; k < c; k++)
        ids[p + k] = scratch[o + k];
}

double ms_between(cudaEvent_t a, cudaEvent_t b)
{
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    return ms;
}

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

template <class T>
void grow_device(T *&p, size_t &cap, size_t need)
{
    if (need <= cap)
        return;
    if (p)
        CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaMalloc(&p, need * sizeof(T)));
    cap = need;
}
// Host buffers: pinned (cudaMallocHost) or pageable (malloc), chosen per encoder (--pageable, Task 6).
template <class T>
void host_alloc(T *&p, size_t n, bool pinned)
{
    if (pinned)
        CUDA_CHECK(cudaMallocHost(&p, n * sizeof(T)));
    else
    {
        p = static_cast<T *>(std::malloc(n * sizeof(T)));
        if (!p)
            throw std::runtime_error("out of host memory");
    }
}
template <class T>
void host_free(T *&p, bool pinned)
{
    if (p)
    {
        if (pinned)
            cudaFreeHost(p);
        else
            std::free(p);
    }
    p = nullptr;
}
} // namespace

// ------------------------------------------------------------------ host side
CudaEncoder::CudaEncoder(const Tokenizer &tok, bool pinned) : pinned_(pinned)
{
    const auto &merges = tok.merge_table();
    const size_t slots = size_t(1) << TABLE_BITS;
    if (merges.size() * 2 > slots)
        throw std::runtime_error("merge table too large for the GPU hash table");
    mask_ = unsigned(slots - 1);
    std::vector<Slot> table(slots, Slot{EMPTY, 0, 0});
    int max_probe = 0;
    double sum_hit = 0;
    for (const auto &kv : merges)
    {
        unsigned h = unsigned(fmix64(kv.first)) & mask_;
        int p = 0;
        while (table[(h + p) & mask_].key != EMPTY)
            p++;
        table[(h + p) & mask_] = Slot{kv.first, kv.second.rank, kv.second.result};
        max_probe = std::max(max_probe, p);
        sum_hit += p + 1;
    }
    // Unsuccessful lookup from home slot s examines slots until the first empty one (inclusive),
    // capped at max_probe + 1 by the lookup loop.
    double sum_miss = 0;
    for (size_t s = 0; s < slots; s++)
    {
        int p = 0;
        while (p <= max_probe && table[(s + p) & mask_].key != EMPTY)
            p++;
        sum_miss += std::min(p + 1, max_probe + 1);
    }
    hash_stats.slots = slots;
    hash_stats.entries = merges.size();
    hash_stats.load_factor = double(merges.size()) / slots;
    hash_stats.max_probe = max_probe;
    hash_stats.avg_probe_hit = sum_hit / merges.size();
    hash_stats.avg_probe_miss = sum_miss / slots;

    CUDA_CHECK(cudaMalloc(&d_table_, slots * sizeof(Slot)));
    CUDA_CHECK(cudaMemcpy(d_table_, table.data(), slots * sizeof(Slot), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpyToSymbol(c_byte_id, tok.byte_ids(), 256 * sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_mask, &mask_, sizeof(unsigned)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_max_probe, &max_probe, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_stats_, 2 * sizeof(unsigned long long)));
}

CudaEncoder::~CudaEncoder()
{
    free_buffers();
    cudaFree(d_table_);
    cudaFree(d_stats_);
}

void CudaEncoder::free_buffers()
{
    cudaFree(d_text_);
    cudaFree(d_off_);
    cudaFree(d_count_);
    cudaFree(d_order_);
    cudaFree(d_long_);
    cudaFree(d_long_ws_off_);
    cudaFree(d_scratch_);
    cudaFree(d_ids_);
    cudaFree(d_ws_);
    cudaFree(d_scan_tmp_);
    host_free(h_off_, pinned_);
    host_free(h_order_, pinned_);
    host_free(h_ids_, pinned_);
}

size_t CudaEncoder::self_test(const Tokenizer &tok)
{
    const auto &merges = tok.merge_table();
    std::vector<unsigned long long> keys;
    std::vector<int> rank, result;
    for (const auto &kv : merges)
    {
        keys.push_back(kv.first);
        rank.push_back(kv.second.rank);
        result.push_back(kv.second.result);
    }
    const int n_hit = int(keys.size());
    // Misses: pairs (a, b) over all byte tokens and the first merged tokens that are not merges.
    int n_miss = 0;
    for (int a = 0; a < 512 && n_miss < n_hit; a++)
        for (int b = 0; b < 512 && n_miss < n_hit; b++)
            if (!merges.count(pair_key(a, b)))
            {
                keys.push_back(pair_key(a, b));
                n_miss++;
            }
    const size_t n = keys.size();
    unsigned long long *d_keys, *d_err;
    int *d_rank, *d_res;
    CUDA_CHECK(cudaMalloc(&d_keys, n * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_rank, n_hit * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_res, n_hit * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_err, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemcpy(d_keys, keys.data(), n * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rank, rank.data(), n_hit * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_res, result.data(), n_hit * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_err, 0, sizeof(unsigned long long)));
    k_self_test<<<unsigned((n + 255) / 256), 256>>>(static_cast<const Slot *>(d_table_), d_keys, d_rank, d_res,
                                                    n_hit, n_miss, d_err);
    CUDA_CHECK(cudaGetLastError());
    unsigned long long errors = 0;
    CUDA_CHECK(cudaMemcpy(&errors, d_err, sizeof(errors), cudaMemcpyDeviceToHost));
    cudaFree(d_keys);
    cudaFree(d_rank);
    cudaFree(d_res);
    cudaFree(d_err);
    std::printf("selftest   : %d hits + %d misses looked up on the GPU, %llu errors\n", n_hit, n_miss, errors);
    return errors;
}


void CudaEncoder::encode(const std::string &text, const Span *words, size_t n_words, int long_threshold,
                         bool sort_by_length, size_t batch_words, CudaTimes &tm, CudaStats &st)
{
    const bool bbpe = kernel == GpuKernel::BlockBPE;
    if (bbpe)
    {
        if (bbpe_block != 128 && bbpe_block != 256 && bbpe_block != 512 && bbpe_block != 1024)
            throw std::runtime_error("bbpe_block must be 128, 256, 512 or 1024");
        long_threshold = 0; // every word goes to k_blockbpe
        sort_by_length = false;
    }
    else if (long_threshold < 1 || long_threshold > SHORT_MAX)
        throw std::runtime_error("long_threshold must be in [1, 64]");
    if (text.size() >= (size_t(1) << 32) || n_words >= (size_t(1) << 32))
        throw std::runtime_error("input too large for 32-bit offsets");
    if (batch_words == 0 || batch_words > n_words)
        batch_words = std::max<size_t>(n_words, 1);
    const bool batched = batch_words < n_words;
    if (sort_by_length && batched)
        throw std::runtime_error("--sort length is only implemented for a single batch");
    tm = CudaTimes{};
    st = CudaStats{};
    const size_t n_bytes = text.size();

    // ---- one-off: pin the text (not part of "encode") ----
    auto t0 = Clock::now();
    if (pinned_)
        CUDA_CHECK(cudaHostRegister(const_cast<char *>(text.data()), std::max<size_t>(n_bytes, 1), cudaHostRegisterDefault));
    tm.pin = ms_since(t0);

    // ---- one-off: pinned host offsets (+ order) for the whole input ----
    t0 = Clock::now();
    if (n_words + 1 > cap_words_)
    {
        host_free(h_off_, pinned_);
        host_free(h_order_, pinned_);
        host_alloc(h_off_, n_words + 1, pinned_);
        cap_words_ = n_words + 1;
        cap_order_ = 0;
    }
    if (sort_by_length && cap_order_ < n_words + 1)
    {
        host_free(h_order_, pinned_);
        host_alloc(h_order_, n_words + 1, pinned_);
        cap_order_ = n_words + 1;
    }
    tm.alloc = ms_since(t0);

    // ---- pack (CPU): offsets, contiguity check, long words; one parallel pass ----
    t0 = Clock::now();
    bool contiguous = true;
    const int PT = omp_get_max_threads();
    std::vector<std::vector<uint32_t>> long_part(PT);
#pragma omp parallel num_threads(PT) reduction(&& : contiguous)
    {
        const int t = omp_get_thread_num();
        const size_t lo = n_words * t / PT, hi = n_words * (t + 1) / PT;
        for (size_t i = lo; i < hi; i++)
        {
            h_off_[i] = uint32_t(words[i].offset);
            const size_t next = i + 1 < n_words ? words[i + 1].offset : n_bytes;
            contiguous = contiguous && (words[i].offset + words[i].length == next);
            if (words[i].length > size_t(long_threshold))
                long_part[t].push_back(uint32_t(i));
        }
    }
    h_off_[n_words] = uint32_t(n_bytes);
    if (n_words && words[0].offset != 0)
        contiguous = false;
    if (!contiguous)
        throw std::runtime_error("words do not cover the text contiguously");
    std::vector<uint32_t> long_idx; // global word indices, increasing
    for (const auto &part : long_part)
        long_idx.insert(long_idx.end(), part.begin(), part.end());
    st.n_long = long_idx.size();
    st.n_short = n_words - st.n_long;
    tm.pack = ms_since(t0);

    // ---- D34: counting sort of the word indices by length (single batch only) ----
    if (sort_by_length)
    {
        t0 = Clock::now();
        const int B = SHORT_MAX + 2; // bucket = min(len, threshold+1); long words sort last
        std::vector<size_t> hist(size_t(PT) * B, 0);
#pragma omp parallel num_threads(PT)
        {
            const int t = omp_get_thread_num();
            const size_t lo = n_words * t / PT, hi = n_words * (t + 1) / PT;
            size_t *h = &hist[size_t(t) * B];
            for (size_t i = lo; i < hi; i++)
                h[std::min<size_t>(words[i].length, long_threshold + 1)]++;
#pragma omp barrier
#pragma omp single
            {
                size_t run = 0;
                for (int b = 0; b < B; b++)
                    for (int u = 0; u < PT; u++)
                    {
                        const size_t c = hist[size_t(u) * B + b];
                        hist[size_t(u) * B + b] = run;
                        run += c;
                    }
            }
            for (size_t i = lo; i < hi; i++)
                h_order_[h[std::min<size_t>(words[i].length, long_threshold + 1)]++] = uint32_t(i);
        }
        tm.sort = ms_since(t0);
    }

    // ---- batch plan: sizes of the largest batch, so every device buffer is allocated once ----
    const size_t n_batches = (n_words + batch_words - 1) / batch_words;
    size_t max_bytes = 1, max_long = 1, max_ws = 1;
    {
        size_t li = 0;
        for (size_t b = 0; b < n_batches; b++)
        {
            const size_t w0 = b * batch_words, w1 = std::min(n_words, w0 + batch_words);
            max_bytes = std::max<size_t>(max_bytes, h_off_[w1] - h_off_[w0]);
            size_t nl = 0, ws = 0;
            for (; li < long_idx.size() && long_idx[li] < w1; li++, nl++)
                if (words[long_idx[li]].length > size_t(SMEM_WORD))
                    ws += 3 * words[long_idx[li]].length + 1;
            max_long = std::max(max_long, nl);
            max_ws = std::max(max_ws, ws);
        }
    }

    t0 = Clock::now();
    const size_t bw1 = batch_words + 1;
    grow_device(d_text_, cap_text_, max_bytes + 1);
    grow_device(d_scratch_, cap_scratch_, max_bytes + 1);
    grow_device(d_ids_, cap_dids_, max_bytes + 1); // a word has at most as many tokens as bytes
    grow_device(d_off_, cap_doff_, bw1);
    grow_device(d_count_, cap_dcount_, bw1);
    if (sort_by_length)
        grow_device(d_order_, cap_dorder_, bw1);
    grow_device(d_long_, cap_long_, max_long);
    grow_device(d_long_ws_off_, cap_long_ws_, max_long);
    grow_device(d_ws_, cap_ws_, max_ws);
    grow_device(d_scan_tmp_, cap_scan_, scan_temp_size(bw1) + 1);
    if (batched && cap_ids_ < n_bytes + 1) // unknown total: upper bound = bytes
    {
        host_free(h_ids_, pinned_);
        host_alloc(h_ids_, n_bytes + 1, pinned_);
        cap_ids_ = n_bytes + 1;
    }
    tm.alloc += ms_since(t0);

    cudaEvent_t e[8];
    for (auto &x : e)
        CUDA_CHECK(cudaEventCreate(&x));
    CUDA_CHECK(cudaMemset(d_stats_, 0, 2 * sizeof(unsigned long long)));
    const Slot *T = static_cast<const Slot *>(d_table_);
    std::vector<uint32_t> blong;
    std::vector<unsigned long long> bws;
    std::vector<double> latency;
    size_t out_pos = 0, li = 0;

    for (size_t b = 0; b < n_batches; b++)
    {
        const size_t w0 = b * batch_words, w1 = std::min(n_words, w0 + batch_words), nb = w1 - w0;
        const uint32_t base = h_off_[w0];
        const size_t bytes = h_off_[w1] - base;
        blong.clear();
        bws.clear();
        size_t ws = 0;
        for (; li < long_idx.size() && long_idx[li] < w1; li++)
        {
            blong.push_back(uint32_t(long_idx[li] - w0));
            bws.push_back(ws);
            if (words[long_idx[li]].length > size_t(SMEM_WORD))
                ws += 3 * words[long_idx[li]].length + 1;
        }

        // H2D
        CUDA_CHECK(cudaEventRecord(e[0]));
        CUDA_CHECK(cudaMemcpyAsync(d_text_, text.data() + base, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpyAsync(d_off_, h_off_ + w0, (nb + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice));
        if (sort_by_length)
            CUDA_CHECK(cudaMemcpyAsync(d_order_, h_order_, nb * sizeof(uint32_t), cudaMemcpyHostToDevice));
        if (!blong.empty())
        {
            CUDA_CHECK(cudaMemcpyAsync(d_long_, blong.data(), blong.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpyAsync(d_long_ws_off_, bws.data(), bws.size() * sizeof(unsigned long long),
                                       cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMemsetAsync(d_count_ + nb, 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaEventRecord(e[1]));

        // kernels
        if (bbpe) // no k_short: words of length 0 (if any) still need count = 0; timed in the k_short slot
            CUDA_CHECK(cudaMemsetAsync(d_count_, 0, nb * sizeof(uint32_t)));
        else
            k_short<<<unsigned((nb + 255) / 256), 256>>>(reinterpret_cast<const unsigned char *>(d_text_), d_off_,
                                                     sort_by_length ? d_order_ : nullptr, nb, base, long_threshold, T,
                                                     d_scratch_, d_count_);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(e[2]));
        if (bbpe && !blong.empty())
            launch_blockbpe(bbpe_block, unsigned(blong.size()), reinterpret_cast<const unsigned char *>(d_text_), d_off_,
                            d_long_, d_long_ws_off_, base, d_ws_, T, d_scratch_, d_count_, d_stats_);
        else if (!blong.empty())
            k_long<<<unsigned(blong.size()), LONG_BLOCK>>>(reinterpret_cast<const unsigned char *>(d_text_), d_off_,
                                                           d_long_, d_long_ws_off_, base, d_ws_, T, d_scratch_,
                                                           d_count_, d_stats_);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(e[3]));
        device_exclusive_scan(d_count_, nb + 1, d_scan_tmp_);
        CUDA_CHECK(cudaEventRecord(e[4]));

        uint32_t total = 0;
        CUDA_CHECK(cudaMemcpy(&total, d_count_ + nb, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (!batched && cap_ids_ < size_t(total) + 1) // single batch: exact size, known now
        {
            auto ta = Clock::now();
            host_free(h_ids_, pinned_);
            host_alloc(h_ids_, size_t(total) + 1, pinned_);
            cap_ids_ = size_t(total) + 1;
            tm.alloc += ms_since(ta);
        }
        CUDA_CHECK(cudaEventRecord(e[5]));
        k_compact<<<unsigned((nb + 255) / 256), 256>>>(d_off_, d_count_, nb, base, d_scratch_, d_ids_);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(e[6]));
        CUDA_CHECK(cudaMemcpyAsync(h_ids_ + out_pos, d_ids_, size_t(total) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(e[7]));
        CUDA_CHECK(cudaEventSynchronize(e[7]));

        const double h2d = ms_between(e[0], e[1]), ks = ms_between(e[1], e[2]), kl = ms_between(e[2], e[3]),
                     sc = ms_between(e[3], e[4]), cp = ms_between(e[5], e[6]), d2h = ms_between(e[6], e[7]);
        tm.h2d += h2d;
        tm.k_short += ks;
        tm.k_long += kl;
        tm.scan += sc;
        tm.compact += cp;
        tm.d2h += d2h;
        latency.push_back(h2d + ks + kl + sc + cp + d2h);
        out_pos += total;
    }
    n_ids_ = out_pos;

    unsigned long long s[2];
    CUDA_CHECK(cudaMemcpy(s, d_stats_, sizeof(s), cudaMemcpyDeviceToHost));
    st.long_rounds = s[0];
    st.long_eq_rounds = s[1];
    st.batches = n_batches;
    st.batch_words = batch_words;
    std::sort(latency.begin(), latency.end());
    st.batch_ms_median = latency.empty() ? 0 : latency[latency.size() / 2];
    st.batch_ms_max = latency.empty() ? 0 : latency.back();
    for (auto &x : e)
        cudaEventDestroy(x);
    if (pinned_)
        CUDA_CHECK(cudaHostUnregister(const_cast<char *>(text.data())));
}

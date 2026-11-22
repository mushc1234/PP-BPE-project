// Tokenizer methods used only by the OpenMP version (kept out of bpe.cpp so bpe_seq is unchanged).
#include <climits>

#include "bpe.hpp"

// Same algorithm as Tokenizer::encode_word (src/bpe.cpp); the only difference is that the working
// array is the caller's `scratch` instead of a fresh std::vector per word. resize() never shrinks
// the capacity, so after the longest word seen so far there are no more allocations.
void Tokenizer::encode_word_scratch(const char *data, size_t len, std::vector<int32_t> &scratch,
                                    std::vector<int32_t> &out) const
{
    std::vector<int32_t> &ids = scratch;
    ids.resize(len);
    for (size_t i = 0; i < len; i++)
        ids[i] = byte_to_id_[(unsigned char)data[i]];
    size_t n = len;

    while (n >= 2)
    {
        // Lowest-rank adjacent pair (rescan the whole word every round).
        int32_t best_rank = INT_MAX, best_a = 0, best_b = 0, best_result = 0;
        for (size_t i = 0; i + 1 < n; i++)
        {
            auto it = merges_.find(pair_key(ids[i], ids[i + 1]));
            if (it != merges_.end() && it->second.rank < best_rank)
            {
                best_rank = it->second.rank;
                best_a = ids[i];
                best_b = ids[i + 1];
                best_result = it->second.result;
            }
        }
        if (best_rank == INT_MAX)
            break;

        // Merge every non-overlapping occurrence, left to right, in place.
        size_t w = 0;
        for (size_t i = 0; i < n;)
        {
            if (i + 1 < n && ids[i] == best_a && ids[i + 1] == best_b)
            {
                ids[w++] = best_result;
                i += 2;
            }
            else
                ids[w++] = ids[i++];
        }
        n = w;
    }
    out.insert(out.end(), ids.begin(), ids.begin() + n);
}

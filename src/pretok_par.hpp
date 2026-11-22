// Parallel pre-tokenization: cut the text at "safe" positions, pre-tokenize each piece
// independently (in parallel), then concatenate the spans.
//
// Correctness requirement: pretokenize_parallel(text, n) must return EXACTLY the same Span
// sequence (offset and length) as Tokenizer::pretokenize(text). Checked by bin/test_pretok_split.
#pragma once

#include <string>
#include <vector>

#include "bpe.hpp"
#include "default_init.hpp"

// True if cutting the text at byte position b (0 < b < text.size()) cannot change the result:
//   pretokenize(text) == pretokenize(text[0, b)) ++ (pretokenize(text[b, end)) shifted by b)
bool is_safe_cut(const std::string &text, size_t b);

// Wall-clock time of each stage of pretokenize_parallel (for profiling; REVIEW.md D24).
// copy_ms / scan_ms are the slowest piece's substr copy and pretokenize time.
struct PretokTimes
{
    double cut_ms = 0, copy_ms = 0, scan_ms = 0, parallel_ms = 0, alloc_ms = 0, concat_ms = 0;
};

// Pre-tokenize `text` using up to `nchunks` pieces in parallel.
// If `cuts_out` is not null, the cut positions actually used are written to it (for testing).
// If `times` is not null, the stage times are written to it.
// Returns a SpanVec (std::vector<Span> without zero-fill). With one piece it copies the result
// of Tokenizer::pretokenize, so callers with one thread should call that directly.
SpanVec pretokenize_parallel(const std::string &text, int nchunks,
                                       std::vector<size_t> *cuts_out = nullptr,
                                       PretokTimes *times = nullptr);

// Parallel pre-tokenization: cut the text at "safe" positions, pre-tokenize each piece
// independently (in parallel), then concatenate the spans.
//
// Correctness requirement: pretokenize_parallel(text, n) must return EXACTLY the same Span
// sequence (offset and length) as Tokenizer::pretokenize(text). Checked by bin/test_pretok_split.
#pragma once

#include <string>
#include <vector>

#include "bpe.hpp"

// True if cutting the text at byte position b (0 < b < text.size()) cannot change the result:
//   pretokenize(text) == pretokenize(text[0, b)) ++ (pretokenize(text[b, end)) shifted by b)
bool is_safe_cut(const std::string &text, size_t b);

// Pre-tokenize `text` using up to `nchunks` pieces in parallel.
// If `cuts_out` is not null, the cut positions actually used are written to it (for testing).
std::vector<Span> pretokenize_parallel(const std::string &text, int nchunks,
                                       std::vector<size_t> *cuts_out = nullptr);

// Parallel pre-tokenization: cut the text at safe positions, pre-tokenize the pieces in
// parallel, shift each piece's offsets by its start, and concatenate.
#include "pretok_par.hpp"
#include "thread_trace.hpp"

#include <omp.h>

#include <algorithm>

// Whitespace as the pre-tokenizer (src/bpe.cpp is_space) defines it, ASCII part only.
static inline bool ascii_space(unsigned char c)
{
    return (c >= 9 && c <= 13) || c == 32;
}

// b is safe if text[b-1] is an ASCII non-whitespace byte and text[b] is ASCII whitespace
// (REVIEW.md D6):
//  * The token containing text[b-1] is not a whitespace token, and every non-whitespace rule
//    ('s.., ?\p{L}+, ?\p{N}+, ?[^\s\p{L}\p{N}]+) stops at whitespace, so it ends at b-1 in the
//    whole text and also when the text ends at b. A lookahead (?!\S) of an earlier whitespace
//    token cannot reach b because text[b-1] is not whitespace.
//  * The next token starts at b, and the regex at b only looks at text[b..], which is the same
//    in both cases. A leading " ?" belongs to the token that starts at b in both cases.
//  * Requiring text[b-1] < 0x80 means b-1 is a whole character, not a UTF-8 continuation byte.
//    Restricting text[b] to ASCII whitespace is a subset of D6 (fewer cuts, still safe); WikiText
//    has plenty of " " after an ASCII character.
bool is_safe_cut(const std::string &text, size_t b)
{
    if (b == 0 || b >= text.size())
        return false;
    const unsigned char prev = text[b - 1], cur = text[b];
    return prev < 0x80 && !ascii_space(prev) && ascii_space(cur);
}

SpanVec pretokenize_parallel(const std::string &text, int nchunks, std::vector<size_t> *cuts_out,
                                       PretokTimes *times)
{
    PretokTimes tm;
    double t0 = omp_get_wtime();
    const size_t n = text.size();
    nchunks = std::max(1, nchunks);

    // 1. Cut points: for each ideal position k*n/P, the first safe position at or after it.
    //    Sequential but cheap: WikiText has a safe position every few bytes.
    std::vector<size_t> bounds{0};
    for (int k = 1; k < nchunks; k++)
    {
        size_t b = std::max(n * k / nchunks, bounds.back() + 1);
        while (b < n && !is_safe_cut(text, b))
            b++;
        if (b >= n)
            break;
        bounds.push_back(b);
    }
    bounds.push_back(n);
    const int P = int(bounds.size()) - 1;
    if (cuts_out)
        cuts_out->assign(bounds.begin() + 1, bounds.end() - 1);
    tm.cut_ms = (omp_get_wtime() - t0) * 1000;
    ThreadTrace *const tr = g_trace; // Task 11: null unless bpe_omp --thread-trace
    if (tr)
        tr->serial(TS_PRETOK_CUT, t0, omp_get_wtime());
    if (P == 1)
    {
        t0 = omp_get_wtime();
        const auto v = Tokenizer::pretokenize(text);
        SpanVec r(v.begin(), v.end());
        tm.scan_ms = tm.parallel_ms = (omp_get_wtime() - t0) * 1000;
        if (tr)
            tr->serial(TS_PRETOK_SEQ, t0, omp_get_wtime());
        if (times)
            *times = tm;
        return r;
    }

    // 2. Pre-tokenize each piece independently. pretokenize() takes a std::string, so each piece
    //    is copied once (counted in the pretokenize time).
    std::vector<std::vector<Span>> parts(P);
    std::vector<double> copy_ms(P), scan_ms(P);
    t0 = omp_get_wtime();
#pragma omp parallel for schedule(static, 1) num_threads(P)
    for (int p = 0; p < P; p++)
    {
        const size_t lo = bounds[p];
        double a = omp_get_wtime();
        const std::string piece = text.substr(lo, bounds[p + 1] - lo);
        double b = omp_get_wtime();
        parts[p] = Tokenizer::pretokenize(piece);
        for (Span &s : parts[p])
            s.offset += lo; // 3. back to positions in the whole text
        const double c = omp_get_wtime();
        copy_ms[p] = (b - a) * 1000;
        scan_ms[p] = (c - b) * 1000;
        if (tr)
            tr->busy(TS_PRETOK_PIECES, a, c);
    }
    tm.parallel_ms = (omp_get_wtime() - t0) * 1000;
    if (tr)
        tr->wall(TS_PRETOK_PIECES, t0, omp_get_wtime());
    tm.copy_ms = *std::max_element(copy_ms.begin(), copy_ms.end());
    tm.scan_ms = *std::max_element(scan_ms.begin(), scan_ms.end());

    // 4. Concatenate in order: positions from a prefix sum of the part sizes, then parallel copy.
    std::vector<size_t> start(P + 1, 0);
    for (int p = 0; p < P; p++)
        start[p + 1] = start[p] + parts[p].size();
    t0 = omp_get_wtime();
    SpanVec out(start[P]); // not zero-filled; first touched by the parallel copy below
    tm.alloc_ms = (omp_get_wtime() - t0) * 1000;
    if (tr)
        tr->serial(TS_PRETOK_ALLOC, t0, omp_get_wtime());
    t0 = omp_get_wtime();
#pragma omp parallel for schedule(static, 1) num_threads(P)
    for (int p = 0; p < P; p++)
    {
        const double a = tr ? omp_get_wtime() : 0;
        std::copy(parts[p].begin(), parts[p].end(), out.begin() + start[p]);
        if (tr)
            tr->busy(TS_PRETOK_CONCAT, a, omp_get_wtime());
    }
    tm.concat_ms = (omp_get_wtime() - t0) * 1000;
    if (tr)
        tr->wall(TS_PRETOK_CONCAT, t0, omp_get_wtime());
    if (times)
        *times = tm;
    return out;
}

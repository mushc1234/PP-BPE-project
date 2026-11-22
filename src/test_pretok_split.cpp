// Correctness check for parallel pre-tokenization (src/pretok_par.cpp).
//
// Usage: test_pretok_split [file ...]
//   1. Unit tests on small strings: for EVERY position b where is_safe_cut(text, b) is true,
//      pretokenize(left) ++ pretokenize(right)+b must equal pretokenize(text).
//      Includes the counterexamples from REVIEW.md 5.2 #5 / teach 4.5.
//   2. For each file: up to 500 safe cuts (evenly sampled from the first 1 MB) are checked the
//      same way, then pretokenize_parallel(text, P) for P in {2, 4, 8, 16} must equal the
//      sequential Span sequence (offset and length).
// Exit code 0 = all checks passed.
//
// Note: is_safe_cut returning false everywhere passes every check trivially. The "safe cuts" and
// "cuts used" counts printed below show whether the parallel version actually splits anything.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "bpe.hpp"
#include "pretok_par.hpp"

static bool same_spans(const std::vector<Span> &a, const std::vector<Span> &b, size_t *first_diff)
{
    size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; i++)
        if (a[i].offset != b[i].offset || a[i].length != b[i].length)
        {
            *first_diff = i;
            return false;
        }
    *first_diff = n;
    return a.size() == b.size();
}

// Pre-tokenize text[0,b) and text[b,end) separately and concatenate (right side shifted by b).
static std::vector<Span> split_at(const std::string &text, size_t b)
{
    std::vector<Span> out = Tokenizer::pretokenize(text.substr(0, b));
    for (Span s : Tokenizer::pretokenize(text.substr(b)))
    {
        s.offset += b;
        out.push_back(s);
    }
    return out;
}

static std::string show(const std::string &s)
{
    std::string r;
    for (unsigned char c : s)
    {
        if (c == '\n') r += "\\n";
        else if (c == '\t') r += "\\t";
        else if (c == '\r') r += "\\r";
        else if (c == ' ') r += "_";
        else r += char(c);
    }
    return r;
}

static void print_spans(const char *label, const std::string &text, const std::vector<Span> &v)
{
    std::printf("      %-6s", label);
    for (const Span &s : v)
        std::printf("[%s]", show(text.substr(s.offset, s.length)).c_str());
    std::printf("\n");
}

static int g_fail = 0;

// Check every safe cut of a small string.
static void check_small(const std::string &text)
{
    const auto whole = Tokenizer::pretokenize(text);
    int safe = 0, bad = 0;
    for (size_t b = 1; b < text.size(); b++)
    {
        if (!is_safe_cut(text, b))
            continue;
        safe++;
        auto parts = split_at(text, b);
        size_t d;
        if (!same_spans(whole, parts, &d))
        {
            if (bad == 0)
            {
                std::printf("  FAIL \"%s\": is_safe_cut is true at b=%zu but the result differs\n",
                            show(text).c_str(), b);
                print_spans("whole", text, whole);
                print_spans("split", text, parts);
            }
            bad++;
        }
    }
    if (bad)
        g_fail++;
    else
        std::printf("  ok   \"%s\"  (%d safe cuts)\n", show(text).c_str(), safe);
}

static void check_file(const std::string &path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f)
    {
        std::printf("FAIL cannot open %s\n", path.c_str());
        g_fail++;
        return;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    std::printf("\n== %s (%zu bytes)\n", path.c_str(), text.size());

    // (a) single cuts on a prefix
    const std::string prefix = text.substr(0, std::min<size_t>(text.size(), 1 << 20));
    std::vector<size_t> safe;
    for (size_t b = 1; b < prefix.size(); b++)
        if (is_safe_cut(prefix, b))
            safe.push_back(b);
    std::printf("  safe cuts in first %zu bytes: %zu\n", prefix.size(), safe.size());
    if (!safe.empty())
    {
        const auto whole = Tokenizer::pretokenize(prefix);
        size_t step = std::max<size_t>(1, safe.size() / 500), checked = 0, bad = 0;
        for (size_t i = 0; i < safe.size(); i += step, checked++)
        {
            size_t d;
            if (!same_spans(whole, split_at(prefix, safe[i]), &d))
            {
                if (bad == 0)
                    std::printf("  FAIL single cut at b=%zu: first differing span #%zu, context \"%s\"\n",
                                safe[i], d,
                                show(prefix.substr(safe[i] >= 20 ? safe[i] - 20 : 0, 40)).c_str());
                bad++;
            }
        }
        std::printf("  single-cut check: %zu checked, %zu failed\n", checked, bad);
        if (bad)
            g_fail++;
    }

    // (b) whole-file parallel pretokenize
    const auto ref = Tokenizer::pretokenize(text);
    size_t total_cuts = 0;
    for (int P : {2, 4, 8, 16})
    {
        std::vector<size_t> cuts;
        const auto par = pretokenize_parallel(text, P, &cuts);
        total_cuts += cuts.size();
        size_t d;
        bool ok = same_spans(ref, par, &d);
        std::printf("  P=%-2d cuts used %-3zu spans %zu vs %zu  %s\n", P, cuts.size(), par.size(), ref.size(),
                    ok ? "ok" : "FAIL");
        if (!ok)
        {
            std::printf("       first differing span #%zu\n", d);
            g_fail++;
        }
    }
    if (total_cuts == 0)
        std::printf("  NOTE: pretokenize_parallel did not cut anything (still the sequential fallback, or\n"
                    "        is_safe_cut found no cut) -- \"ok\" above does NOT mean it runs in parallel\n");
}

int main(int argc, char **argv)
{
    std::printf("== unit tests (every safe cut of each string)\n");
    const std::vector<std::string> cases = {
        // REVIEW.md 5.2 #5 / teach 4.5: cutting right before "Sen"
        "ab=\nSen",     // whole == split
        "ab  \nSen",    // whole != split
        "ab=\n \nSen",  // whole != split
        // other edge cases
        "Hello world, it's 2026!\n",
        " = Valkyria Chronicles III = \n \n Senjō no Valkyria 3 : Unrecorded Chronicles \n",
        "a  b   c\t\td\n\n\ne",
        "x \n \n y\r\nz",
        "they'll we've I'm he'd 'tis",
        "123 4567 89a b12",
        "\xe4\xb8\xad\xe6\x96\x87\xe3\x80\x80\xe5\xad\x97 x\xe3\x80\x80\ny", // CJK + U+3000 ideographic space
        "a\xc2\xa0\xc2\xa0" "b \xc2\xa0\nc",                                // U+00A0 no-break space
        "   ",
        "\n\n\n",
        "end with spaces   ",
    };
    for (const auto &c : cases)
        check_small(c);

    // The two known counterexamples must NOT be reported as safe right before "Sen".
    for (const std::string c : {"ab  \nSen", "ab=\n \nSen"})
    {
        size_t b = c.find("Sen");
        if (is_safe_cut(c, b))
        {
            std::printf("  FAIL is_safe_cut(\"%s\", %zu) must be false (known counterexample)\n", show(c).c_str(), b);
            g_fail++;
        }
    }

    for (int i = 1; i < argc; i++)
        check_file(argv[i]);

    std::printf("\n%s\n", g_fail ? "SOME CHECKS FAILED" : "ALL CHECKS PASSED");
    return g_fail ? 1 : 0;
}

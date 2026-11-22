// Parallel pre-tokenization (設計點 4). 骨架：兩個函式都是 TODO。
#include "pretok_par.hpp"

#include <omp.h>

bool is_safe_cut(const std::string &text, size_t b)
{
    // TODO: 判斷 b 是否為安全切點。
    //   - 用 `bin/test_pretok_split` 驗證（它會對小字串的每一個 b 檢查，也會跑 WikiText）。
    //   - 回傳 false 永遠是「正確」的（只是不能切）；回傳 true 卻切錯，Span 就會和 sequential 不同。
    (void)text;
    (void)b;
    return false;
}

std::vector<Span> pretokenize_parallel(const std::string &text, int nchunks,
                                       std::vector<size_t> *cuts_out)
{
    // TODO: 平行 pretokenize。
    //   步驟：
    //   1. 選切點：理想位置是 k * text.size() / nchunks（k = 1 .. nchunks-1），從理想位置往後找
    //      第一個 is_safe_cut 為真的 b。找不到（或和前一個切點重複）就少切一塊。
    //      切點要嚴格遞增。把用到的切點寫進 *cuts_out（若不為 null）。
    //   2. 各塊平行呼叫 Tokenizer::pretokenize。它吃的是 std::string，所以要複製子字串
    //      （std::string(text, begin, len)）；複製 540 MB 的代價要算進 pretokenize 時間裡，
    //      之後若成為瓶頸，可以考慮替 pretokenize 加一個吃 (const char*, size_t) 的版本。
    //   3. 每塊回傳的 Span.offset 是相對該塊起點的，要加上該塊在 text 裡的起點。
    //   4. 依塊的順序串接（和 main_omp.cpp 的設計點 1 是同一個問題：每塊大小不同 → 起始位置怎麼算？）。
    //   想一想：Amdahl —— 選切點那段是 sequential 的嗎？要掃多遠？
    //
    // ---- sequential fallback：寫完後刪掉 ----
    (void)nchunks;
    if (cuts_out)
        cuts_out->clear();
    return Tokenizer::pretokenize(text);
}

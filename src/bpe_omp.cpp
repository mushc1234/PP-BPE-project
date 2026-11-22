// Tokenizer methods used only by the OpenMP version (kept out of bpe.cpp so bpe_seq is unchanged).
#include <climits>

#include "bpe.hpp"

void Tokenizer::encode_word_scratch(const char *data, size_t len, std::vector<int32_t> &scratch,
                                    std::vector<int32_t> &out) const
{
    // TODO(設計點 2): 和 encode_word（src/bpe.cpp）做完全一樣的事，演算法不要改，
    //   差別只在：encode_word 每次都 `std::vector<int32_t> ids(len)` 配置新記憶體，
    //   這裡改用呼叫端傳進來的 `scratch` 當工作空間。
    //   提示：
    //   - scratch 由每個 thread 各自擁有一個（在 parallel region 裡宣告），跨 word 重複使用。
    //   - 一開始要把 scratch 的大小設成 len，並填入每個 byte 的初始 token id。
    //     resize 變小不會釋放容量，所以 word 不比之前的長時就不會再 malloc。
    //   - `out` 也是這個 thread 自己的（看你在 main_omp.cpp 設計點 1 選的作法）。
    //   - 寫完用 bin/bpe_omp --threads 1 跟 bin/bpe_seq cmp，確認逐位元組相同。
    //
    // ---- fallback：寫完後刪掉 ----
    (void)scratch;
    encode_word(data, len, out);
}

# 故事線與證據對照

報告的主張，以及每一項主張由哪個實驗或資料支撐。狀態：✅ 已有證據、🔶 部分、⬜ 尚未做。
原則：只寫有證據的主張，並且寫出條件；沒有量到的就不寫。

## 1. 動機：為什麼值得優化 tokenization（以「使用者等待的關鍵路徑」為主軸）

一句話版本（待與組員確認後定稿）：

> 使用者從送出輸入到看到第一個輸出的關鍵路徑（TTFT）包含 tokenization。目前主流的開源實作對**一個請求**只用單一 CPU
> 執行緒，沒有利用多核或 GPU（不同請求之間可以平行，但一個請求內部沒有）。在長 context 加 prefix cache 的情境下
> （[1]），GPU 只需處理新增的 token，tokenization 在關鍵路徑上的比例因此升高。我們研究平行化**單一請求**的
> tokenization，並找出 OpenMP 與 GPU 各自值得使用的規模。

主要指標因此是**延遲**（一個很長的 string 要等多久）；吞吐量是次要指標（同時很多請求或離線處理）。

| 主張 | 證據 | 狀態 |
|---|---|---|
| tokenization 在 TTFT 的關鍵路徑上（第一個 token 產生前必須完成） | 服務流程的性質 | ✅ |
| 主流實作對單一請求的單一 string 只用單一 CPU 執行緒，不用 GPU（跨請求的 batch 介面可以多執行緒） | 組員的觀察；**待核對** HuggingFace tokenizers、tiktoken、vLLM 的實作與文件 | 🔶（待核對） |
| 在長 context 加 prefix cache 的 agentic 服務中，GPU 只算新增的 token，CPU 卻每輪重新 tokenize 整份 context | [1] 第二節 B | ✅（引用） |
| 該情境下 tokenization 最高占 TTFT 約 80%，且與引擎搶 CPU 核心 | [1] 圖 3、圖 5 | ✅（引用，需標明對方的環境） |
| 我們自己的 C++ 版單核約 3 百萬 tokens/s（約 13.8 MB/s），10 萬 token 約 33 ms | `baseline-results.md` 第 1 節 | ✅ |
| 「在關鍵路徑上」不等於「很重要」：tokenization 占 TTFT 的比例要量 | 小型動機實驗：同一個 context，tokenization 對上 GPU delta prefill 的時間（見下） | ⬜ |
| **不要寫**：「tokenization 一般是瓶頸」。離線處理整份 540 MB 語料單核只要約 40 秒 | 同上 | ✅（用來自我約束） |

名詞：**prefix cache** 是把已經算過的開頭部分（KV cache）存在 GPU 上，下一輪直接重用，GPU 只算新增的部分。
它快取的是 GPU 的結果，不是文字轉 token 的結果，所以 CPU 端仍須處理整份文字。

小型動機實驗（待討論是否做）：N = 1K 到 32K token 的 context，量 tokenization 時間與新增 256 token 的 prefill
時間，找出兩者的交叉點。目的不是重現 [1] 的 80%，而是證明「長 context 加 prefix cache 時，兩者是同一個量級」。

## 2. 問題：平行化 BPE 的難點（我們的證據）

| 難點 | 證據 | 狀態 |
|---|---|---|
| 每一輪 merge 依賴前一輪 | 演算法性質 | ✅ |
| 工作單位極小（一個 word 平均約 5 bytes、約 350 ns） | `baseline-results.md`，`analyze_words.py` | ✅ |
| pretokenize 是循序的約 8%，Amdahl 上限（6 thread 約 4.4 倍，12 thread 約 6.4 倍） | `baseline-results.md` 第 1 節 | ✅（理論），⬜（實測） |
| 負載不平衡（提案原先的假設） | `analyze_words.py`：static 預測最忙 thread 只多 1% 到 14% | 🔶（預測，待 E2 實測） |
| 查表受限於記憶體 | `perf stat`：IPC 0.99，cache miss 7.85%；但同時跑 6 份獨立程式每份只慢 12%、總吞吐量 5.36 倍（`baseline-results.md` 第 4 節）→ **記憶體不是多核的瓶頸** | ✅（上限約 5.4 倍；`encode_word` 內部分配尚未量） |
| encode 加速後，pretokenize 變成新瓶頸 | `server-results.md`：200K token，OpenMP 6 threads 的 encode 5.5 倍但平行 pretokenize 只有 1.8 倍（total 4.6 倍）；CUDA 的 pretokenize（2.78 ms）已大於 encode（2.0 ms），100K token 的 e2e 中占 39% | ✅（我們的 server，單一輸入類型） |
| 平行 pretokenize 有固定成本，約 40K token 以下比循序 pretokenize 慢 | `server-results.md` 觀察 4（397 token：0.48 ms 對 0.01 ms） | ✅；改用循序 pretokenize 讓 CUDA 勝過 OpenMP 的交叉點約 24K→15K（GTX 1060；RTX 5050 為 16K→9K），OpenMP 幾乎不變，約 3 到 4 萬 token 以上平行較好（`server-results.md`，兩張 GPU 各一次） |

## 3. 發現：複雜度較低的演算法不一定比較快

| 主張 | 證據 | 狀態 |
|---|---|---|
| 真實文字上 O(n²) 比 O(n log n) 快約 1.4 倍 | `baseline-results.md` 第 1 節（test、train 一致） | ✅ |
| 交叉點約 10 bytes，之後 heap 快 | `baseline-results.md` 第 3 節（server，20 次中位數） | ✅ |
| GPU 版是否值得依 word 長度分流（短 word 用 warp、長 word 用 block） | 待 E5 驗證。注意 WikiText 幾乎沒有長 word（p99.9 為 15 bytes，最長 34），分流的效果可能只在合成的長 word 資料上看得到 | ⬜ |

## 4. 方法與結果（實驗矩陣）

| 實驗 | 回答的問題 | 狀態 |
|---|---|---|
| E1 OpenMP 擴展性：thread × schedule × chunk，與 Amdahl 比較 | OpenMP 加速多少 | 🔶（只量了 6 threads、guided；thread 1 到 6 的掃描未做；組員在 2080 Ti 上有完整數據） |
| E2 負載平衡：每個 thread 的計時 | 預測的 1.0 到 1.1 是否成立 | 🔶（單次量測 imbalance 1.134，各 thread 工作量相同但時間不同；hyper-thread 假設已被 `probe_ht.sh` 排除，原因未明） |
| E3 GPU 對 CPU 的交叉點：序列長度（我們以單一長 string 為主） | 提案主結論 | ✅（`server-results.md`：OpenMP 約 2.1K、CUDA e2e 約 4.7K token 勝過循序，約 21K token 起 CUDA 勝過 OpenMP；batch 維度未做） |
| E4 時間拆解：pretokenize、H2D、kernel、D2H | 時間花在哪 | 🔶（pretokenize / encode / pin 的拆解已有；GPU 內部拆解只有 test 切分的單次量測） |
| E5（加分）flat-array 對 linked-list、warp 對 block | 資料結構取捨 | ⬜ |

兩種負載都要做，**以延遲為主**：
- **延遲（主）**：一個很長的 string（把 WikiText 截成 1K、10K、100K token），量一次 tokenize 的時間。這對應關鍵路徑。
- **吞吐量（次）**：整份 WikiText 或很多個 string，量 MB/s、speedup、efficiency。

WikiText 足以做主要實驗；程式碼、JSON 等其他類型的資料只用來檢驗 word 長度分布是否改變結論，不是必要。
speedup 的基準用最快的 sequential（真實文字上是 **naive**）。

## 5. 與既有工作的差異（我們的賣點）

| 差異 | 對照 | 證據來源 | 狀態 |
|---|---|---|---|
| 輸出精確（每個 token 一致） | LLBPE 只有 96% 到 99% 相似；BlockBPE 放棄 regex | 我們的 CPU pre-tokenization 加一個 word 一個單位 | ✅（sequential、OpenMP、CUDA 在 test 切分上對 tiktoken 全部一致；三版本在 15 種長度上互相 `cmp` 一致），⬜（CUDA 長 word 路徑） |
| 端到端計時（含 pretokenize 與 H2D/D2H） | LLBPE 只量 merge kernel | `server-results.md`（含 pretokenize 與 pin；context 與 table 上傳明確排除） | 🔶 |
| 消費級硬體 | 兩篇都用 A100 / H100 | 課程 server 的 GTX 1060 6GB（Pascal，sm_61）與 i5-10500、6 個 CPU 配額（`versions_run3.conditions.txt`）；組員另有 2080 Ti 的數據 | ✅ |
| 更大且真實的資料 | 兩篇用 3.2 MB 以內的文學作品 | WikiText-103（540 MB） | ✅ |

## 6. 不要做的包裝
- 沒有條件地說「tokenization 是瓶頸」。
- 用較慢的 heap 當 speedup 分母。
- 把我們的數字與論文的數字直接比較（硬體、資料、計時範圍都不同）。
- 結果不漂亮時（例如 GPU 只在大 batch 才贏、OpenMP 在 6 thread 後飽和），照實寫條件，這就是提案要回答的「什麼時候值得」。

## 7. 與期中提案的差異（最終報告要交代）

| 提案 | 目前證據 | 處理 |
|---|---|---|
| 3.2、3.3 節寫「依空白切 word」 | 要與 tiktoken 一致必須用 GPT-2 regex | 報告用一句話說明：沿用 Sennrich 的 merge，採用 GPT-2 的 byte-level 與 pre-tokenization |
| 第 2 節：word 長度差異大，static 會讓很多 thread 閒置 | 預測 static 的不平衡只有 1% 到 14%（`analyze_words.py`），最長 word 34 bytes | 與前提相反；待 E2 實測，成立的話當作發現 |
| 第 6 節：預期 OpenMP 近乎線性擴展 | pretokenize 循序約 8%（Amdahl 上限 6 thread 約 4.4 倍、12 thread 約 6.4 倍），server 的 6 個 CPU 實測為獨立核心 | 預期改為次線性，並預先說明原因 |
| 3.1 節稱 O(n log n) 為 optimized | 真實文字上它比 O(n²) 慢約 1.4 倍，交叉點約 10 bytes | 直接報告為結果 |
| 第 1 節：CPU 前處理 increasingly exposed as a bottleneck，引用 [1] 的 1.47 到 7.11 倍 | 那個倍率是增加整體 CPU 核心的效果，tokenization 占 TTFT 約 80% 只出現在長 context、大 batch | 措辭限定情境 |
| 3.3 節：短 word 用 warp、長 word 用 block | WikiText 幾乎沒有長 word | 效果可能只在合成長 word 資料上出現，不預設有益 |

## 8. 待確認
- server 的 GPU：目前三次完整掃描的記錄（run3）是 **GTX 1060 6GB（sm_61，驅動 570.86 / CUDA 12.8），節點 cmpt047，i5-10500，6 個 CPU 配額**。不同節點的 GPU 不同：`bench_pretok.sh` 那次在 cmpt046（RTX 5050），只在該次內部比較；之後每次實驗仍看 `.conditions.txt`。CUDA binary 的架構以 `cuobjdump --list-elf bin/bpe_cuda` 確認（尚未做）。
- 仍未確認：GPU 是否與他人共用。
- server 的 `run -c` 最多只能開 **6** 個核心（已確認），所以 thread 數測 1 到 6；Amdahl 上限看 6 thread 的約 4.4 倍即可，12 thread 的數字用不到。這 6 個 CPU 之間沒有 hyper-thread 共用（`probe_ht.sh`，15 對皆 0.99 到 1.02），可視為 6 個獨立核心；OpenMP 若偏離線性，原因不是 SMT。

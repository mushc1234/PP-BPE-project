# 平行化 BPE Tokenization：單一請求何時值得平行化？

Dec 6, 2026 · @Brad Chuang

**參與者**：（待填：組員姓名與學號）

## 摘要

本研究探討單一請求的 BPE tokenization 何時值得平行化。我們以 OpenMP 與 CUDA 實作 GPT-2 tokenizer，輸出與 tiktoken 逐 token 一致，並與同一台機器上的循序版比較延遲。冷啟動時，平行版約需 4 千至 1 萬 token 以上才較快；暖機後不到 2 千 token 即領先。整份 WikiText-103 上，CUDA 約快 30 倍，OpenMP 約快 9 倍。encode 加速之後，CPU 上的 pretokenize 成為新的瓶頸。

## 1. 簡介

Tokenization 位在使用者等待的關鍵路徑上：模型產生第一個 token 之前，整段輸入必須先轉成 token（TTFT，time to first token）。主流的開源實作對一個請求只用單一 CPU 執行緒；不同請求之間可以平行，同一個請求內部則沒有（此點為組員觀察，尚待逐一核對 tiktoken、Hugging Face tokenizers 與 vLLM 的原始碼）。

目前的做法分兩類。主流的 tokenizer 函式庫（tiktoken \[7\]、Hugging Face tokenizers \[8\]）以 Rust 實作，單一字串在一個執行緒上處理，平行化只發生在批次 API 的多個字串之間。GPU 上的研究（LLBPE \[4\]、BlockBPE \[5\]）追求 merge kernel 的吞吐量，但放棄了與標準 tokenizer 完全一致的輸出，也大多不計入 pretokenize 與資料傳輸。兩者都沒有回答：一個請求、一段長文字，在一般硬體上平行化能省下多少延遲。

長 context 加上 prefix cache 時，這段時間的比重會升高。prefix cache 把已算過的開頭部分（KV cache）留在 GPU 上重用，GPU 只需處理新增的 token；它快取的是 GPU 的結果，CPU 端仍要重新處理整份文字。文獻 \[1\] 指出，在長 context、大 batch 的服務中，tokenization 最高約占 TTFT 的 80%。我們不主張 tokenization 一般就是瓶頸：離線處理整份 540 MB 語料，單核也只要約 40 秒。

因此本研究的問題是：**對單一請求，平行化 tokenization 在什麼輸入大小、什麼條件下能降低延遲？** 主要指標是一個長字串從輸入到得到全部 token 的延遲；吞吐量為次要指標。

本研究的貢獻：

1. OpenMP 與 CUDA 兩種平行實作，輸出與 tiktoken 逐 token 一致，計時涵蓋 pretokenize 與資料傳輸。
2. 與同一台機器上循序版比較的交叉點，分冷啟動與暖機兩種情況；另在單執行緒下與 tiktoken、Hugging Face tokenizers 比較。
3. 平行版的時間拆解與擴展性分析，指出 encode 加速後 pretokenize 成為新的瓶頸。
4. 與既有 GPU 設計 BlockBPE 的對照：同一條 pipeline 只換 merge kernel。

## 2. 提出的方法

BPE tokenization 分兩步。第一步 pretokenize：用 GPT-2 的 regex 把文字切成 word（例如「 the」、「,」）。第二步 encode：每個 word 先拆成 byte，再反覆找出 rank 最小的相鄰 pair 合併，直到沒有可合併的 pair \[2\]\[3\]。word 之間互相獨立，所以平行度等於 word 數；同一個 word 內的每一輪 merge 則依賴前一輪。

在 WikiText-103 上，一個 word 平均約 5 bytes，encode 一個 word 只要約 0.3 µs。工作單位極小，排程與同步的成本很容易和工作本身同一個數量級。

三個版本共用同一條 pipeline：pretokenize → encode → 把各 word 的 token 依序串接。差別在每一步由誰、以什麼粒度執行。

> 圖：pipeline 示意（3 個版本 × 3 個步驟），見線上版報告。

**方法的核心**是把單一請求的 tokenization 拆成兩層：pretokenize 把文字切成互相獨立的 word，encode 再以 word 為單位平行處理。為了讓結果能與現有 tokenizer 直接比較，我們沿用 Sennrich 的 merge 規則 \[2\]，並採用 GPT-2 的 byte-level 編碼與 regex pretokenize \[3\]；輸出必須與 tiktoken 逐 token 相同。

**演算法選擇**。encode 有兩種演算法：naive 每輪掃描所有 pair（O(n²)），heap 用優先佇列取最小 rank（O(n log n)）。真實文字上 naive 較快（第 5.4 節），因此 naive 是循序基準，也是正確性比對的參考輸出。

**正確性**。每個量測設定在計時前，先用 `cmp` 和循序 naive 版的輸出逐 byte 比對，不一致就中止。循序版在 WikiText-103 test（28 萬 token）上與 tiktoken 完全一致；本報告所有結果的輸出都通過這個檢查。

## 3. 平行化方式

主要的設計決策是工作單位的粒度。word 之間完全獨立，同一個 word 內的每一輪 merge 卻依賴前一輪，而一個 word 平均只有約 4 個 pair。因此兩個版本都以 word 為平行單位，不在 word 內部平行化；只有很長的 word 才在 GPU 上用一整個 block 處理。

**OpenMP 版**。

- **pretokenize**：在 regex 比對不會跨越的安全切點把文字切塊，各塊平行執行 regex 後再串接；切塊結果與循序版逐 Span 相同（有獨立的測試程式驗證）。
- **encode 的分配**：一個 word 一個工作單位。WikiText 的 word 長度相近，用 guided（chunk 1024）或 dynamic（chunk 16384）這類大 chunk 最快；chunk 1 時每個 word 都要搶一次共用計數器，反而慢 1.86 倍。長 word 集中的資料則需要 dynamic 小 chunk（第 5.2 節）。
- **輸出**：每個執行緒寫自己的 token 緩衝區，結束後做一次 prefix sum 決定各自的輸出位置，再平行複製；過程中沒有鎖，也沒有共享寫入。
- **記憶體**：每個執行緒重用 scratch buffer，不為每個 word 配置記憶體；大陣列不由單一執行緒補零，而是在平行迴圈中 first-touch，讓配置與初始化也平行。

**CUDA 版**。pretokenize 留在 CPU（OpenMP）；GPU 負責 encode。

- **CPU 與 GPU 的分工**：pretokenize 留在 CPU（OpenMP），沿用已與 tiktoken 驗證一致的 regex 實作；GPU 只負責 encode。代價是 pretokenize 成為 CUDA 版的主要時間（第 5.1 節）。
- **短 word：一個 thread 一個 word**（`k_short`，≤ 64 bytes，幾乎是全部的 word）。一個 word 只有幾個 pair，用一個 block 處理會讓大多數 thread 閒置；一個 thread 一個 word 讓數十萬個 word 同時進行。
- **長 word：一個 block 一個 word**（`k_long`）。每輪用 block reduction 找出最小 rank，再用 block prefix scan 把該 pair 的所有出現位置一次 merge，輪數比每輪只 merge 一個少很多。
- **資料傳輸**：只傳文字與每個 word 的 uint32 offset，長度由相鄰 offset 相減得到；比傳 16 bytes 的 Span 少傳約 1.25 GB（估計省下約 155 ms 的 H2D）。
- **查表**：merge 表放在 GPU 上的 open addressing hash table（load factor 0.381，平均探測 1.3 次）。
- **輸出**：每個 word 先寫入暫存區與 token 數，再在 GPU 上做 scan 與 compact，最後一次 D2H 傳回。
- **記憶體與批次**：輸入可分批處理以放進 GPU 記憶體；host 端用 pinned memory 加速傳輸，但只跑一次時 pin 的成本可能抵銷收益（第 5.3 節）。

## 4. 實驗方法

所有加速比、交叉點與其基準（循序版）都在組員實驗室的工作站量測，平行版與基準來自同一台機器、同一份程式。tiktoken 與 Hugging Face tokenizers 只在課程叢集以單執行緒量測，作為參考（第 5.4 節），不與平行版直接相除。工作站無法使用 perf，因此硬體計數器分析（perf stat、perf record）也在課程叢集進行，用來解釋擴展性損失的機制，而不是重現工作站的數字。

| 機器 | CPU | GPU | 用途 |
| --- | --- | --- | --- |
| ws-2080ti-01（主要） | Intel Xeon W-2245，8 核 16 執行緒 | NVIDIA RTX 2080 Ti（11 GB） | 第 5 節所有平行版結果 |
| 課程叢集 compute node | Intel Core i5-10500，每個 job 6 個 CPU | GTX 1060 6 GB／RTX 5050 8 GB | tiktoken 與 HF 單執行緒參考；伺服器端交叉點；perf 硬體計數器分析 |

**資料**。WikiText-103：train 539,295,549 bytes（117,920,140 token）。延遲實驗用 train 的前綴，在 S bytes 之前最後一個換行處切斷，S 從 1 KB 到 100 MB。負載平衡另用合成資料：長 word 集中在檔案前段（clustered）或打散（shuffled），以及固定長度 4 到 4096 bytes 的 word。

**計時範圍**。

- total = pretokenize + encode，不含讀檔與載入 vocab／merges。CUDA 的 encode 含 CPU 端 pack、H2D、所有 kernel 與 D2H。
- end-to-end（CUDA）= total 再加上 pinned memory 配置與輸入的 pin；CUDA context 建立與 hash table 上傳是一次性成本，不計入。
- 冷啟動：每次量測都是新的行程。暖機：同一個行程先把同一份輸入完整跑一次不計時，計時第二次。
- tiktoken 與 HF：計時一次 encode 呼叫，含轉成 Python list；計時前先用另一段同樣大小的文字暖機，HF 每次重建 tokenizer，避免它的 word cache 記住同一段輸入。

**重複次數**。train 每項 1 次暖機加 5 次，小輸入 20 次，取中位數；交叉點實驗整組跑兩次並分開報告。每次量測前後記錄機器負載、git 版本與 GPU 狀態；被其他負載干擾的格子（單次超過最小值 2 倍）標出並不納入判斷。

## 5. 實驗結果

### 5.1 平行化何時值得

平行版只在輸入超過某個大小後才比循序版快；這個門檻由固定成本決定，暖機與否差了數倍。下圖把每個版本的延遲換算成「比同一台工作站上的循序版快幾倍」（冷啟動對冷啟動、暖機對暖機），跨過 1× 的位置就是交叉點。

![平行版相對循序版的加速比與輸入大小（757 B 至 1 MB）](figures/crossover.svg)

**冷啟動門檻約 4 千至 1 萬 token**。冷啟動時 OpenMP 16 執行緒在 19.1 KB 到 29.3 KB（約 4 千至 6 千 token）之間超過循序版，CUDA end-to-end 在 39.7 KB 到 49.9 KB（約 8 千至 1.06 萬 token）之間超過。固定成本主要是建立 OpenMP 執行緒團隊、GPU 的 H2D 與 kernel 啟動：757 bytes 的輸入，OpenMP 16 執行緒的 pretokenize 冷啟動要 1.15 ms，暖機後只要 0.02 ms。

**暖機後門檻降到約 2 千 token 以下**。執行緒團隊與 GPU buffer 已存在時，OpenMP 16 執行緒在 757 bytes 已與循序版打平，在 8.6 KB（約 1.8 千 token）快 2.6 倍，CUDA 快 1.8 倍。對長時間執行的服務行程，這是比較接近實際的情況；但我們的暖機重複編碼同一份輸入，資料已在快取中，因此是樂觀估計（第 5.6 節）。

**長輸入的收益很大，但一般請求省下的絕對時間不多**。1 MB（約 22 萬 token）時，CUDA 冷啟動 end-to-end 6.8 ms，循序版 70.7 ms（10.4 倍），省下約 64 ms。1 萬至 2 萬 token 的冷啟動請求只省下約 1 至 4 ms；以秒計的收益只出現在 100 MB 以上的輸入。整份 train 的結果如下表。

| 版本 | pretokenize (ms) | encode (ms) | total (ms) | 加速比（對循序 naive） | 省下的時間 |
| --- | --- | --- | --- | --- | --- |
| 循序 naive | 4,311 | 34,464 | 38,755 | 1.00× | — |
| OpenMP 8 執行緒 | 1,040 | 4,786 | 5,809 | 6.67× | 32.9 s |
| OpenMP 16 執行緒 | 919 | 3,213 | 4,137 | 9.37× | 34.6 s |
| CUDA（end-to-end 1,529 ms） | 884 | 406 | 1,283 | 30.2×（end-to-end 25.3×） | 37.2 s（end-to-end） |

**encode 加速之後，pretokenize 成為瓶頸**。CUDA 版的 encode 比循序版快 85 倍，total 卻只快 30 倍：剩下的 1,283 ms 中有 884 ms（69%）是 CPU 上已經平行化的 pretokenize。課程叢集上 10 萬 token 的輸入也一樣：CUDA 的 pretokenize（2.78 ms）已大於 encode（2.0 ms）。整份 train 在叢集的 GTX 1060（6 個 CPU）上也一樣：total 2,193 ms 中 pretokenize 佔 1,147 ms（52%），H2D 148 ms 與第 3 節估計的約 155 ms 相符。依 Amdahl 定律，要再降低延遲，下一個該平行化或移到 GPU 的是 regex pretokenize，而不是 merge。

### 5.2 OpenMP 的擴展性

8 個實體核心達到 6.67 倍（效率 0.83），效率的損失不是來自閒置的執行緒，而是每個執行緒變慢與 pretokenize 的額外成本。以下皆為 train、ws-2080ti-01、各執行緒數下 total 最低的排程。

![OpenMP 強擴展：相對循序版的加速比，1–16 執行緒](figures/scaling.svg)

**Karp–Flatt 指標**。由實測加速比反推的序列比例 e = (1/S − 1/p) ÷ (1 − 1/p)，在 4 到 8 執行緒約 2.2%–3.0%，12 到 16 執行緒升到約 4.7%。e 隨執行緒數上升，表示損失來自隨執行緒增加的額外成本，而不是固定的序列部分；12 執行緒以上還混入了 hyper-threading 的效果。

**執行緒幾乎沒有閒置**。8 執行緒時，計時區間內 98% 的時間每個執行緒都在工作；weak scaling 效率 0.81 與 strong scaling 的 0.83 幾乎相同，所以損失與輸入大小無關。分段來看，pretokenize 的 weak 效率只有 0.49，encode 為 0.87；以毫秒計，1 到 8 執行緒多出的 550 ms 中兩者各約一半。每個執行緒為何變慢，由下面的硬體計數器量測回答。

**硬體計數器：每個執行緒變慢的原因**。工作站無法使用 perf，我們改在課程叢集（i5-10500，6 核、無 hyper-threading）以 `perf stat` 量測 1 到 6 執行緒（train，guided／1024，平行 pretokenize，各 3 次，取中位數）。6 執行緒加速 5.0 倍、效率 0.83，與工作站 8 執行緒的效率相同。

| 執行緒 | total (ms) | 時脈 (GHz) | IPC | 每千指令 cache miss | 總指令數（十億） |
| --- | --- | --- | --- | --- | --- |
| 1 | 34,054 | 4.44 | 0.874 | 2.76 | 132.1 |
| 2 | 17,476 | 4.36 | 0.860 | 3.68 | 132.8 |
| 4 | 9,232 | 4.26 | 0.840 | 3.83 | 132.9 |
| 6 | 6,809 | 4.17 | 0.786 | 4.26 | 133.1 |

每個執行緒每秒完成的指令數（IPC × 時脈）從 3.88 降到 3.28 十億，比例 0.845，幾乎等於效率 0.83；因此效率損失可以完整歸因於每個執行緒變慢，且有兩個來源。第一是頻率：同時運作的核心增加時 turbo 頻率下降約 6%。第二是記憶體：IPC 下降約 10%，同時每千指令的 cache miss 增加 54%，顯示共用 L3 與記憶體的競爭。總指令數幾乎不變（+0.8%），表示同步、spin-wait 等平行化本身多出的工作可以忽略。

**pretokenize 的擴展性**。`perf record` 顯示 merge 迴圈（`encode_word_scratch`）在 1 執行緒佔取樣的 87%、6 執行緒佔 79%。pretokenize 在 6 執行緒只快 2.5 倍（2,828 → 1,111 ms）：最大一塊的 regex 掃描要 842 ms，若平均分成 6 份應約 460 ms；最後的串接由單一執行緒執行，佔 196 ms。核心清零分頁（`clear_page_erms`）的取樣比例從 1.4% 增為 4.0%，page fault 從 2 萬增為 5 萬，表示每塊各自配置記憶體的 first-touch 成本可能拖慢掃描（此連結為推斷，要分開量測需修改程式）。

**Hyper-threading 仍有 40% 收益**。8 到 16 執行緒 total 從 5,809 降到 4,137 ms（1.40 倍），效率則從 0.83 降到 0.58。encode 以 hash 查表為主，叢集上量到的單執行緒 IPC 只有 0.87，第二個硬體執行緒能填補記憶體等待（原因為推斷：叢集的 job 不提供 hyper-threading，無法直接量測）。

**負載不平衡只在偏斜資料上出現**。提案假設 word 長度差異會讓 static 排程閒置；但 WikiText 最長的 word 只有 34 bytes，預測的不平衡只有 1%–14%。把 5,000 個長 word 集中在檔案前段（clustered）時則完全不同：static 的不平衡（最忙執行緒 ÷ 平均）為 7.37，encode 3,325 ms；dynamic 為 1.00，454 ms，快 7.3 倍。

**工作單位太小時排程本身就是成本**。dynamic、chunk 1 的 encode 為 8,925 ms，比最佳的 guided／1024 慢 1.86 倍：一個 word 只要約 0.3 µs，每個 word 搶一次共用計數器的成本與工作同一個數量級。

**隱藏的序列段與競爭**。以下都是平行程式常見的陷阱，我們逐一量到並修正（8 執行緒）：

| 問題 | 原因 | 修正後的效果 | 狀態 |
| --- | --- | --- | --- |
| 大陣列單執行緒補零 | `std::vector` 由一個執行緒把 1.66 GB 的 Span 陣列補零 | total 6,527 → 5,864 ms（−10.2%） | 已修正、已查證 |
| 每個 word 配置記憶體 | 多執行緒下 malloc 的鎖與快取汙染 | 每執行緒重用 scratch buffer：encode −11.1% | 已修正、已查證 |
| 主執行緒釋放記憶體 | pretokenize 結束時主執行緒釋放 1.66 GB，其他執行緒等待 | 量到 63 ms 的序列空檔 | 已查證，未修正 |
| False sharing | 各執行緒的 token buffer 表頭擠在同幾條 cache line | 對齊到 64 bytes：encode 約 −7% | 旁支實驗，未併入主程式 |

### 5.3 GPU 設計

GPU 上該用一個 thread 還是一個 block 處理一個 word，取決於 word 的長度；真實文字的 word 很短，一個 thread 一個 word 快得多。

**一個 thread 一個 word**。WikiText 上一個 word 平均只有約 4 個 pair。全部改用一個 block（256 threads）處理一個 word 時，encode 為 7,570 ms；短 word 改由一個 thread 處理後只要 405.7 ms（18.7 倍）。block 裡大多數 thread 閒置，每一輪還要多次 `__syncthreads`。

**與 BlockBPE 的對照**。我們把 BlockBPE 參考實作 \[6\] 的 kernel 移植進同一條 pipeline，只換 merge kernel，所有設定的輸出都與循序版一致。結果與上一段相同：真實文字上 BlockBPE 的 kernel 慢 25.5 倍；只有全是約 65 bytes 長 word 的輸入，它每輪成本較低而勝出。

| 輸入 | 本研究 kernel (ms) | BlockBPE 最佳 block 大小 (ms) | BlockBPE ÷ 本研究 |
| --- | --- | --- | --- |
| WikiText-103 train | 136 | 3,483（128） | 25.5× |
| 長 word 集中（clustered） | 36.1 | 70.7（256） | 1.96× |
| 固定 4 bytes 的 word | 0.04 | 1.79（256） | 44.8× |
| 固定 64 bytes 的 word | 3.48 | 1.87（128） | 0.54× |
| 固定 4096 bytes 的 word | 22.4 | 32.1（1024） | 1.43× |

長 word 時本研究的 `k_long` 每輪把最小 rank pair 的所有出現位置一起 merge，輪數比 BlockBPE「每輪只 merge 最左邊一個」少很多（4096 bytes：47,897 對 180,890 輪），所以 word 越長優勢越大。

**局部最佳不等於整體最佳**。依 word 長度排序後再分配，warp 內長短一致，`k_short` 從 153.4 降到 88.1 ms（−42.6%），GPU lane 使用率從 0.39 升到 0.99。但排序在 CPU 上要 114.9 ms，順序陣列還要多傳一次（H2D 118.8 → 170.8 ms），encode 反而從 405.7 變成 512.0 ms。

**固定成本要能重複攤銷才划算**。

- Pinned memory：只跑一次時，pin 與配置要 244 ms，end-to-end 反而比 pageable 慢（1,529 對 1,465 ms）；重複處理多個輸入時每次可省約 169 ms 的傳輸（推斷，未實測連續多個輸入）。
- Batch 大小：每批 100 個 word 時 encode 要 65,079 ms，整份一次只要 398 ms（約 160 倍）；每批都有 kernel 啟動、同步與複製的固定延遲，小批次無法攤銷，GPU 也填不滿。這與第 5.1 節的小輸入門檻是同一件事。

### 5.4 演算法與比較基準

**複雜度較低的演算法反而較慢**。在 train 上，O(n log n) 的 heap 版 encode 為 52,900 ms，O(n²) 的 naive 版為 34,464 ms，heap 慢 1.53 倍。word 平均只有約 5 bytes，漸近複雜度的優勢用不上，heap 的配置與間接存取反而更貴；兩者的交叉點在 word 長度約 10 到 16 bytes（依機器而異）。因此加速比的分母一律用 naive 版。

**tiktoken 比我們的循序版快 1.4–1.6 倍**。在課程叢集上以單一執行緒比較（每個 job 1 個 CPU，節點上沒有其他 job），所有實作在每個大小都與循序版逐 token 一致：

| 輸入 | token 數 | 循序 naive (ms) | tiktoken (ms) | HF tokenizers (ms) | 循序 ÷ tiktoken |
| --- | --- | --- | --- | --- | --- |
| 8.6 KB | 1,779 | 0.635 | 0.401 | 2.99 | 1.58× |
| 99.7 KB | 21,605 | 6.96 | 4.75 | 45.0 | 1.47× |
| 1 MB | 217,527 | 71.1 | 48.0 | 376 | 1.48× |
| 10 MB | 2,189,895 | 686 | 472 | 3,840 | 1.45× |

HF tokenizers 比循序版慢 4–7 倍：它為每個 token 建立 offset 與 token 字串，這是它的使用者實際付出的成本，但比另外兩者多做了工作；關掉它的 word cache 只再慢 10%–20%。tiktoken 的時間包含建立 Python list，它的 Rust 核心實際上更快。

**結論**：最快的單執行緒實作是 tiktoken，比我們的循序版快約 1.5 倍。為了讓平行版與基準在同一台機器、同一份程式下比較，第 5.1 節以循序版為基準，因此那裡的加速比同時包含平行化的收益與循序程式本身較慢的部分。若改以 tiktoken 為基準（跨機器估計），交叉點約高一倍（冷啟動約 1 萬至 2 萬 token），加速比約除以 1.5（train 上 CUDA 約 20 倍、OpenMP 16 執行緒約 6 倍）。

**輸出完全一致**。三個版本的輸出都與 tiktoken 逐 token 一致；相較之下，LLBPE 與標準輸出只有 96%–99% 相似 \[4\]，BlockBPE 則不做 regex pretokenize \[5\]。

### 5.5 與提案預期的對照

提案的主要預期「大輸入時 GPU 勝過 CPU」成立；下表六項較細的假設則都被量測修正，這些修正本身就是主要發現。

| 提案中的假設 | 實際結果 | 報告中的處理 |
| --- | --- | --- |
| 依空白切 word | 要與 tiktoken 一致必須用 GPT-2 regex | 沿用 Sennrich 的 merge，採用 GPT-2 的 byte-level 與 pretokenize |
| word 長度差異大，static 排程會讓執行緒閒置 | WikiText 最長 word 34 bytes，預測不平衡 1%–14%；只有長 word 集中時 static 才慢 7.3 倍 | 第 5.2 節：排程只在資料偏斜時重要 |
| OpenMP 近乎線性擴展 | 8 核效率 0.83；pretokenize 的擴展性較差 | 第 5.2 節：次線性，並拆解損失來源 |
| O(n log n) 是「優化版」 | 真實文字上比 O(n²) 慢 1.53 倍 | 第 5.4 節：直接報告為結果 |
| 短 word 用 warp、長 word 用 block | WikiText 幾乎沒有長 word；一個 thread 一個 word 最快 | 第 5.3 節：分流只對長 word 有意義 |
| CPU 前處理愈來愈是瓶頸（引用 \[1\] 的 1.47–7.11 倍） | 該倍率是增加整體 CPU 核心的效果；tokenization 約占 TTFT 80% 只出現在長 context、大 batch | 第 1 節：限定情境，不主張一般性瓶頸 |

### 5.6 限制

結論在以下條件下成立，超出這些條件的推論需要另外驗證。

- **一種 tokenizer、一種語料**：只測 GPT-2 的 vocab 與英文 WikiText-103。程式碼、中文等 pre-token 較長的資料可能改變 GPU 設計的結論（第 5.3 節長 word 的結果只來自合成資料）。
- **機器**：平行版與其基準都來自同一台工作站，結論只代表這台機器（8 核 Xeon、RTX 2080 Ti）。tiktoken 只在課程叢集量測，第 5.4 節換算到 tiktoken 基準的數字依賴「兩台機器循序版時間在 5% 內一致」，屬於估計；在工作站上重跑同一個腳本（約 5 分鐘）即可移除這個假設。train 的 tiktoken 數字由 100 MB 外推。
- **暖機的定義偏樂觀**：暖機量測重複編碼同一份輸入，資料已在快取中；伺服器每個請求都是新文字，真實的暖機門檻應介於第 5.1 節的冷、暖兩者之間。
- **獨佔機器**：所有量測都在機器閒置時進行。實際服務中，推論引擎同時占用 CPU 與 GPU，平行 tokenization 會與它競爭資源，也沒有量測多個併發請求下的延遲。
- **動機來自引用**：tokenization 佔 TTFT 的比例引用自 \[1\]，我們沒有自己量測 prefill 時間。
- **部分原因仍為推斷**：每個執行緒變慢的原因已在課程叢集以 perf 量測（第 5.2 節），但叢集每個 job 只有 6 核、沒有 hyper-threading，數字用來解釋機制，不重現工作站的結果。hyper-threading 的收益來源、pretokenize 掃描變慢的原因仍為推斷。Nsight 在兩台機器上都無法使用（工作站未安裝；叢集 compute node 未安裝，且 GPU 計數器限管理者讀取），因此 GPU kernel 的 warp divergence 等仍由 CPU 端重播推算，文中標為推斷。

## 6. 相關研究

既有工作不是只在多個字串之間平行，就是為了 GPU 吞吐量放棄精確輸出；本研究在單一字串內部平行化，同時保持與 tiktoken 逐 token 一致。下表比較 GPU tokenizer 與本研究。

| 研究 | 平行化方式 | 輸出是否與標準 tokenizer 一致 | 計時範圍 | 硬體與資料 |
| --- | --- | --- | --- | --- |
| LLBPE \[4\] | GPU merge kernel | 否，與標準輸出相似度 96%–99% | 只量 merge kernel | A100／H100，3.2 MB 以內的文學作品 |
| BlockBPE \[5\] | 一個 block 處理一段序列，每輪只 merge 最左邊一個 pair | 否，不做 regex pretokenize，整段 byte 每 2048 token 硬切 | kernel 為主 | A100／H100 |
| 本研究 | CPU regex pretokenize；OpenMP 一個 word 一個工作單位；CUDA 一個 thread 處理一個短 word | 是，與 tiktoken 逐 token 一致 | 含 pretokenize、H2D／D2H | Xeon W-2245 + RTX 2080 Ti；課程叢集 i5-10500 + GTX 1060；WikiText-103（540 MB） |

**Tokenizer 函式庫**。tiktoken \[7\] 與 Hugging Face tokenizers \[8\] 是實際部署的實作，以 Rust 撰寫。兩者對單一字串只用一個執行緒；批次 API 把多個字串分給多個執行緒，但不會加速單一長字串，而這正是本研究平行化的部分。單執行緒時 tiktoken 比我們的循序版快 1.4–1.6 倍；它只在另一台機器量測，因此本研究的加速比以同機器的循序版為基準，對 tiktoken 而言門檻約高一倍（第 5.4 節）。HF tokenizers 為每個 token 額外建立 offset，單執行緒比我們的循序版慢 4–7 倍。

**GPU 上的 BPE**。LLBPE \[4\] 與 BlockBPE \[5\] 都把 merge 移到 GPU，追求 kernel 吞吐量。與本研究有三點不同。第一是輸出：兩者都不保證與標準 tokenizer 一致，我們逐 token 一致。第二是計時範圍：LLBPE 只量 merge kernel；我們的量測顯示 encode 加速後 pretokenize 佔 CUDA 版 total 的 69%，只看 kernel 會大幅高估端到端加速。第三是平行粒度：BlockBPE 一個 block 處理一段序列；把它的 kernel 移植進同一條 pipeline 後，在真實文字上慢 25.5 倍，只在約 64 bytes 長的 word 上較快（第 5.3 節）。兩者使用 A100／H100，我們使用工作站與消費級 GPU。

**CPU 前處理對服務延遲的影響**。\[1\] 量測 LLM 服務中 CPU 前處理對 TTFT 的影響，並以增加整體 CPU 核心（不同請求之間）改善延遲。本研究則在單一請求內部平行化，兩者可以互補。

## 7. 各成員貢獻

下表依工作項目列出分工；成員姓名待填。

| 工作項目 | 負責成員 |
| --- | --- |
| 循序版實作、與 tiktoken 的正確性驗證、profiling | （待填） |
| OpenMP 版實作與調校（排程、平行 pretokenize、記憶體） | （待填） |
| CUDA 版實作（k\_short／k\_long、hash table、資料傳輸） | （待填） |
| BlockBPE kernel 移植與比較 | （待填） |
| 工作站（RTX 2080 Ti）實驗與分析 | （待填） |
| 課程叢集實驗（GTX 1060／RTX 5050、tiktoken 與 HF 比較） | （待填） |
| 報告撰寫與簡報 | （待填） |

## 8. 結論與未來工作

對單一請求，平行化 BPE tokenization 在輸入夠長時值得：與同一台機器上的循序版相比，冷啟動約 4 千至 1 萬 token 以上、暖機後不到 2 千 token 即較快，整份語料上 CUDA 約快 30 倍。若與更快的單執行緒 tiktoken 比較，門檻約高一倍。以絕對時間計，一般長度的請求只省下數毫秒至數十毫秒，以秒計的收益只出現在整份語料的前處理。實務上的做法因此是依輸入長度分流，並讓執行緒與 GPU buffer 常駐，把固定成本留在請求之外。

平行程式的層面有三個一般性的觀察：工作單位只有次微秒時，排程、配置與補零這類「小」成本會主導效能；GPU 的對應方式要配合資料的形狀（word 長度）；只看 kernel 的優化可能讓端到端變慢。

未來工作，依預期效益排序：

1. 平行化或移到 GPU 的 regex pretokenize：它已佔 CUDA 版 total 的 69%。
2. 在真實推論引擎旁量測：tokenization 佔 TTFT 的比例，以及與引擎共用 CPU、GPU 時的淨效益。
3. 增量 tokenization：配合 prefix cache，只重新處理新增的文字，可能比平行化更便宜。
4. 更多 vocab（cl100k、o200k）與語言（程式碼、中文）。

## 參考文獻

以下書目資料未經線上核對；標「待補」者需從期中提案的文獻列表複製。

- &#91;1\] CPU 前處理對 LLM 服務 TTFT 影響之研究（tokenization 最高約占 TTFT 80%；增加 CPU 核心 1.47–7.11 倍）。待補：作者、題名、出處。
- &#91;2\] R. Sennrich, B. Haddow, A. Birch, “Neural Machine Translation of Rare Words with Subword Units,” ACL 2016.
- &#91;3\] A. Radford et al., “Language Models are Unsupervised Multitask Learners”（GPT-2）, OpenAI, 2019.
- &#91;4\] LLBPE。待補：作者、題名、出處。
- &#91;5\] BlockBPE, arXiv:2507.11941。待補：作者與題名。
- &#91;6\] venugopalkadamba/gpu-tokenizer（BlockBPE 參考實作，Apache-2.0）, [github.com/venugopalkadamba/gpu-tokenizer](https://github.com/venugopalkadamba/gpu-tokenizer)
- &#91;7\] OpenAI tiktoken, [github.com/openai/tiktoken](https://github.com/openai/tiktoken)（量測版本 0.14.0）
- &#91;8\] Hugging Face tokenizers, [github.com/huggingface/tokenizers](https://github.com/huggingface/tokenizers)（量測版本 0.23.3）
- &#91;9\] S. Merity, C. Xiong, J. Bradbury, R. Socher, “Pointer Sentinel Mixture Models”（WikiText-103）, 2016.

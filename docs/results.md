# 結果

由 `python3 scripts/make_results.py results/m4_20261122_1641 --crossover results/crossover_20261123_0406 --crossover results/crossover_20261123_0412_rerun --warm results/crossover_warm_20261123_0417 --warm results/crossover_warm_20261123_0424_rerun --blockbpe results/blockbpe_20261202_0804 --weak results/weak_20261203_0947 --util results/util_20261203_1003` 產生，不要手改。

## 1. 結果對照表（train）

| 版本 | encode (ms) | total (ms) | end-to-end (ms) | speedup (total) | speedup (e2e) | tokens/s | 逐 token 一致 | 設定 |
|---|---|---|---|---|---|---|---|---|
| sequential naive | 34,464 | 38,755 | 38,755 | 1.00× | 1.00× | 3.0 M | 是（cmp） | speedup 的分母 |
| sequential heap | 52,900 | 57,217 | 57,217 | 0.68× | 0.68× | 2.1 M | 是（cmp） |  |
| OpenMP 8 threads | 4,786 | 5,809 | 5,809 | 6.67× | 6.67× | 20.3 M | 是（cmp） | guided，chunk 1024，平行 pretokenize |
| OpenMP 16 threads（HT） | 3,213 | 4,137 | 4,137 | 9.37× | 9.37× | 28.5 M | 是（cmp） | dynamic，chunk 16384，平行 pretokenize |
| CUDA | 405.7 | 1,283 | 1,529 | 30.20× | 25.34× | 91.9 M | 是（cmp） | pretokenize 在 CPU（16 threads） |


- 機器：`ws-2080ti-01`，Intel(R) Xeon(R) W-2245 CPU @ 3.90GHz（8 實體核心／16 邏輯核心），NVIDIA GeForce RTX 2080 Ti（driver 595.71.05，11264 MiB）。
- 量測時段：2026-11-22 16:41:47 – 2026-11-22 20:37:10；每段開始／結束的 1 分鐘 load average：0.10–11.10。
- 開跑前後的狀況：

```
before: 2026-11-22 16:41:44
uptime:  16:41:44 up 90 days,  5:15, 13 users,  load average: 0.10, 0.06, 0.04
who | wc -l: 1
gpu: util 0%, compute apps 0, 9 MiB used
worktree: /mnt/home/2026/shinewu/PP-BPE-m4
git rev-parse HEAD: 4c58e7136b1452856053e291aed5cc1cbd797ade
git status --porcelain:
  (end of git status)
run_m4.sh exit code: 0
after: 2026-11-22 20:37:10
uptime:  20:37:10 up 90 days,  9:11, 14 users,  load average: 5.42, 3.40, 2.63
who | wc -l: 1
gpu: util 44%, compute apps 0, 9 MiB used
worktree: /mnt/home/2026/shinewu/PP-BPE-m4
git rev-parse HEAD: 4c58e7136b1452856053e291aed5cc1cbd797ade
git status --porcelain:
  (end of git status)
```
- 重複次數：train 每項 5 次（另加 1 次暖機），表中是中位數；完整範圍在附錄的 raw 輸出。
- total = pretokenize + encode。CUDA 的 encode 包含 CPU 端的 pack、H2D、所有 kernel 與 D2H；end-to-end 另外加上 pinned memory 的配置與 text 的 pin（CUDA context 建立和 hash table 上傳是一次性成本，不計入）。
- 「逐 token 一致」：每個量測的設定在計時前都先用 `cmp` 和 `bpe_seq --algo naive` 的輸出比對（`run_m4.sh`），不一致會直接中止。
- 組員在課程 server 上量的 sequential naive（train，5 次中位數）是 total 39,053 ms（`docs/baseline-results.md` §1）。**不同機器，不能和上表直接相除。**
- 程式版本：`4c58e71 `。

## 2. 變快／變慢的因素

每一項：方向、同一台機器上的 A/B 數字、原因（初稿，待審查）、證據等級（已查證＝有量測；推斷＝理論或估算）。

### 2.1 OpenMP 多執行緒

- **方向**：變快
- **A/B**：total：1 thread 37,580 ms → 8 threads 5,809 ms（6.67×，efficiency 0.83）→ 16 threads 4,137 ms（9.37×）
- **原因**：每個 word 的 encode 互相獨立，平行度等於 word 數；沒有共享寫入，只在最後做一次 prefix sum。
- **證據等級**：已查證

### 2.2 Hyper-threading（8 → 16 threads）

- **方向**：變快，但效率下降
- **A/B**：total 5,809 → 4,137 ms（1.40×）；efficiency 0.83 → 0.58
- **原因**：超過 8 個 thread 時兩個 thread 共用一個實體核心的執行單元；encode 是 hash lookup 為主、IPC 低（約 1），所以 HT 還能填補部分 stall，但每個 thread 變慢。
- **證據等級**：已查證（數字）／推斷（原因）

### 2.3 排程開銷：dynamic、chunk 1（8 threads）

- **方向**：變慢
- **A/B**：encode 8,925 ms vs 最好的 guided/1024 4,786 ms（慢 1.86×）
- **原因**：WikiText 一個 word 約 5 bytes，encode 只要約 0.3 µs；chunk 1 時每個 word 都要原子地搶一次共用計數器，排程開銷和工作量同一個數量級。
- **證據等級**：已查證

### 2.4 Load imbalance：長 word 集中在檔案前段（mixed clustered，8 threads）

- **方向**：變慢（static、guided）
- **A/B**：imbalance（max/mean）static 7.37、guided 7.36、dynamic 1.00；encode static 3,325 ms vs dynamic 454.3 ms
- **原因**：static 把前 1/T 的 word 整段給 thread 0，而 5,000 個長 word（占 93% 的 encode 時間）都在那一段；guided 的第一塊大小約為剩餘量／T，一樣把它們包在一起。dynamic 小 chunk 才能分散。
- **證據等級**：已查證

### 2.5 平行 pretokenize（8 threads）

- **方向**：變快
- **A/B**：pretokenize 4,350 → 1,035 ms（4.20×）；total 9,141 → 5,827 ms
- **原因**：sequential pretokenize 是 Amdahl 的序列部分；在安全切點（D6）切塊後各塊獨立。加速不到 thread 數，因為各塊仍要串接、Span 陣列的 page fault 與記憶體頻寬。
- **證據等級**：已查證

### 2.6 大陣列的單執行緒補零（D24，8 threads）

- **方向**：補零讓它變慢，修正後變快
- **A/B**：修正前 → 後：pretokenize 1,366 → 1,036 ms，encode 5,147 → 4,823 ms，total 6,527 → 5,864 ms（-10.2%）
- **原因**：`std::vector<T> v(n)` 會由一個 thread 把整塊記憶體補零（train 的 Span 陣列 1.66 GB），這段是序列的；改用不初始化的 allocator 後，頁面由平行迴圈裡各 thread 第一次寫入（first-touch）。
- **證據等級**：已查證

### 2.7 每個 thread 重用 scratch buffer（不每個 word 都 malloc）

- **方向**：變快（依 8 threads 判斷）
- **A/B**：encode，無 → 有：1 threads 34,447 → 33,549 ms（-2.6%）；8 threads 5,938 → 5,278 ms（-11.1%）；16 threads 3,710 → 3,477 ms（-6.3%）
- **原因**：原本每個 word 都 `new` 一個 vector；多執行緒下 glibc malloc 的 arena／鎖與 cache 汙染讓這個成本變大。
- **證據等級**：已查證

### 2.8 heap 版（O(n log n)）取代 naive（O(n²)）

- **方向**：變慢（WikiText 上）
- **A/B**：encode naive 34,464 ms vs heap 52,900 ms（heap 慢 1.53×）
- **原因**：WikiText 平均 word 約 5 bytes，漸近複雜度用不上，heap 的配置與間接存取反而更貴；交叉點約 10 bytes（課程 server；本機約 16）。
- **證據等級**：已查證

### 2.9 GPU：一個 thread 一個 word（D8）vs 全部用 block-per-word

- **方向**：D8 變快
- **A/B**：encode 7,570 → 405.7 ms（18.66×）；kernel：block-per-word 的 k_long 6,476 ms vs thread-per-word 的 k_short 153.4 ms
- **原因**：一個 word 平均只有約 4 個 pair，block（256 threads）裡絕大多數 thread 閒置，每一輪還要多次 __syncthreads；thread-per-word 讓 2080 Ti 的 68 個 SM 同時處理數十萬個 word。
- **證據等級**：已查證

### 2.10 GPU：依 word 長度排序後再分配（D34，減少 warp divergence）

- **方向**：kernel：變快；encode 整體：變慢
- **A/B**：k_short 153.4 → 88.09 ms（-42.6%），但 CPU 排序 114.9 ms、H2D 118.8 → 170.8 ms；encode 405.7 → 512.0 ms
- **原因**：同一個 warp 裡長短不同的 word 要等最長的做完；排序後 divergence 減少。但排序在 CPU 上、order 陣列還要多傳一次，抵銷了 kernel 的收益。要划算得在 GPU 上排序或和 pack 合併。
- **證據等級**：已查證

### 2.11 Pinned vs pageable host memory

- **方向**：看情境：只跑一次時 pinned 較慢；重複處理多個輸入時 pinned 較快
- **A/B**：(a) **只跑一次**（含一次性的 pin＋配置）：end-to-end pageable 1,465 ms vs pinned 1,529 ms；pin＋配置 0.69 → 244.4 ms。(b) **重複跑**（buffer 已配置好、可重用，只剩傳輸）：H2D 128.7 → 118.8 ms，D2H 211.6 → 52.14 ms，每次省 169.4 ms
- **原因**：pageable 記憶體要先經過 driver 的 staging buffer（多一次 CPU 複製），D2H 寫到還沒被碰過的 malloc 頁面還要 page fault；pinned 可以直接 DMA。但 `cudaMallocHost`／`cudaHostRegister` 本身很貴：只跑一次時這個成本可能大於省下的傳輸時間；重複處理多個輸入時配置只做一次，每次都省下傳輸時間，pinned 才划算。
- **證據等級**：(a) 已查證；(b) 推斷——用單次執行的 H2D／D2H 代表重複執行，沒有實際量多個輸入連續處理；重複執行時 pageable 的頁面已經碰過，D2H 的 page fault 會少一些

### 2.12 GPU 只傳 uint32 offset，不傳 16 B 的 Span（D36）

- **方向**：變快
- **A/B**：實測 H2D 頻寬 8.0 GB/s（text＋offset 共 955.6 MB 用了 118.8 ms）；改傳 Span 會多傳 1,248.8 MB → 約多 155.2 ms 的 H2D
- **原因**：pretokenize 的 word 連續覆蓋整段文字，長度可由相鄰 offset 相減得到，所以只需要 4 B／word。
- **證據等級**：推斷（依實測頻寬估算）

### 2.13 Amdahl：GPU 版的 total 被 CPU pretokenize 卡住（D37）

- **方向**：限制加速
- **A/B**：CUDA total 1,283 ms 中 pretokenize 占 884.1 ms（69%）；只看 encode 是 85.0×，total 只有 30.2×
- **原因**：GPU 把 encode 壓到幾百 ms 後，剩下在 CPU 上的 pretokenize（即使已平行）成為主要時間。
- **證據等級**：已查證

### 2.14 GPU batch size

- **方向**：小 batch 變慢
- **A/B**：每段 100 個 word：encode 65,079 ms（1.8 M tokens/s） vs 整份一次：398.2 ms（296.1 M tokens/s）；每段的 GPU 時間中位數 0.062 ms
- **原因**：每一段都有固定成本（數個 kernel 啟動、兩次同步、cudaMemcpy 的延遲，約數十 µs），batch 小時無法攤銷，GPU 也填不滿。
- **證據等級**：已查證

### 2.15 輸入很小時平行版變慢（CPU／GPU 交叉點）

- **方向**：變慢（小輸入，冷啟動）；暖機後交叉點大幅下降
- **A/B**：M4 §4（粗略，下面的補量取代它的交叉區間）：757 bytes（約 166 token）：seq 0.08 ms、omp16 1.27 ms、cuda 1.55 ms。交叉點：seq 對 cuda：8.6 KB（約 1.9K token） 時 seq 快，99.7 KB（約 21.8K token） 時 cuda 快（seq 0.67 vs 1.62 ms → 6.90 vs 1.89 ms）；seq 對 omp16：8.6 KB（約 1.9K token） 時 seq 快，99.7 KB（約 21.8K token） 時 omp16 快（seq 0.67 vs 1.43 ms → 6.90 vs 3.35 ms）。token 數用 train 的比例換算（每 byte 約 0.219 token）。 補量的完整表格見附錄 H、I。
- **原因**：thread 建立（第一個 parallel region）、平行 pretokenize 的切塊與串接、H2D／kernel 啟動都是固定成本，輸入小時大於工作本身；暖機（thread team、buffer 常駐）後只剩後兩者。
- **交叉點**：「A 對 B」那一格是 B 開始比 A 快的區間（前一個量測點 A 快、下一個點 B 快）。兩次不同時分開寫。受干擾的格子不納入判斷（見下）。

| A 對 B | Task 7 冷 total | Task 8 冷 total | Task 8 冷 e2e | Task 8 暖 total | Task 8 暖 e2e |
|---|---|---|---|---|---|
| seq 對 omp8 | 14.7 KB – 19.1 KB（3.2K–4.2K token） | 14.7 KB – 19.1 KB（3.2K–4.2K token） | 14.7 KB – 19.1 KB（3.2K–4.2K token） | < 757 B（166 token） | < 757 B（166 token） |
| seq 對 omp16 | 19.1 KB – 29.3 KB（4.2K–6.4K token） | 19.1 KB – 29.3 KB（4.2K–6.4K token） | 19.1 KB – 29.3 KB（4.2K–6.4K token） | 757 B – 8.6 KB（166–1.9K token） | 757 B – 8.6 KB（166–1.9K token） |
| seq 對 cuda | 19.1 KB – 29.3 KB（4.2K–6.4K token） | run1: 19.1 KB – 29.3 KB（4.2K–6.4K token）<br>run2: 19.1 KB – 39.7 KB（4.2K–8.7K token） | run1: 39.7 KB – 49.9 KB（8.7K–10.9K token）<br>run2: 19.1 KB – 39.7 KB（4.2K–8.7K token） | 757 B – 8.6 KB（166–1.9K token） | 757 B – 8.6 KB（166–1.9K token） |
| omp8 對 omp16 | run1: 49.9 KB – 69.5 KB（10.9K–15.2K token）<br>run2: 69.5 KB – 99.7 KB（15.2K–21.8K token） | 49.9 KB – 69.5 KB（10.9K–15.2K token） | 49.9 KB – 69.5 KB（10.9K–15.2K token） | 757 B – 8.6 KB（166–1.9K token） | 757 B – 8.6 KB（166–1.9K token） |
| omp16 對 cuda | 19.1 KB – 29.3 KB（4.2K–6.4K token） | run1: 19.1 KB – 29.3 KB（4.2K–6.4K token）<br>run2: 19.1 KB – 39.7 KB（4.2K–8.7K token） | 69.5 KB – 99.7 KB（15.2K–21.8K token） | 757 B – 8.6 KB（166–1.9K token） | run1: 14.7 KB – 19.1 KB（3.2K–4.2K token）<br>run2: 8.6 KB – 14.7 KB（1.9K–3.2K token） |
| omp8 對 cuda | 29.3 KB – 39.7 KB（6.4K–8.7K token） | run1: 39.7 KB – 49.9 KB（8.7K–10.9K token）<br>run2: 19.1 KB – 39.7 KB（4.2K–8.7K token） | 69.5 KB – 99.7 KB（15.2K–21.8K token） | 757 B – 8.6 KB（166–1.9K token） | 8.6 KB – 14.7 KB（1.9K–3.2K token） |

- Task 7：M4 的點加上 15–70 KB，run1 `results/crossover_20261123_0406`、run2 `results/crossover_20261123_0412_rerun`；兩次並列（D46）。受干擾的格子：run1 39.7 KB omp16（38.45 ms）、run2 69.5 KB cuda（12.04 ms）。
- Task 8：run1 `results/crossover_warm_20261123_0417`、run2 `results/crossover_warm_20261123_0424_rerun`。受干擾的格子：run1 8.6 KB omp16 cold total（37.93 ms）、run1 8.6 KB omp16 cold e2e（37.93 ms）、run1 49.9 KB cuda warm total（17.52 ms）、run1 49.9 KB cuda warm e2e（17.70 ms）、run2 29.3 KB cuda cold total（18.27 ms）、run2 29.3 KB cuda cold e2e（20.05 ms）。
- **暖機的效果**：757 B（約 166 token） 的 pretokenize（冷 → 暖，兩次中位數的中位數）是 omp8 0.65 → 0.01 ms、omp16 1.15 → 0.02 ms、cuda 1.34 → 0.02 ms。冷啟動的固定成本主要是第一個 parallel region 建立 OpenMP thread team。omp16 開始比 omp8 快的區間：冷 49.9 KB – 69.5 KB（10.9K–15.2K token），暖 757 B – 8.6 KB（166–1.9K token）（total）。
- warm 的定義：同一個 process 先把同一份輸入完整跑一次不計時，計時第二次（`--warm`；seq 用 `bin/bpe_seq_warm`）。CUDA 的 warm end-to-end = total + pin（每次 encode 都重新 `cudaHostRegister` 輸入）+ alloc（device 與 pinned buffer 沿用，所以是 0）；不含 context 和 hash table。warm 的輸入已在 cache 裡，對伺服器來說是樂觀的估計。
- **16 threads 的雙峰（D47）**：同一個設定的單次執行要嘛接近正常值，要嘛慢 15–40 ms，中間很少；多出來的時間落在同步點（parallel pretokenize 的 concat、encode 的 scan）。≤ 200 KB 的單次執行中超過該格參考值（各次中位數的最小值）2 倍的比例：seq 11/1080（1.0%）、omp8 1/1080（0.1%）、omp16 171/1080（15.8%）、cuda 218/1080（20.2%）。原因（**推斷**）：機器上有間歇性的其他負載，16 threads 用滿所有 logical CPU，只要一個 thread 被換下，barrier 就要等一個 time slice；cuda 版的 pretokenize 也是 16 threads，所以也會中。因此 omp8 的單次執行比 omp16 穩（尖峰少），表中以中位數為準並標出受干擾的格子。「小輸入時 omp8 比 omp16 快」只在冷啟動成立（冷 total 的交叉 49.9 KB – 69.5 KB（10.9K–15.2K token））；暖機後 8.6 KB 起 omp16 就比較快（交叉在 757 B – 8.6 KB（166–1.9K token）），差別來自建立 16 個 thread 的 team。
- **證據等級**：已查證

### 2.16 BlockBPE kernel 對照（同一條 pipeline，只換 merge kernel）

- **方向**：hybrid 較快（短 word 為主時差距最大）
- **A/B**：train：kernel 時間 hybrid 136 ms、最佳 blockbpe（block 128）3,483 ms（25.5 倍慢）；total 1,290 → 5,422 ms，end-to-end 1,530 → 5,653 ms。kernel 時間 hybrid 較快：train, clustered, shuffled, words_4, words_16, words_1024, words_4096；blockbpe 較快：words_64；其餘平手。全部 45 個設定逐 token 一致（`cmp`）。
- **原因**：同一支 `bin/bpe_cuda`、同一條 pipeline（regex pretokenize、pack、H2D、scan、compact、D2H），只換 merge kernel（`--kernel hybrid|blockbpe`）。原 BlockBPE 沒有 regex pretokenize（整段 byte 每 2048 token 硬切），輸出和 GPT-2 不同，這裡保留我們的 pretokenize 才能用 `cmp` 驗證（`docs/blockbpe.md`）。差異來自兩點：(1) 短 word：hybrid 用一個 thread 處理一個 word（`k_short`），blockbpe 一個 word 佔一整個 block，5 byte 左右的 word 只有幾個 thread 有事做，其餘閒置，且每輪都有 `__syncthreads` 與 tree reduction；(2) 長 word：hybrid 的 `k_long` 每輪把最小 rank pair 的所有出現位置一起 merge（block prefix scan 壓縮），blockbpe 每輪只 merge 最左邊一個，所以輪數較多（表中「merge 輪數」）。
- 量測：`results/blockbpe_20261202_0804`，2026-12-02 08:04:15 – 2026-12-02 08:13:14，開跑時 load 0.04、GPU 閒置（`conditions.txt`）；程式版本 `f27f860`；每個設定 1 次暖機後量 5 次，取中位數。
- **kernel 時間**（`stage gpu` 的 k_short + k_long，ms，中位數；blockbpe 的時間記在 k_long 欄）。「word 數」括號內是 hybrid 送進 `k_long` 的長 word（> 64 bytes）數；「merge 輪數」hybrid 只計 `k_long`（長 word），短 word 在 `k_short` 由單一 thread 依序 merge、不計輪數，所以 train、words_4／16 的 hybrid 輪數很小或是 0，只有全是長 word 的 words_64 以後兩邊可直接比：

| 輸入 | word 數（>64 B） | hybrid | blockbpe 128 | blockbpe 256 | blockbpe 512 | blockbpe 1024 | 最佳 blockbpe ÷ hybrid | merge 輪數 hybrid k_long / blockbpe | kernel 較快 |
|---|---|---|---|---|---|---|---|---|---|
| train（WikiText-103） | 104,066,999（8 長） | 136 | 3,483 | 3,962 | 6,949 | 16,306 | 25.53× | 188 / 421,375,409 | hybrid |
| mixed clustered | 751,690（5,000 長） | 36.13 | 70.81 | 70.65 | 93.50 | 191 | 1.96× | 813,848 / 4,448,114 | hybrid |
| mixed shuffled | 751,690（5,000 長） | 35.63 | 75.40 | 75.86 | 93.83 | 192 | 2.12× | 813,848 / 4,448,114 | hybrid |
| words_4 | 52,428（0 長） | 0.04 | 1.84 | 1.79 | 3.18 | 7.38 | 44.75× | 0 / 157,715 | hybrid |
| words_16 | 15,420（0 長） | 0.20 | 1.81 | 2.15 | 3.21 | 8.27 | 9.05× | 0 / 175,611 | hybrid |
| words_64 | 4,032（4,031 長） | 3.48 | 1.87 | 2.09 | 3.66 | 8.29 | 0.54× | 160,836 / 181,580 | blockbpe 128 |
| words_256 | 1,020（1,020 長） | 3.31 | 3.70 | 3.26 | 4.55 | 8.56 | 0.98× | 122,855 / 183,161 | 平手（差 < 5%） |
| words_1024 | 255（255 長） | 4.92 | 12.15 | 8.37 | 7.66 | 14.09 | 1.56× | 80,849 / 183,064 | hybrid |
| words_4096 | 63（63 長） | 22.35 | 86.25 | 59.73 | 43.72 | 32.07 | 1.43× | 47,897 / 180,890 | hybrid |

- kernel 時間是 GPU 計時，不受 CPU 干擾；同一設定 5 次之間最大／最小比最多 1.29（只算 > 0.5 ms 的設定）。
- **block 大小**：各輸入 kernel 最快的 block 是 train 128、clustered 256、shuffled 128、words_4 256、words_16 128、words_64 128、words_256 256、words_1024 512、words_4096 1024（已查證）。短 word 為主時 128／256 最快，512、1024 明顯變慢：一個 word 只用到幾個 thread，block 越大閒置越多、reduction 層數越多，每個 SM 同時能放的 block 也越少（推斷）。word 越長，最快的 block 越大：每輪要查的 pair 數約等於 word 長度，thread 要夠多才分得開（推斷）。
- **words_64 blockbpe 較快**（推斷）：這組幾乎全是 65 byte 左右的長 word，hybrid 的 `k_long` 固定 256 threads，每輪除了 min-reduction 還要做一次 block prefix scan；blockbpe 每輪只做 reduction 加一次左移。word 短時 hybrid「一輪 merge 多個」省下的輪數不多（輪數比見表），每輪固定成本較高的一方就輸了；word 越長省下的輪數越多（words_4096：47,897 vs 180,890，3.8 倍），優勢就回到 hybrid。
- **受干擾的格子**（CPU 端；和 Task 7/8 一樣的 16-thread 尖峰，原因為推斷）：words_4 hybrid（pretokenize 15.73 vs 最低 2.01 ms）；words_256 bbpe256（pretokenize 3.93 vs 最低 1.71 ms）。這些格子的 pretokenize、encode（含 CPU 端 pack）、total 不可比，kernel 時間不受影響。下表以 ⚠ 標示。
- encode／total／end-to-end（ms，中位數；含 CPU 端 pretokenize 與 pack，小輸入受 CPU 干擾影響）：

| 輸入 | kernel | pretokenize | encode | total | end-to-end | tokens |
|---|---|---|---|---|---|---|
| train（WikiText-103） | hybrid | 902 | 392 | 1,290 | 1,530 | 117,920,140 |
| train（WikiText-103） | blockbpe 128 | 872 | 4,549 | 5,422 | 5,653 | 117,920,140 |
| train（WikiText-103） | blockbpe 256 | 876 | 5,004 | 5,890 | 6,123 | 117,920,140 |
| train（WikiText-103） | blockbpe 512 | 876 | 8,013 | 8,889 | 9,123 | 117,920,140 |
| train（WikiText-103） | blockbpe 1024 | 888 | 17,370 | 18,258 | 18,491 | 117,920,140 |
| mixed clustered | hybrid | 19.77 | 38.57 | 58.34 | 62.08 | 1,450,508 |
| mixed clustered | blockbpe 128 | 18.95 | 80.92 | 100 | 105 | 1,450,508 |
| mixed clustered | blockbpe 256 | 18.33 | 80.58 | 99.29 | 103 | 1,450,508 |
| mixed clustered | blockbpe 512 | 20.23 | 103 | 123 | 127 | 1,450,508 |
| mixed clustered | blockbpe 1024 | 19.40 | 201 | 220 | 225 | 1,450,508 |
| mixed shuffled | hybrid | 16.62 | 39.07 | 54.90 | 60.29 | 1,450,508 |
| mixed shuffled | blockbpe 128 | 15.73 | 84.60 | 106 | 110 | 1,450,508 |
| mixed shuffled | blockbpe 256 | 15.87 | 88.04 | 108 | 112 | 1,450,508 |
| mixed shuffled | blockbpe 512 | 16.58 | 103 | 120 | 124 | 1,450,508 |
| mixed shuffled | blockbpe 1024 | 16.07 | 202 | 218 | 222 | 1,450,508 |
| words_4 | hybrid | 15.73 ⚠ | 4.97 | 20.56 | 22.04 | 104,424 |
| words_4 | blockbpe 128 | 2.35 | 2.63 | 4.95 | 7.92 | 104,424 |
| words_4 | blockbpe 256 | 2.10 | 2.52 | 4.57 | 5.60 | 104,424 |
| words_4 | blockbpe 512 | 2.03 | 4.32 | 6.35 | 7.32 | 104,424 |
| words_4 | blockbpe 1024 | 2.01 | 8.11 | 10.12 | 11.13 | 104,424 |
| words_16 | hybrid | 1.85 | 0.35 | 2.19 | 3.15 | 86,528 |
| words_16 | blockbpe 128 | 1.90 | 2.14 | 4.04 | 5.11 | 86,528 |
| words_16 | blockbpe 256 | 1.88 | 2.48 | 4.30 | 5.29 | 86,528 |
| words_16 | blockbpe 512 | 1.90 | 3.54 | 5.44 | 6.39 | 86,528 |
| words_16 | blockbpe 1024 | 1.80 | 8.61 | 10.45 | 11.41 | 86,528 |
| words_64 | hybrid | 1.74 | 3.67 | 5.38 | 6.35 | 80,499 |
| words_64 | blockbpe 128 | 1.73 | 2.06 | 3.79 | 4.73 | 80,499 |
| words_64 | blockbpe 256 | 1.78 | 2.28 | 4.06 | 5.04 | 80,499 |
| words_64 | blockbpe 512 | 1.77 | 3.85 | 5.61 | 6.56 | 80,499 |
| words_64 | blockbpe 1024 | 1.87 | 9.52 | 11.37 | 12.57 | 80,499 |
| words_256 | hybrid | 1.73 | 3.92 | 5.60 | 6.50 | 78,978 |
| words_256 | blockbpe 128 | 1.76 | 4.11 | 5.87 | 8.71 | 78,978 |
| words_256 | blockbpe 256 | 3.93 ⚠ | 3.44 | 7.45 | 9.04 | 78,978 |
| words_256 | blockbpe 512 | 1.71 | 4.72 | 6.43 | 7.36 | 78,978 |
| words_256 | blockbpe 1024 | 1.75 | 8.73 | 10.48 | 11.51 | 78,978 |
| words_1024 | hybrid | 2.20 | 5.18 | 7.28 | 8.24 | 78,310 |
| words_1024 | blockbpe 128 | 2.57 | 12.40 | 15.46 | 16.39 | 78,310 |
| words_1024 | blockbpe 256 | 1.58 | 8.60 | 10.18 | 11.11 | 78,310 |
| words_1024 | blockbpe 512 | 2.10 | 7.92 | 10.86 | 13.72 | 78,310 |
| words_1024 | blockbpe 1024 | 1.70 | 14.34 | 16.13 | 17.06 | 78,310 |
| words_4096 | hybrid | 1.65 | 22.60 | 24.26 | 25.23 | 77,220 |
| words_4096 | blockbpe 128 | 1.73 | 86.49 | 88.20 | 89.19 | 77,220 |
| words_4096 | blockbpe 256 | 1.80 | 59.98 | 61.74 | 62.75 | 77,220 |
| words_4096 | blockbpe 512 | 1.70 | 44.01 | 45.72 | 46.71 | 77,220 |
| words_4096 | blockbpe 1024 | 2.15 | 32.34 | 34.80 | 36.54 | 77,220 |

- 完整表格見附錄 J。
- **證據等級**：已查證（數字、輪數）／推斷（block 大小與 words_64 的原因）

### 2.17 Weak scaling（每個 thread 固定約 32 MiB）

- **方向**：變慢：8 threads 的 weak efficiency 0.81，16 threads 0.57；和 strong scaling（0.83、0.58）相近
- **A/B**：每個 thread 約 32 MiB。T = 1 → 8 threads：total 2,291 → 2,846 ms，weak efficiency **0.81**（pretokenize 0.49、encode 0.87）；16 threads（hyper-threading）：0.57（pretokenize 0.29、encode 0.64）。strong scaling 同樣 thread 數：8 threads 0.83、16 threads 0.58。全部 10 個設定逐 token 一致（`cmp`）。
- **原因**：(1) **效率比例上，pretokenize 掉得多**（8 threads：0.49 vs encode 0.87），但它只占 total 的一小部分；**以毫秒算，1 → 8 threads 多出的 550 ms 中 pretokenize 249、encode 301，兩者差不多**；8 → 16（hyper-threading）多出的 1,199 ms 中 encode 占 842（已查證）。(2) pretokenize：T = 1 時 `--pretok par` 走循序的 `Tokenizer::pretokenize`（`main_omp.cpp` 在 threads > 1 才平行），T ≥ 2 才有切塊、複製與串接，所以 T = 2 就降到 0.68（已查證：分段時間）；之後平行段與串接都隨總輸入變大而變慢：兩者都是大量記憶體配置與第一次寫入（每塊的字串複製、各 thread 的 Span vector 成長、串接的大陣列），推測受限於共用的記憶體頻寬與 page fault 處理（推斷）。(3) encode：工作量在各 thread 之間平均（raw 的 `thread` 行，最慢 ÷ 最快 ≤ 1.04，已查證），但每個 thread 編碼同樣 32 MiB 的時間從 2,017 ms 變成 8 threads 的 2,299 ms（+14%）、16 threads 的 3,090 ms（+53%）（已查證）。8 threads 時的變慢推測來自共用的 L3／記憶體頻寬與多核心同時運作時較低的 turbo 頻率（推斷）；16 threads 時兩個 thread 共用一個實體核心（§2.2，已查證）。(4) 和 strong scaling 相近，因為效率損失主要不是循序部分（Amdahl）造成的，而是每個 thread 的速度下降；weak scaling 增加的是每 thread 不變的工作，不能消除這種損失（推斷）。
- 量測：`results/weak_20261203_0947`，2026-12-03 09:47:28 – 2026-12-03 09:53:20，開跑時 load 0.52、GPU 閒置（`conditions.txt`）；程式版本 `9547175`；每個設定 1 次暖機後量 5 次，取中位數。
- 輸入：WikiText-103 train 的前 T × 32 MiB，在之後第一個換行處切斷（檔案不 commit，由 `scripts/run_weak.sh` 產生）。全部用 `bin/bpe_omp --pretok par --scratch on`；「§2.1 的 schedule」是 M4 掃描中該 thread 數 total 最低的組合，「固定 dynamic 16384」是排除 schedule 變化的對照組。weak efficiency = t(1) ÷ t(T)（同一組內），理想是 1。

| 組 | T（threads） | schedule／chunk | 輸入 | tokens | pretokenize (ms) | encode (ms) | total (ms) | weak eff. pretok | weak eff. encode | weak eff. total | strong eff. total（§2.1） |
|---|---|---|---|---|---|---|---|---|---|---|---|
| §2.1 的 schedule | 1 | static 預設 | 32.0 MiB | 7,347,693 | 243 | 2,051 | 2,291 | 1.00 | 1.00 | **1.00** | 1.03 |
| §2.1 的 schedule | 2 | guided 1024 | 64.0 MiB | 14,691,462 | 359 | 2,163 | 2,532 | 0.68 | 0.95 | **0.90** | 0.94 |
| §2.1 的 schedule | 4 | dynamic 16384 | 128.0 MiB | 29,350,572 | 392 | 2,123 | 2,525 | 0.62 | 0.97 | **0.91** | 0.94 |
| §2.1 的 schedule | 8 | guided 1024 | 256.0 MiB | 58,724,351 | 492 | 2,352 | 2,846 | 0.49 | 0.87 | **0.81** | 0.83 |
| §2.1 的 schedule | 16 | dynamic 16384 | 512.0 MiB | 117,388,147 | 849 | 3,194 | 4,039 | 0.29 | 0.64 | **0.57** | 0.58 |
| 固定 dynamic 16384 | 1 | dynamic 16384 | 32.0 MiB | 7,347,693 | 245 | 2,054 | 2,299 | 1.00 | 1.00 | **1.00** | 1.03 |
| 固定 dynamic 16384 | 2 | dynamic 16384 | 64.0 MiB | 14,691,462 | 352 | 2,173 | 2,530 | 0.70 | 0.95 | **0.91** | 0.94 |
| 固定 dynamic 16384 | 4 | dynamic 16384 | 128.0 MiB | 29,350,572 | 388 | 2,118 | 2,513 | 0.63 | 0.97 | **0.91** | 0.94 |
| 固定 dynamic 16384 | 8 | dynamic 16384 | 256.0 MiB | 58,724,351 | 502 | 2,341 | 2,846 | 0.49 | 0.88 | **0.81** | 0.83 |
| 固定 dynamic 16384 | 16 | dynamic 16384 | 512.0 MiB | 117,388,147 | 855 | 3,142 | 4,023 | 0.29 | 0.65 | **0.57** | 0.58 |

- 沒有受干擾的格子：10 個設定 × 5 次中，total 超過同設定最小值 2 倍的有 0 次。
- 兩組的 total 最多差 0.5%：weak scaling 的效率下降和 schedule 的選擇無關（已查證）。
- **分段時間**（§2.1 的 schedule 組，ms，中位數；`stage pretok`／`stage encode` 行）。pretokenize 的「平行段」是平行 region 的 wall time（每塊先複製成一個字串，再跑 regex），「串接」是各 thread 把自己那塊的 word 平行複製進同一個大陣列（第一次寫入這些 page）；encode 的 phase1 是每個 thread 編碼自己的 word：

| T | pretokenize | 平行段 | 串接 | encode | phase1 | scan | resize+copy |
|---|---|---|---|---|---|---|---|
| 1 | 243 | —（循序 pretokenize） | —（循序 pretokenize） | 2,051 | 2,017 | 6.23 | 27.68 |
| 2 | 359 | 299 | 51.71 | 2,163 | 2,127 | 7.34 | 29.09 |
| 4 | 392 | 313 | 64.14 | 2,123 | 2,083 | 10.54 | 29.20 |
| 8 | 492 | 379 | 85.73 | 2,352 | 2,299 | 19.32 | 34.14 |
| 16 | 849 | 613 | 174 | 3,194 | 3,090 | 40.87 | 63.98 |

- 完整表格見附錄 K。
- **證據等級**：已查證（數字、分段時間）／推斷（記憶體頻寬、turbo 頻率）

### 2.18 Thread 使用率（每個 thread 有多少時間在做事、閒置在哪裡）

- **方向**：使用率高；損失主要不是閒置，而是每個 thread 變慢（Task 10）
- **A/B**：整個 process（train，含讀檔）：OpenMP 8 threads 平均 6.62 個核心在跑（使用率 0.83），16 threads 12.03（0.75），CUDA 5.03。程式計時區間內（trace）：8 threads 0.98、16 threads 0.97；encode 迴圈 1.00／1.00。mixed clustered 8 threads 的 encode：static 使用率 0.14（3,288 ms）→ dynamic 64 1.00（446 ms）。GPU k_short（train）lane 使用率：未排序 0.39，依長度排序 0.99（以 merge 迴圈次數計）。
- **原因**：(1) **train 上 thread 幾乎都在做事**：8 threads 的計時區間內只有 2% 是閒置（已查證）。閒置主要在兩處：pretokenize 各塊（占閒置的 41%）是每個 thread 固定一塊，各塊 byte 數相同但內容不同，最快的一塊比最慢的少約 20%，沒有負載平衡（已查證：trace）；「其他循序段」（50%）是 pretokenize 結束時 master 釋放各塊的 Span 陣列（約 1.66 GB，約 60 ms，其他 thread 等它；已查證：附錄 L 的小實驗 B）。encode 迴圈的 barrier 等待幾乎是 0。(2) **效率損失不是閒置**：CPU 總時間（user + sys）從 1 thread 的 37.9 s 增加到 8 threads 的 46.3 s、16 threads 的 62.9 s（已查證），同樣的工作花了更多 CPU 時間，也就是每個 thread 變慢；這和 Task 10 的 weak scaling 結論一致（原因：共用的 L3／記憶體頻寬、hyper-threading，推斷）。整個 process 的使用率（8 threads 0.83）比計時區間內低，是因為 wall 還包含循序的載入 vocab 與讀檔（約 1.3 s）。(3) **long word 集中時 static 會讓多數 thread 閒置**：mixed clustered 的 5,000 個長 word 都落在同一段，static 把它們分給同一個 thread，其他 thread 很快做完就等（已查證：時間軸圖）；dynamic 64 把它們分散，使用率接近 1。(4) **GPU**：k_short 一個 thread 一個 word，同一個 warp 的 32 個 word 長度不同，merge 迴圈次數不同，短的先做完就閒置，要等最長的（lane 使用率約 0.39，以查詢次數算約 0.23）；依長度排序後同一個 warp 的 word 長度相同，使用率接近 1（已查證：重算）。這和 M4 實測 k_short 變快一致，但排序本身的成本比省下的多（D34）。k_long 在 words_64 時每輪只有約 40 個 thread 有 pair 可查（0.16），words_4096 時 256 個全滿（已查證：重算）；這也是 Task 9 中 words_64 輸給 blockbpe 128 的原因之一（推斷）。(5) **trace 的額外成本**：train 上 trace 開反而快 2–3%。小實驗 A（附錄 L）查證這是 heap 位置造成的：`tbuf`（各 thread 輸出 buffer 的 vector 標頭，24 bytes 一個，在 encode 迴圈中每次 push_back 都會寫）有 false sharing，trace 的配置讓這個陣列換了 cache line 對齊；把每個標頭補滿一條 cache line 後，trace 開關差距 ≤ 1.5%，而且 encode 迴圈快約 7%。trace 本身沒有可量到的成本。
- 量測：`results/util_20261203_1003`，2026-12-03 10:03:02 – 2026-12-03 10:14:57，開跑時 load 0.31、GPU 閒置（`conditions.txt`）；程式版本 `81403d5`。沒有 perf（`perf_event_paranoid` = 4）也沒有 ncu／nsys，所以用下面三種方法；全部設定計時前都先 `cmp`（全部一致）。
- **(1) 整個 process 的 CPU 使用率**（`/usr/bin/time -f "%e %U %S"`，train，1 次暖機後 3 次的中位數）。平均同時在跑的核心數 = (user + sys) ÷ wall，使用率 = 它 ÷ T。wall 包含程式計時區間（total）以外的部分：載入 vocab／merges、讀 539 MB 的檔案、CUDA 的 context 建立與 hash table 上傳，這段大多是循序的，所以使用率會被它拉低；表中最後一欄列出這段的長度：

| 版本 | schedule | wall (s) | user (s) | sys (s) | 平均核心數 | 使用率 | 其中 total (s) | total 以外 (s) |
|---|---|---|---|---|---|---|---|---|
| OpenMP 1 | static 預設 | 37.95 | 35.59 | 2.33 | 1.00 | **1.00** | 36.74 | 1.21 |
| OpenMP 2 | guided 1024 | 21.42 | 38.24 | 3.22 | 1.94 | **0.97** | 20.17 | 1.25 |
| OpenMP 4 | dynamic 16384 | 11.31 | 37.71 | 3.35 | 3.64 | **0.91** | 10.06 | 1.25 |
| OpenMP 8 | guided 1024 | 7.02 | 42.34 | 3.98 | 6.62 | **0.83** | 5.74 | 1.28 |
| OpenMP 16 | dynamic 16384 | 5.23 | 57.14 | 5.73 | 12.03 | **0.75** | 4.00 | 1.23 |
| CUDA（預設） | — | 3.00 | 9.43 | 5.70 | 5.03 | 0.31（÷16） | 1.25 | 1.75 |

- **(2) 各階段的使用率：train，8 threads（guided 1024）**（`--thread-trace`，5 次的中位數；使用率 = Σ 各 thread 忙碌時間 ÷ (T × 該階段 wall)，閒置 = T × wall − Σ 忙碌，也就是等 barrier 或還沒開始的時間）：

| 階段 | wall (ms) | 使用率 | 閒置 thread·ms | 占全部閒置 |
|---|---|---|---|---|
| pretokenize 各塊 | 769 | 0.94 | 344 | 41% |
| 配置（循序） | 0.02 | 0.12 | 0.11 | 0% |
| 串接 | 173 | 0.96 | 59.72 | 7% |
| encode 配置（循序） | 0.02 | 0.12 | 0.14 | 0% |
| encode 迴圈 | 4,445 | 1.00 | 2.00 | 0% |
| scan（兩趟） | 39.30 | 0.99 | 4.40 | 1% |
| 輸出配置（循序） | 0.02 | 0.12 | 0.15 | 0% |
| copy（寫出） | 67.30 | 0.99 | 4.48 | 1% |
| 其他循序段 | 59.74 | 0.12 | 418 | 50% |
| **全部** | 5,551 | **0.98** | 834 | 100% |

- **(2) 各階段的使用率：train，16 threads（dynamic 16384）**（`--thread-trace`，5 次的中位數；使用率 = Σ 各 thread 忙碌時間 ÷ (T × 該階段 wall)，閒置 = T × wall − Σ 忙碌，也就是等 barrier 或還沒開始的時間）：

| 階段 | wall (ms) | 使用率 | 閒置 thread·ms | 占全部閒置 |
|---|---|---|---|---|
| pretokenize 各塊 | 612 | 0.91 | 910 | 47% |
| 配置（循序） | 0.02 | 0.06 | 0.26 | 0% |
| 串接 | 171 | 0.98 | 53.37 | 3% |
| encode 配置（循序） | 0.02 | 0.06 | 0.31 | 0% |
| encode 迴圈 | 2,963 | 1.00 | 45.03 | 2% |
| scan（兩趟） | 40.18 | 0.98 | 11.71 | 1% |
| 輸出配置（循序） | 0.02 | 0.06 | 0.34 | 0% |
| copy（寫出） | 64.27 | 0.98 | 24.57 | 1% |
| 其他循序段 | 58.08 | 0.06 | 871 | 45% |
| **全部** | 3,926 | **0.97** | 1,917 | 100% |

- **mixed clustered（長 word 集中在一段），8 threads：static vs dynamic 64**（中位數）：

| 階段 | static wall (ms) | static 使用率 | dynamic 64 wall (ms) | dynamic 64 使用率 |
|---|---|---|---|---|
| pretokenize 各塊 | 19.83 | 0.66 | 19.43 | 0.66 |
| 串接 | 1.92 | 0.63 | 2.01 | 0.60 |
| encode 迴圈 | 3,288 | 0.14 | 446 | 1.00 |
| scan（兩趟） | 0.39 | 0.68 | 0.10 | 0.89 |
| copy（寫出） | 1.54 | 0.95 | 1.24 | 0.43 |
| **全部** | 3,312 | 0.14 | 469 | 0.98 |

- **trace 的額外成本**（同一設定 trace 關／開交替各量 5 次，total 中位數；要求 ≤ 2%）：

| 設定 | 次數 | total 關 (ms) | total 開 (ms) | 差 |
|---|---|---|---|---|
| train，8 threads（guided 1024） | 5 | 5,710 | 5,551 | -2.80% |
| train，16 threads（dynamic 16384） | 5 | 4,013 | 3,926 | -2.15% |
| mixed clustered，8 threads，static | 5 | 3,278 | 3,312 | +1.05% |
| mixed clustered，8 threads，dynamic 64 | 5 | 467 | 469 | +0.29% |

- 時間軸圖（每個 thread 一列，色塊是忙碌，空白是等 barrier／閒置；畫的是 total 為中位數的那一次）：[`gantt_clustered8.svg`](../results/util_20261203_1003/gantt_clustered8.svg)、[`gantt_train16.svg`](../results/util_20261203_1003/gantt_train16.svg)、[`gantt_train8.svg`](../results/util_20261203_1003/gantt_train8.svg)。

![gantt_train8](../results/util_20261203_1003/gantt_train8.png)


![gantt_clustered8](../results/util_20261203_1003/gantt_clustered8.png)

- **(3) GPU 的 lane 使用率**（不是硬體量到的 warp execution efficiency，而是「lane 有沒有工作」的比例：用 `bin/util_gpu_lanes` 在 CPU 上照 kernel 的迴圈重跑一遍，算出每個 GPU thread 的工作量）。k_short：warp = launch 順序上連續 32 個 word，使用率 = Σ lane 工作 ÷ (32 × 最大 lane 工作)，以 32 × 最大值加權平均；工作量用兩種算法：merge 迴圈次數（題目定義）／hash 查詢次數（每輪查 n − 1 個 pair，較接近實際時間）。排序 = D34 的 `--sort length`。k_long：每輪查 pair 的迴圈中有 pair 可查的 thread 數 ÷ 256。重跑的 merge 結果和 `encode_word` 逐 word 比對（最後一欄），長 word 的輪數也和 GPU 回報的 `long rounds` 相同（GPU 不計最後一輪找不到 pair 的那次，差值正好是長 word 數）。

| 輸入 | 短／長 word | k_short 未排序（次數／查詢） | k_short 排序 | k_long active threads | 不一致 word 數 |
|---|---|---|---|---|---|
| train | 104,066,991 / 8 | 0.39 / 0.23 | 0.99 / 0.99 | 0.17（平均 43 / 256） | 0 |
| clustered | 746,690 / 5,000 | 0.39 / 0.23 | 0.99 / 0.99 | 0.75（平均 191 / 256） | 0 |
| words_64 | 1 / 4,031 | 0.03 / 0.03 | 0.03 / 0.03 | 0.16（平均 40 / 256） | 0 |
| words_4096 | 0 / 63 | — | — | 1.00（平均 256 / 256） | 0 |

- 對照實測（M4 `cuda.csv`，train）：k_short 未排序 153 ms、排序 88.09 ms（1.74 倍）；但排序本身（CPU）115 ms，加上 H2D 多傳 order 陣列，encode 反而從 406 變成 512 ms（§2 的 D34）。
- 完整表格見附錄 L。
- **證據等級**：已查證（/usr/bin/time、trace、重算、附錄 L 的兩個小實驗）／推斷（每個 thread 變慢的硬體原因）

## 附錄

### A. 量測條件

```
date: 2026-11-22 16:41:47   host: ws-2080ti-01   quick: 0
git: 4c58e71 
Architecture:                            x86_64
CPU op-mode(s):                          32-bit, 64-bit
Address sizes:                           46 bits physical, 48 bits virtual
Byte Order:                              Little Endian
CPU(s):                                  16
On-line CPU(s) list:                     0-15
Vendor ID:                               GenuineIntel
Model name:                              Intel(R) Xeon(R) W-2245 CPU @ 3.90GHz
CPU family:                              6
Model:                                   85
Thread(s) per core:                      2
Core(s) per socket:                      8
Socket(s):                               1
Stepping:                                7
CPU(s) scaling MHz:                      32%
CPU max MHz:                             4700.0000
CPU min MHz:                             1200.0000
BogoMIPS:                                7799.87
Flags:                                   fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush dts acpi mmx fxsr sse sse2 ss ht tm pbe syscall nx pdpe1gb rdtscp lm constant_tsc art arch_perfmon pebs bts rep_good nopl xtopology nonstop_tsc cpuid aperfmperf pni pclmulqdq dtes64 monitor ds_cpl vmx smx est tm2 ssse3 sdbg fma cx16 xtpr pdcm pcid dca sse4_1 sse4_2 x2apic movbe popcnt tsc_deadline_timer aes xsave avx f16c rdrand lahf_lm abm 3dnowprefetch cpuid_fault epb cat_l3 cdp_l3 intel_ppin ssbd mba ibrs ibpb stibp ibrs_enhanced tpr_shadow flexpriority ept vpid ept_ad fsgsbase tsc_adjust bmi1 avx2 smep bmi2 erms invpcid cqm mpx rdt_a avx512f avx512dq rdseed adx smap clflushopt clwb intel_pt avx512cd avx512bw avx512vl xsaveopt xsavec xgetbv1 xsaves cqm_llc cqm_occup_llc cqm_mbm_total cqm_mbm_local dtherm ida arat pln pts hwp hwp_act_window hwp_epp hwp_pkg_req vnmi avx512_vnni md_clear flush_l1d arch_capabilities ibpb_exit_to_user
Virtualization:                          VT-x
L1d cache:                               256 KiB (8 instances)
L1i cache:                               256 KiB (8 instances)
L2 cache:                                8 MiB (8 instances)
L3 cache:                                16.5 MiB (1 instance)
NUMA node(s):                            1
physical cores: 8   nproc: 16
               total        used        free      shared  buff/cache   available
Mem:              31           6           9           0          16          24
Swap:              0           0           0
name, driver_version, memory.total [MiB], clocks.max.sm [MHz], compute_cap
NVIDIA GeForce RTX 2080 Ti, 595.71.05, 11264 MiB, 2100 MHz, 7.5
g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
Cuda compilation tools, release 12.9, V12.9.86
Build cuda_12.9.r12.9/compiler.36037853_0
users logged in: 1
```

GPU hash table：

```
selftest   : 50000 hits + 50000 misses looked up on the GPU, 0 errors
hash table : 131072 slots, 50000 entries, load 0.381, max probe 14, avg probes hit 1.311 / miss 1.807
```

linear probing 的理論值（α = 0.381）：命中 ½(1+1/(1−α)) = 1.308、未命中 ½(1+1/(1−α)²) = 1.806。

### B. sequential（seq.csv）

| input | algo | runs | pretok_ms | encode_ms | total_ms |
|---|---|---|---|---|---|
| test | naive | 20 | 8.93 | 80.44 | 89.38 |
| test | heap | 20 | 8.985 | 123.94 | 132.85 |
| train | naive | 5 | 4311.16 | 34463.9 | 38755.3 |
| train | heap | 5 | 4317.13 | 52899.7 | 57216.8 |

### C. OpenMP 掃描（omp_main.csv）

| threads | schedule | chunk | pretok_ms | encode_ms | total_ms | imbalance | speedup | efficiency |
|---|---|---|---|---|---|---|---|---|
| 1 | static | 0 | 4339.95 | 33264.8 | 37579.9 | 1 | 1.03 | 1.03 |
| 1 | static | 64 | 4319.81 | 33400.9 | 37713.4 | 1 | 1.026 | 1.026 |
| 1 | static | 1024 | 4342.1 | 33378.9 | 37708.7 | 1 | 1.027 | 1.027 |
| 1 | static | 16384 | 4337.28 | 33449.2 | 37776.5 | 1 | 1.025 | 1.025 |
| 1 | dynamic | 0 | 4337.63 | 35505.8 | 39836.8 | 1 | 0.972 | 0.972 |
| 1 | dynamic | 64 | 4366.27 | 33461.4 | 37827.3 | 1 | 1.023 | 1.023 |
| 1 | dynamic | 1024 | 4339.27 | 33421.7 | 37783 | 1 | 1.025 | 1.025 |
| 1 | dynamic | 16384 | 4358.54 | 33468 | 37807.5 | 1 | 1.024 | 1.024 |
| 1 | guided | 0 | 4332.49 | 33412.1 | 37730.8 | 1 | 1.026 | 1.026 |
| 1 | guided | 64 | 4337.48 | 33437.8 | 37770.3 | 1 | 1.025 | 1.025 |
| 1 | guided | 1024 | 4329.88 | 33491.7 | 37835.9 | 1 | 1.023 | 1.023 |
| 1 | guided | 16384 | 4321.95 | 33380.2 | 37700.2 | 1 | 1.027 | 1.027 |
| 2 | static | 0 | 2924 | 17723.7 | 20657 | 1.002 | 1.874 | 0.937 |
| 2 | static | 64 | 2918.61 | 18050.7 | 20980.5 | 1 | 1.845 | 0.922 |
| 2 | static | 1024 | 2924.67 | 17790.3 | 20729.2 | 1 | 1.867 | 0.933 |
| 2 | static | 16384 | 2924.67 | 17711.6 | 20630.1 | 1.004 | 1.876 | 0.938 |
| 2 | dynamic | 64 | 2925.77 | 18199.4 | 21116 | 1 | 1.833 | 0.916 |
| 2 | dynamic | 1024 | 2929.95 | 17861.5 | 20789.9 | 1 | 1.862 | 0.931 |
| 2 | dynamic | 16384 | 2921.87 | 17787 | 20706.7 | 1 | 1.869 | 0.934 |
| 2 | guided | 0 | 2929.55 | 17689 | 20618.5 | 1 | 1.877 | 0.939 |
| 2 | guided | 64 | 2919.73 | 17798.7 | 20718.2 | 1.002 | 1.868 | 0.934 |
| 2 | guided | 1024 | 2925.01 | 17679.2 | 20601.1 | 1 | 1.879 | 0.94 |
| 2 | guided | 16384 | 2933.29 | 17798.3 | 20731.5 | 1.003 | 1.867 | 0.933 |
| 4 | static | 0 | 1618.67 | 8774.07 | 10402.6 | 1.007 | 3.721 | 0.93 |
| 4 | static | 64 | 1633.73 | 9064.61 | 10685.7 | 1.002 | 3.623 | 0.906 |
| 4 | static | 1024 | 1620.37 | 8839.8 | 10456.1 | 1.004 | 3.702 | 0.925 |
| 4 | static | 16384 | 1617.92 | 8734.73 | 10347.1 | 1.005 | 3.741 | 0.935 |
| 4 | dynamic | 64 | 1622.49 | 9053.46 | 10662 | 1 | 3.631 | 0.908 |
| 4 | dynamic | 1024 | 1630.04 | 8806.69 | 10441.6 | 1 | 3.707 | 0.927 |
| 4 | dynamic | 16384 | 1630.82 | 8686.06 | 10311.8 | 1 | 3.754 | 0.939 |
| 4 | guided | 0 | 1619.63 | 8728.13 | 10345.6 | 1.004 | 3.742 | 0.935 |
| 4 | guided | 64 | 1614.28 | 8754.06 | 10374.2 | 1.009 | 3.731 | 0.933 |
| 4 | guided | 1024 | 1632.08 | 8751.03 | 10375.1 | 1.01 | 3.731 | 0.933 |
| 4 | guided | 16384 | 1620.2 | 8771.12 | 10394.2 | 1.008 | 3.724 | 0.931 |
| 6 | static | 0 | 1338.14 | 6376.17 | 7714.32 | 1.032 | 5.018 | 0.836 |
| 6 | static | 64 | 1355.69 | 6496.24 | 7852.87 | 1.027 | 4.929 | 0.822 |
| 6 | static | 1024 | 1357.48 | 6383.85 | 7740.12 | 1.027 | 5.001 | 0.834 |
| 6 | static | 16384 | 1347.5 | 6310.66 | 7658.16 | 1.031 | 5.055 | 0.842 |
| 6 | dynamic | 64 | 1346.57 | 6402.29 | 7746.57 | 1 | 4.997 | 0.833 |
| 6 | dynamic | 1024 | 1347.02 | 6194.03 | 7542.67 | 1 | 5.132 | 0.855 |
| 6 | dynamic | 16384 | 1349.99 | 6083.08 | 7433.07 | 1 | 5.208 | 0.868 |
| 6 | guided | 0 | 1347.98 | 6170.11 | 7523.71 | 1 | 5.145 | 0.857 |
| 6 | guided | 64 | 1360.87 | 6135.81 | 7490.15 | 1 | 5.168 | 0.861 |
| 6 | guided | 1024 | 1349.58 | 6161.64 | 7510.01 | 1 | 5.155 | 0.859 |
| 6 | guided | 16384 | 1356.75 | 6147.02 | 7503.77 | 1 | 5.159 | 0.86 |
| 8 | static | 0 | 1057.57 | 5239.81 | 6279.98 | 1.095 | 6.164 | 0.77 |
| 8 | static | 64 | 1038.84 | 5329.21 | 6384.31 | 1.077 | 6.063 | 0.758 |
| 8 | static | 1024 | 1039.39 | 5235.3 | 6285.48 | 1.085 | 6.159 | 0.77 |
| 8 | static | 16384 | 1038.24 | 5224.31 | 6270.43 | 1.093 | 6.174 | 0.772 |
| 8 | dynamic | 0 | 1036.57 | 8924.98 | 9959.71 | 1 | 3.887 | 0.486 |
| 8 | dynamic | 64 | 1035.46 | 5021.68 | 6067.06 | 1 | 6.38 | 0.797 |
| 8 | dynamic | 1024 | 1028.59 | 4856.86 | 5892.43 | 1 | 6.57 | 0.821 |
| 8 | dynamic | 16384 | 1028.67 | 4795.92 | 5823.13 | 1 | 6.648 | 0.831 |
| 8 | guided | 0 | 1044.15 | 4802.08 | 5854.43 | 1 | 6.612 | 0.827 |
| 8 | guided | 64 | 1034.96 | 4788.09 | 5823.95 | 1 | 6.647 | 0.831 |
| 8 | guided | 1024 | 1039.73 | 4786.43 | 5809.22 | 1 | 6.664 | 0.833 |
| 8 | guided | 16384 | 1041.89 | 4808.1 | 5847.18 | 1.001 | 6.62 | 0.828 |
| 12 | static | 0 | 1031.86 | 4323.71 | 5397.03 | 1.161 | 7.173 | 0.598 |
| 12 | static | 64 | 1026.43 | 4421.75 | 5448.18 | 1.112 | 7.105 | 0.592 |
| 12 | static | 1024 | 1037.43 | 4487.56 | 5524.99 | 1.174 | 7.006 | 0.584 |
| 12 | static | 16384 | 1037.35 | 4176.93 | 5203.89 | 1.125 | 7.439 | 0.62 |
| 12 | dynamic | 64 | 1034.69 | 3994.12 | 5037.98 | 1 | 7.684 | 0.64 |
| 12 | dynamic | 1024 | 1022.83 | 3914.99 | 4937.82 | 1 | 7.84 | 0.653 |
| 12 | dynamic | 16384 | 1038.25 | 3844.3 | 4882.54 | 1.001 | 7.928 | 0.661 |
| 12 | guided | 0 | 1039.99 | 3894.28 | 4938.47 | 1 | 7.839 | 0.653 |
| 12 | guided | 64 | 1034.2 | 4365.23 | 5400.87 | 1.15 | 7.167 | 0.597 |
| 12 | guided | 1024 | 1033.31 | 3935.77 | 4969.08 | 1.008 | 7.79 | 0.649 |
| 12 | guided | 16384 | 1031.66 | 4372.61 | 5404.28 | 1.149 | 7.163 | 0.597 |
| 16 | static | 0 | 934.71 | 3467.95 | 4387.1 | 1.076 | 8.824 | 0.551 |
| 16 | static | 64 | 911.05 | 3396.73 | 4307.78 | 1.038 | 8.986 | 0.562 |
| 16 | static | 1024 | 916.46 | 3389.35 | 4305.8 | 1.044 | 8.99 | 0.562 |
| 16 | static | 16384 | 930.52 | 3389.09 | 4333.22 | 1.046 | 8.933 | 0.558 |
| 16 | dynamic | 0 | 920.15 | 5735.33 | 6661.95 | 1 | 5.811 | 0.363 |
| 16 | dynamic | 64 | 922.65 | 3310.95 | 4232.56 | 1 | 9.146 | 0.572 |
| 16 | dynamic | 1024 | 917.91 | 3244.55 | 4162.72 | 1 | 9.299 | 0.581 |
| 16 | dynamic | 16384 | 918.94 | 3213.39 | 4136.71 | 1.001 | 9.358 | 0.585 |
| 16 | guided | 0 | 908.64 | 3463.74 | 4384.97 | 1.065 | 8.828 | 0.552 |
| 16 | guided | 64 | 914.7 | 3477.66 | 4381.02 | 1.063 | 8.836 | 0.552 |
| 16 | guided | 1024 | 917.75 | 3429.42 | 4347.17 | 1.063 | 8.905 | 0.557 |
| 16 | guided | 16384 | 916.72 | 3458.64 | 4352.55 | 1.063 | 8.894 | 0.556 |

#### scratch on

| threads | schedule | chunk | pretok_ms | encode_ms | total_ms | imbalance | speedup |
|---|---|---|---|---|---|---|---|
| 1 | static | 0 | 4358.83 | 33549.1 | 37898 | 1 | 1.023 |
| 8 | static | 0 | 1036.8 | 5278.19 | 6317.7 | 1.099 | 6.138 |
| 16 | static | 0 | 920.09 | 3477.27 | 4379.64 | 1.074 | 8.854 |

#### scratch off

| threads | schedule | chunk | pretok_ms | encode_ms | total_ms | imbalance | speedup |
|---|---|---|---|---|---|---|---|
| 1 | static | 0 | 4349.7 | 34447.2 | 38794 | 1 | 1.005 |
| 8 | static | 0 | 1052.21 | 5938.38 | 7002.23 | 1.112 | 5.568 |
| 16 | static | 0 | 917.08 | 3709.88 | 4632.02 | 1.075 | 8.417 |

#### pretokenize seq

| threads | schedule | chunk | pretok_ms | encode_ms | total_ms | imbalance | speedup |
|---|---|---|---|---|---|---|---|
| 1 | guided | 0 | 4346.12 | 33447.1 | 37804.9 | 1 | 1.026 |
| 8 | guided | 0 | 4350 | 4791.02 | 9141.02 | 1 | 4.244 |
| 16 | guided | 0 | 4330.59 | 3536.77 | 7867.36 | 1.072 | 4.931 |

#### pretokenize par

| threads | schedule | chunk | pretok_ms | encode_ms | total_ms | imbalance | speedup |
|---|---|---|---|---|---|---|---|
| 1 | guided | 0 | 4339.38 | 33404.9 | 37757.9 | 1 | 1.027 |
| 8 | guided | 0 | 1034.79 | 4781.92 | 5827.06 | 1 | 6.656 |
| 16 | guided | 0 | 913.58 | 3473.55 | 4376.61 | 1.072 | 8.862 |

#### 補零修正前（6ccc487）

| threads | schedule | chunk | pretok_ms | encode_ms | total_ms | imbalance | speedup |
|---|---|---|---|---|---|---|---|
| 1 | guided | 0 | 3997.11 | 33449.1 | 37467 | 1 | 1.032 |
| 8 | guided | 0 | 1365.9 | 5146.86 | 6527.22 | 1 | 5.926 |
| 16 | guided | 0 | 1238.45 | 3837.61 | 5059.36 | 1.068 | 7.646 |

#### 補零修正後

| threads | schedule | chunk | pretok_ms | encode_ms | total_ms | imbalance | speedup |
|---|---|---|---|---|---|---|---|
| 1 | guided | 0 | 4363.02 | 33258 | 37621 | 1 | 1.032 |
| 8 | guided | 0 | 1035.78 | 4823.36 | 5863.84 | 1 | 6.621 |
| 16 | guided | 0 | 912.98 | 3456.67 | 4374.79 | 1.064 | 8.874 |

#### mixed clustered

| threads | schedule | chunk | pretok_ms | encode_ms | total_ms | imbalance | speedup |
|---|---|---|---|---|---|---|---|
| 1 | static | 0 | 35.98 | 3541.45 | 3577.17 | 1 | 0.993 |
| 1 | static | 64 | 35.99 | 3539.24 | 3575.24 | 1 | 0.993 |
| 1 | static | 1024 | 36.07 | 3539.4 | 3575.47 | 1 | 0.993 |
| 1 | dynamic | 0 | 36.2 | 3522.06 | 3558.91 | 1 | 0.998 |
| 1 | dynamic | 64 | 35.75 | 3513.59 | 3549.49 | 1 | 1 |
| 1 | dynamic | 1024 | 35.75 | 3532.89 | 3568.56 | 1 | 0.995 |
| 1 | guided | 0 | 36.12 | 3508.49 | 3544.84 | 1 | 1.002 |
| 1 | guided | 64 | 35.96 | 3531.62 | 3567.62 | 1 | 0.995 |
| 1 | guided | 1024 | 36.16 | 3516.06 | 3552.23 | 1 | 1 |
| 4 | static | 0 | 36.12 | 3366.68 | 3403.24 | 3.762 | 1.043 |
| 4 | static | 64 | 38.37 | 916.99 | 956.36 | 1.029 | 3.713 |
| 4 | static | 1024 | 35.34 | 1501.13 | 1538.38 | 1.676 | 2.308 |
| 4 | dynamic | 0 | 35.59 | 921.95 | 957.54 | 1 | 3.708 |
| 4 | dynamic | 64 | 31.53 | 896.31 | 931.99 | 1 | 3.81 |
| 4 | dynamic | 1024 | 34.24 | 1440.93 | 1473.31 | 1.616 | 2.41 |
| 4 | guided | 0 | 34.13 | 3356.73 | 3392.71 | 3.758 | 1.047 |
| 4 | guided | 64 | 35.61 | 3350.18 | 3386.13 | 3.742 | 1.049 |
| 4 | guided | 1024 | 34.54 | 3332.95 | 3368.58 | 3.741 | 1.054 |
| 8 | static | 0 | 22.73 | 3325.27 | 3349.79 | 7.366 | 1.06 |
| 8 | static | 64 | 23.12 | 481.54 | 506.68 | 1.06 | 7.008 |
| 8 | static | 1024 | 23.19 | 1334.06 | 1357.05 | 2.949 | 2.617 |
| 8 | dynamic | 0 | 20.51 | 479.63 | 500.13 | 1 | 7.1 |
| 8 | dynamic | 64 | 21.57 | 454.32 | 475.89 | 1 | 7.461 |
| 8 | dynamic | 1024 | 22.31 | 1308.33 | 1330.56 | 2.896 | 2.669 |
| 8 | guided | 0 | 23.18 | 3323.08 | 3346.3 | 7.361 | 1.061 |
| 8 | guided | 64 | 22.7 | 3316.89 | 3339.59 | 7.344 | 1.063 |
| 8 | guided | 1024 | 21.87 | 3320.73 | 3342.07 | 7.377 | 1.062 |
| 16 | static | 0 | 22.53 | 3299.34 | 3321.87 | 14.303 | 1.069 |
| 16 | static | 64 | 19.94 | 353.77 | 374.49 | 1.057 | 9.482 |
| 16 | static | 1024 | 19.8 | 1249.47 | 1269.27 | 5.06 | 2.798 |
| 16 | dynamic | 0 | 19.4 | 356.24 | 375.53 | 1 | 9.456 |
| 16 | dynamic | 64 | 19.1 | 338.39 | 358.2 | 1 | 9.913 |
| 16 | dynamic | 1024 | 21.16 | 1225.16 | 1245.11 | 4.797 | 2.852 |
| 16 | guided | 0 | 20.38 | 3298.73 | 3319.74 | 14.16 | 1.07 |
| 16 | guided | 64 | 19.91 | 3299.93 | 3319.83 | 14.17 | 1.07 |
| 16 | guided | 1024 | 21.2 | 3293.44 | 3314.87 | 14.126 | 1.071 |

#### mixed shuffled

| threads | schedule | chunk | pretok_ms | encode_ms | total_ms | imbalance | speedup |
|---|---|---|---|---|---|---|---|
| 1 | static | 0 | 36.11 | 3539.98 | 3575.74 | 1 | 1.009 |
| 1 | static | 64 | 36.14 | 3556.56 | 3592.7 | 1 | 1.004 |
| 1 | static | 1024 | 36.27 | 3553.82 | 3605 | 1 | 1 |
| 1 | dynamic | 0 | 36.03 | 3552.17 | 3588.15 | 1 | 1.005 |
| 1 | dynamic | 64 | 36.29 | 3537.8 | 3580.61 | 1 | 1.007 |
| 1 | dynamic | 1024 | 36.27 | 3550.23 | 3586.5 | 1 | 1.006 |
| 1 | guided | 0 | 36.4 | 3541.32 | 3577.64 | 1 | 1.008 |
| 1 | guided | 64 | 36.22 | 3540.19 | 3576.42 | 1 | 1.008 |
| 1 | guided | 1024 | 36.17 | 3544.55 | 3580.82 | 1 | 1.007 |
| 4 | static | 0 | 30.39 | 959.08 | 992 | 1.069 | 3.635 |
| 4 | static | 64 | 29.3 | 973.42 | 1007.45 | 1.068 | 3.58 |
| 4 | static | 1024 | 29.16 | 929.31 | 958.47 | 1.034 | 3.762 |
| 4 | dynamic | 0 | 30.88 | 903.87 | 931.57 | 1.001 | 3.871 |
| 4 | dynamic | 64 | 28.43 | 895.12 | 923.54 | 1.002 | 3.905 |
| 4 | dynamic | 1024 | 28.01 | 901.95 | 929.96 | 1.004 | 3.878 |
| 4 | guided | 0 | 32.46 | 895.27 | 925.93 | 1.002 | 3.895 |
| 4 | guided | 64 | 26.39 | 895.48 | 921.11 | 1.001 | 3.915 |
| 4 | guided | 1024 | 30.83 | 900.24 | 931.06 | 1.005 | 3.873 |
| 8 | static | 0 | 18.46 | 489.85 | 508.04 | 1.081 | 7.098 |
| 8 | static | 64 | 19.53 | 493.83 | 512.6 | 1.092 | 7.035 |
| 8 | static | 1024 | 19.14 | 498.02 | 517.13 | 1.096 | 6.974 |
| 8 | dynamic | 0 | 18.59 | 458.83 | 477.42 | 1.003 | 7.554 |
| 8 | dynamic | 64 | 17.77 | 450.94 | 468.71 | 1.003 | 7.694 |
| 8 | dynamic | 1024 | 20.14 | 455.42 | 475.56 | 1.009 | 7.583 |
| 8 | guided | 0 | 18.29 | 465.51 | 484.95 | 1.006 | 7.436 |
| 8 | guided | 64 | 18.78 | 450.69 | 469.52 | 1.002 | 7.681 |
| 8 | guided | 1024 | 18.21 | 457.17 | 475.38 | 1.012 | 7.586 |
| 16 | static | 0 | 16.77 | 376.66 | 393.43 | 1.141 | 9.166 |
| 16 | static | 64 | 20.67 | 390.53 | 408.58 | 1.159 | 8.826 |
| 16 | static | 1024 | 16.26 | 360.97 | 377.23 | 1.088 | 9.56 |
| 16 | dynamic | 0 | 16.95 | 344.29 | 361.65 | 1.006 | 9.972 |
| 16 | dynamic | 64 | 18.07 | 341.94 | 359.1 | 1.006 | 10.042 |
| 16 | dynamic | 1024 | 17.04 | 343.09 | 360.54 | 1.015 | 10.002 |
| 16 | guided | 0 | 17.18 | 344.39 | 361.66 | 1.016 | 9.971 |
| 16 | guided | 64 | 16.96 | 344.04 | 360.35 | 1.016 | 10.008 |
| 16 | guided | 1024 | 16.88 | 344.95 | 361.95 | 1.016 | 9.963 |

### D. CUDA（cuda.csv）

| variant | input | runs | pretok_ms | encode_ms | total_ms | end_to_end_ms | pin_ms | alloc_ms | pack_ms | sort_ms | h2d_ms | k_short_ms | k_long_ms | scan_ms | compact_ms | d2h_ms | n_long |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | train.txt | 5 | 884.06 | 405.69 | 1283.14 | 1529.24 | 30.08 | 214.36 | 71.4 | 0 | 118.75 | 153.36 | 0.09 | 3.92 | 6.47 | 52.14 | 8 |
| sort_length | train.txt | 5 | 881.08 | 511.97 | 1393.05 | 1735.26 | 31.9 | 310.73 | 71.23 | 114.92 | 170.81 | 88.09 | 0.09 | 3.94 | 6.47 | 52.07 | 8 |
| pageable | train.txt | 5 | 892.31 | 559.2 | 1464.46 | 1465.12 | 0 | 0.69 | 69.95 | 0 | 128.7 | 138.05 | 0.09 | 3.93 | 6.45 | 211.55 | 8 |
| block_per_word | train.txt | 5 | 893.68 | 7569.64 | 8464.26 | 8710.09 | 31.21 | 215.12 | 757.34 | 0 | 283.88 | 2.49 | 6476.2 | 3.95 | 6.47 | 52.23 | 102811540 |
| threshold_16 | clustered.txt | 20 | 18.765 | 38.565 | 57.255 | 61.255 | 0.71 | 3.225 | 0.53 | 0 | 1.11 | 1.225 | 34.86 | 0.05 | 0.18 | 0.61 | 5294 |
| threshold_32 | clustered.txt | 20 | 20.66 | 38.64 | 58.03 | 62.575 | 0.72 | 3.285 | 0.525 | 0 | 1.12 | 1.215 | 33.56 | 0.05 | 0.18 | 0.61 | 5003 |
| threshold_64 | clustered.txt | 20 | 24.415 | 39.64 | 63.83 | 68.18 | 0.745 | 3.405 | 2.015 | 0 | 1.11 | 1.25 | 34.895 | 0.05 | 0.18 | 0.61 | 5000 |
| threshold_16 | shuffled.txt | 20 | 16.52 | 39.02 | 55.28 | 59.265 | 0.72 | 3.215 | 0.515 | 0 | 1.11 | 1.26 | 35.355 | 0.05 | 0.12 | 0.61 | 5294 |
| threshold_32 | shuffled.txt | 20 | 16.055 | 39.025 | 54.985 | 59.075 | 0.75 | 3.21 | 0.52 | 0 | 1.11 | 1.33 | 35.265 | 0.05 | 0.12 | 0.61 | 5003 |
| threshold_64 | shuffled.txt | 20 | 16.23 | 39.135 | 55.405 | 59.82 | 0.72 | 3.215 | 0.52 | 0 | 1.11 | 1.35 | 35.33 | 0.05 | 0.12 | 0.61 | 5000 |

### E. CUDA batch size（cuda_batch.csv）

| batch_words | batches | runs | encode_ms | batch_median_ms | batch_max_ms | tokens_per_s |
|---|---|---|---|---|---|---|
| 100 | 1040670 | 5 | 65078.7 | 0.062 | 0.316 | 1811962 |
| 1000 | 104067 | 5 | 8973.41 | 0.084 | 0.333 | 13141062 |
| 10000 | 10407 | 5 | 1403.16 | 0.122 | 0.392 | 84038983 |
| 100000 | 1041 | 5 | 514.02 | 0.41 | 0.671 | 229407688 |
| 1000000 | 105 | 5 | 422.15 | 3.454 | 3.688 | 279332323 |
| 10000000 | 11 | 5 | 409.83 | 33.577 | 34.116 | 287729400 |
| 0 | 1 | 5 | 398.18 | 326.883 | 326.883 | 296147823 |

### F. 輸入大小（size.csv）

| bytes | words | version | runs | pretok_ms | encode_ms | total_ms | end_to_end_ms |
|---|---|---|---|---|---|---|---|
| 757 | 137 | seq | 20 | 0.01 | 0.08 | 0.08 | 0.08 |
| 757 | 137 | omp8 | 20 | 0.62 | 0.05 | 0.68 | 0.68 |
| 757 | 137 | omp16 | 20 | 1.22 | 0.05 | 1.27 | 1.27 |
| 757 | 137 | cuda | 20 | 1.345 | 0.2 | 1.555 | 2.41 |
| 8636 | 1579 | seq | 20 | 0.05 | 0.615 | 0.665 | 0.665 |
| 8636 | 1579 | omp8 | 20 | 0.635 | 0.29 | 0.93 | 0.93 |
| 8636 | 1579 | omp16 | 20 | 1.215 | 0.21 | 1.43 | 1.43 |
| 8636 | 1579 | cuda | 20 | 1.405 | 0.23 | 1.625 | 2.575 |
| 99738 | 19160 | seq | 20 | 0.585 | 6.32 | 6.9 | 6.9 |
| 99738 | 19160 | omp8 | 20 | 1.06 | 2.885 | 3.92 | 3.92 |
| 99738 | 19160 | omp16 | 20 | 1.48 | 1.88 | 3.355 | 3.355 |
| 99738 | 19160 | cuda | 20 | 1.63 | 0.26 | 1.89 | 2.845 |
| 999813 | 191286 | seq | 20 | 7.485 | 62.96 | 70.6 | 70.6 |
| 999813 | 191286 | omp8 | 20 | 4.875 | 19.15 | 23.95 | 23.95 |
| 999813 | 191286 | omp16 | 20 | 4.99 | 14.61 | 19.83 | 19.83 |
| 999813 | 191286 | cuda | 20 | 4.83 | 0.87 | 5.705 | 6.85 |
| 9999798 | 1931044 | seq | 20 | 75.91 | 634.025 | 709.81 | 709.81 |
| 9999798 | 1931044 | omp8 | 20 | 31.375 | 90.58 | 123.06 | 123.06 |
| 9999798 | 1931044 | omp16 | 20 | 29.355 | 67.135 | 96.975 | 96.975 |
| 9999798 | 1931044 | cuda | 20 | 27.525 | 7.675 | 35.185 | 42.215 |
| 99999213 | 19288699 | seq | 20 | 871.205 | 6382.56 | 7271.4 | 7271.4 |
| 99999213 | 19288699 | omp8 | 20 | 219.895 | 873.41 | 1092.55 | 1092.55 |
| 99999213 | 19288699 | omp16 | 20 | 194.085 | 665.33 | 860.535 | 860.535 |
| 99999213 | 19288699 | cuda | 20 | 185.95 | 73.61 | 259.795 | 307.065 |
| 539295549 | 104066999 | seq | 5 | 4352.82 | 34419.3 | 38764.6 | 38764.6 |
| 539295549 | 104066999 | omp8 | 5 | 1051.77 | 4810.95 | 5848.67 | 5848.67 |
| 539295549 | 104066999 | omp16 | 5 | 921.23 | 3263.65 | 4200.37 | 4200.37 |
| 539295549 | 104066999 | cuda | 5 | 878.33 | 396.95 | 1274.64 | 1521.56 |

### G. 原始輸出

每個量測的完整程式輸出在 `results/m4_20261122_1641/raw/`，完整的執行紀錄在 `results/m4_20261122_1641/run.log`，開跑前後的狀況在 `results/m4_20261122_1641/conditions.txt`。

### H. 交叉點補量（Task 7，冷啟動，total 中位數 ms；† = 受干擾）

| bytes | 約 token | 來源 | seq | omp8 | omp16 | cuda | 最快 |
|---|---|---|---|---|---|---|---|
| 757 | 0.2K | run1 | 0.080 | 0.680 | 1.270 | 1.555 | seq |
| 757 | 0.2K | run2 | 0.080 | 0.680 | 1.270 | 1.555 | seq |
| 8,636 | 1.9K | run1 | 0.665 | 0.930 | 1.430 | 1.625 | seq |
| 8,636 | 1.9K | run2 | 0.665 | 0.930 | 1.430 | 1.625 | seq |
| 14,723 | 3.2K | run1 | 1.120 | 1.210 | 1.445 | 1.735 | seq |
| 14,723 | 3.2K | run2 | 1.105 | 1.145 | 1.600 | 1.750 | seq |
| 19,144 | 4.2K | run1 | 1.430 | 1.365 | 1.550 | 1.660 | omp8 |
| 19,144 | 4.2K | run2 | 1.415 | 1.315 | 1.585 | 1.750 | omp8 |
| 29,328 | 6.4K | run1 | 2.155 | 1.725 | 1.945 | 1.735 | omp8 |
| 29,328 | 6.4K | run2 | 2.135 | 1.710 | 1.905 | 1.755 | omp8 |
| 39,728 | 8.7K | run1 | 2.890 | 2.020 | 38.450 † | 1.805 | cuda |
| 39,728 | 8.7K | run2 | 2.850 | 2.020 | 2.170 | 1.810 | cuda |
| 49,926 | 10.9K | run1 | 3.645 | 2.265 | 2.315 | 1.850 | cuda |
| 49,926 | 10.9K | run2 | 3.525 | 2.200 | 2.345 | 2.065 | cuda |
| 69,473 | 15.2K | run1 | 4.905 | 2.870 | 2.810 | 2.315 | cuda |
| 69,473 | 15.2K | run2 | 4.910 | 2.610 | 2.860 | 12.040 † | omp8 |
| 99,738 | 21.8K | run1 | 6.900 | 3.920 | 3.355 | 1.890 | cuda |
| 99,738 | 21.8K | run2 | 6.900 | 3.920 | 3.355 | 1.890 | cuda |
| 999,813 | 219.0K | run1 | 70.600 | 23.950 | 19.830 | 5.705 | cuda |
| 999,813 | 219.0K | run2 | 70.600 | 23.950 | 19.830 | 5.705 | cuda |

### I1. Task 8 冷啟動，total 中位數 ms（† = 受干擾）

| bytes | 約 token | 來源 | seq | omp8 | omp16 | cuda | 最快 |
|---|---|---|---|---|---|---|---|
| 757 | 0.2K | run1 | 0.085 | 0.710 | 1.175 | 1.535 | seq |
| 757 | 0.2K | run2 | 0.080 | 0.710 | 1.220 | 1.585 | seq |
| 8,636 | 1.9K | run1 | 0.670 | 1.015 | 37.930 † | 1.640 | seq |
| 8,636 | 1.9K | run2 | 0.705 | 0.985 | 1.335 | 1.595 | seq |
| 14,723 | 3.2K | run1 | 1.110 | 1.170 | 1.525 | 1.615 | seq |
| 14,723 | 3.2K | run2 | 1.095 | 1.115 | 1.470 | 1.660 | seq |
| 19,144 | 4.2K | run1 | 1.410 | 1.295 | 1.485 | 1.750 | omp8 |
| 19,144 | 4.2K | run2 | 1.400 | 1.265 | 1.500 | 1.700 | omp8 |
| 29,328 | 6.4K | run1 | 2.195 | 1.690 | 1.875 | 1.730 | omp8 |
| 29,328 | 6.4K | run2 | 2.130 | 1.690 | 1.855 | 18.270 † | omp8 |
| 39,728 | 8.7K | run1 | 2.870 | 1.990 | 2.090 | 2.060 | omp8 |
| 39,728 | 8.7K | run2 | 2.895 | 2.025 | 2.045 | 1.815 | cuda |
| 49,926 | 10.9K | run1 | 3.560 | 2.150 | 2.275 | 1.855 | cuda |
| 49,926 | 10.9K | run2 | 3.530 | 2.155 | 2.265 | 1.890 | cuda |
| 69,473 | 15.2K | run1 | 5.030 | 2.785 | 2.680 | 1.870 | cuda |
| 69,473 | 15.2K | run2 | 5.050 | 2.805 | 2.780 | 2.670 | cuda |
| 99,738 | 21.8K | run1 | 6.850 | 3.770 | 3.135 | 1.950 | cuda |
| 99,738 | 21.8K | run2 | 6.870 | 3.870 | 3.260 | 1.945 | cuda |
| 999,813 | 219.0K | run1 | 70.760 | 23.105 | 18.480 | 5.610 | cuda |
| 999,813 | 219.0K | run2 | 70.565 | 23.345 | 18.385 | 5.515 | cuda |

### I2. Task 8 冷啟動，end-to-end 中位數 ms（† = 受干擾）

| bytes | 約 token | 來源 | seq | omp8 | omp16 | cuda | 最快 |
|---|---|---|---|---|---|---|---|
| 757 | 0.2K | run1 | 0.085 | 0.710 | 1.175 | 2.440 | seq |
| 757 | 0.2K | run2 | 0.080 | 0.710 | 1.220 | 2.500 | seq |
| 8,636 | 1.9K | run1 | 0.670 | 1.015 | 37.930 † | 2.630 | seq |
| 8,636 | 1.9K | run2 | 0.705 | 0.985 | 1.335 | 2.565 | seq |
| 14,723 | 3.2K | run1 | 1.110 | 1.170 | 1.525 | 2.580 | seq |
| 14,723 | 3.2K | run2 | 1.095 | 1.115 | 1.470 | 2.635 | seq |
| 19,144 | 4.2K | run1 | 1.410 | 1.295 | 1.485 | 2.705 | omp8 |
| 19,144 | 4.2K | run2 | 1.400 | 1.265 | 1.500 | 2.675 | omp8 |
| 29,328 | 6.4K | run1 | 2.195 | 1.690 | 1.875 | 2.675 | omp8 |
| 29,328 | 6.4K | run2 | 2.130 | 1.690 | 1.855 | 20.045 † | omp8 |
| 39,728 | 8.7K | run1 | 2.870 | 1.990 | 2.090 | 4.500 | omp8 |
| 39,728 | 8.7K | run2 | 2.895 | 2.025 | 2.045 | 2.770 | omp8 |
| 49,926 | 10.9K | run1 | 3.560 | 2.150 | 2.275 | 2.850 | omp8 |
| 49,926 | 10.9K | run2 | 3.530 | 2.155 | 2.265 | 3.180 | omp8 |
| 69,473 | 15.2K | run1 | 5.030 | 2.785 | 2.680 | 2.885 | omp16 |
| 69,473 | 15.2K | run2 | 5.050 | 2.805 | 2.780 | 4.620 | omp16 |
| 99,738 | 21.8K | run1 | 6.850 | 3.770 | 3.135 | 2.950 | cuda |
| 99,738 | 21.8K | run2 | 6.870 | 3.870 | 3.260 | 2.915 | cuda |
| 999,813 | 219.0K | run1 | 70.760 | 23.105 | 18.480 | 6.835 | cuda |
| 999,813 | 219.0K | run2 | 70.565 | 23.345 | 18.385 | 6.710 | cuda |

### I3. Task 8 暖機，total 中位數 ms（† = 受干擾）

| bytes | 約 token | 來源 | seq | omp8 | omp16 | cuda | 最快 |
|---|---|---|---|---|---|---|---|
| 757 | 0.2K | run1 | 0.060 | 0.050 | 0.060 | 0.175 | omp8 |
| 757 | 0.2K | run2 | 0.060 | 0.050 | 0.060 | 0.170 | omp8 |
| 8,636 | 1.9K | run1 | 0.570 | 0.270 | 0.220 | 0.195 | cuda |
| 8,636 | 1.9K | run2 | 0.570 | 0.280 | 0.220 | 0.210 | cuda |
| 14,723 | 3.2K | run1 | 0.980 | 0.460 | 0.340 | 0.250 | cuda |
| 14,723 | 3.2K | run2 | 0.975 | 0.455 | 0.340 | 0.210 | cuda |
| 19,144 | 4.2K | run1 | 1.290 | 0.570 | 0.415 | 0.245 | cuda |
| 19,144 | 4.2K | run2 | 1.290 | 0.570 | 0.420 | 0.260 | cuda |
| 29,328 | 6.4K | run1 | 2.030 | 0.895 | 0.620 | 0.270 | cuda |
| 29,328 | 6.4K | run2 | 2.035 | 0.865 | 0.620 | 0.260 | cuda |
| 39,728 | 8.7K | run1 | 2.765 | 1.170 | 0.800 | 0.305 | cuda |
| 39,728 | 8.7K | run2 | 2.760 | 1.170 | 0.810 | 0.310 | cuda |
| 49,926 | 10.9K | run1 | 3.470 | 1.435 | 0.990 | 17.515 † | omp16 |
| 49,926 | 10.9K | run2 | 3.500 | 1.445 | 0.980 | 0.330 | cuda |
| 69,473 | 15.2K | run1 | 4.795 | 2.020 | 1.385 | 0.395 | cuda |
| 69,473 | 15.2K | run2 | 4.805 | 2.030 | 1.380 | 0.390 | cuda |
| 99,738 | 21.8K | run1 | 6.795 | 2.985 | 1.990 | 0.480 | cuda |
| 99,738 | 21.8K | run2 | 6.785 | 2.960 | 1.990 | 0.450 | cuda |
| 999,813 | 219.0K | run1 | 68.905 | 12.510 | 10.285 | 3.485 | cuda |
| 999,813 | 219.0K | run2 | 68.935 | 12.245 | 10.140 | 4.330 | cuda |

### I4. Task 8 暖機，end-to-end 中位數 ms（† = 受干擾）

| bytes | 約 token | 來源 | seq | omp8 | omp16 | cuda | 最快 |
|---|---|---|---|---|---|---|---|
| 757 | 0.2K | run1 | 0.060 | 0.050 | 0.060 | 0.250 | omp8 |
| 757 | 0.2K | run2 | 0.060 | 0.050 | 0.060 | 0.240 | omp8 |
| 8,636 | 1.9K | run1 | 0.570 | 0.270 | 0.220 | 0.310 | omp16 |
| 8,636 | 1.9K | run2 | 0.570 | 0.280 | 0.220 | 0.330 | omp16 |
| 14,723 | 3.2K | run1 | 0.980 | 0.460 | 0.340 | 0.370 | omp16 |
| 14,723 | 3.2K | run2 | 0.975 | 0.455 | 0.340 | 0.330 | cuda |
| 19,144 | 4.2K | run1 | 1.290 | 0.570 | 0.415 | 0.360 | cuda |
| 19,144 | 4.2K | run2 | 1.290 | 0.570 | 0.420 | 0.380 | cuda |
| 29,328 | 6.4K | run1 | 2.030 | 0.895 | 0.620 | 0.390 | cuda |
| 29,328 | 6.4K | run2 | 2.035 | 0.865 | 0.620 | 0.375 | cuda |
| 39,728 | 8.7K | run1 | 2.765 | 1.170 | 0.800 | 0.435 | cuda |
| 39,728 | 8.7K | run2 | 2.760 | 1.170 | 0.810 | 0.430 | cuda |
| 49,926 | 10.9K | run1 | 3.470 | 1.435 | 0.990 | 17.695 † | omp16 |
| 49,926 | 10.9K | run2 | 3.500 | 1.445 | 0.980 | 0.450 | cuda |
| 69,473 | 15.2K | run1 | 4.795 | 2.020 | 1.385 | 0.525 | cuda |
| 69,473 | 15.2K | run2 | 4.805 | 2.030 | 1.380 | 0.520 | cuda |
| 99,738 | 21.8K | run1 | 6.795 | 2.985 | 1.990 | 0.600 | cuda |
| 99,738 | 21.8K | run2 | 6.785 | 2.960 | 1.990 | 0.575 | cuda |
| 999,813 | 219.0K | run1 | 68.905 | 12.510 | 10.285 | 3.705 | cuda |
| 999,813 | 219.0K | run2 | 68.935 | 12.245 | 10.140 | 4.600 | cuda |

每一格的最小值與尖峰次數在各 run 的 `size_warm.csv`（`total_min_ms`、`total_spikes`、`e2e_min_ms`、`e2e_spikes`；那裡的尖峰是「> 2 × 該 run 的最小值」）。

### J. BlockBPE 對照（results/blockbpe_20261202_0804/blockbpe.csv）

| kernel | block | input | runs | tokens | rounds | pretok_ms | encode_ms | total_ms | end_to_end_ms | h2d_ms | k_short_ms | k_long_ms | scan_ms | compact_ms | d2h_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hybrid | 0 | train | 5 | 117920140 | 188 | 901.590 | 391.730 | 1289.920 | 1530.030 | 118.680 | 136.340 | 0.090 | 3.920 | 6.470 | 52.300 |
| blockbpe | 128 | train | 5 | 117920140 | 421375409 | 871.790 | 4548.710 | 5421.660 | 5653.470 | 285.550 | 0.720 | 3482.180 | 3.940 | 6.470 | 52.090 |
| blockbpe | 256 | train | 5 | 117920140 | 421375409 | 876.310 | 5003.770 | 5890.330 | 6122.560 | 285.760 | 0.720 | 3961.440 | 3.960 | 6.460 | 52.360 |
| blockbpe | 512 | train | 5 | 117920140 | 421375409 | 875.950 | 8012.680 | 8888.640 | 9123.480 | 285.120 | 0.720 | 6947.970 | 3.990 | 6.460 | 52.470 |
| blockbpe | 1024 | train | 5 | 117920140 | 421375409 | 887.760 | 17369.780 | 18257.690 | 18491.030 | 285.410 | 0.720 | 16305.680 | 3.990 | 6.470 | 52.110 |
| hybrid | 0 | clustered | 5 | 1450508 | 813848 | 19.770 | 38.570 | 58.340 | 62.080 | 1.120 | 1.260 | 34.870 | 0.050 | 0.180 | 0.610 |
| blockbpe | 128 | clustered | 5 | 1450508 | 4448114 | 18.950 | 80.920 | 100.480 | 104.830 | 2.350 | 0.010 | 70.800 | 0.040 | 0.160 | 0.620 |
| blockbpe | 256 | clustered | 5 | 1450508 | 4448114 | 18.330 | 80.580 | 99.290 | 103.170 | 2.350 | 0.010 | 70.640 | 0.040 | 0.160 | 0.610 |
| blockbpe | 512 | clustered | 5 | 1450508 | 4448114 | 20.230 | 102.920 | 123.150 | 126.980 | 2.350 | 0.010 | 93.490 | 0.040 | 0.150 | 0.610 |
| blockbpe | 1024 | clustered | 5 | 1450508 | 4448114 | 19.400 | 201.090 | 220.490 | 224.530 | 2.350 | 0.010 | 191.240 | 0.040 | 0.150 | 0.610 |
| hybrid | 0 | shuffled | 5 | 1450508 | 813848 | 16.620 | 39.070 | 54.900 | 60.290 | 1.120 | 1.320 | 34.310 | 0.050 | 0.120 | 0.610 |
| blockbpe | 128 | shuffled | 5 | 1450508 | 4448114 | 15.730 | 84.600 | 106.430 | 110.220 | 2.350 | 0.010 | 75.390 | 0.040 | 0.110 | 0.610 |
| blockbpe | 256 | shuffled | 5 | 1450508 | 4448114 | 15.870 | 88.040 | 107.780 | 111.560 | 2.350 | 0.010 | 75.850 | 0.040 | 0.110 | 0.610 |
| blockbpe | 512 | shuffled | 5 | 1450508 | 4448114 | 16.580 | 103.210 | 120.120 | 124.410 | 2.350 | 0.010 | 93.820 | 0.040 | 0.110 | 0.620 |
| blockbpe | 1024 | shuffled | 5 | 1450508 | 4448114 | 16.070 | 201.680 | 217.940 | 222.000 | 2.350 | 0.010 | 192.040 | 0.040 | 0.110 | 0.620 |
| hybrid | 0 | words_4 | 5 | 104424 | 0 | 15.730 | 4.970 | 20.560 | 22.040 | 0.080 | 0.040 | 0.000 | 0.010 | 0.020 | 0.050 |
| blockbpe | 128 | words_4 | 5 | 104424 | 157715 | 2.350 | 2.630 | 4.950 | 7.920 | 0.170 | 0.000 | 1.840 | 0.010 | 0.020 | 0.050 |
| blockbpe | 256 | words_4 | 5 | 104424 | 157715 | 2.100 | 2.520 | 4.570 | 5.600 | 0.170 | 0.000 | 1.790 | 0.010 | 0.020 | 0.050 |
| blockbpe | 512 | words_4 | 5 | 104424 | 157715 | 2.030 | 4.320 | 6.350 | 7.320 | 0.170 | 0.000 | 3.180 | 0.010 | 0.020 | 0.050 |
| blockbpe | 1024 | words_4 | 5 | 104424 | 157715 | 2.010 | 8.110 | 10.120 | 11.130 | 0.160 | 0.000 | 7.380 | 0.010 | 0.020 | 0.050 |
| hybrid | 0 | words_16 | 5 | 86528 | 0 | 1.850 | 0.350 | 2.190 | 3.150 | 0.060 | 0.200 | 0.000 | 0.010 | 0.020 | 0.040 |
| blockbpe | 128 | words_16 | 5 | 86528 | 175611 | 1.900 | 2.140 | 4.040 | 5.110 | 0.090 | 0.000 | 1.810 | 0.010 | 0.020 | 0.050 |
| blockbpe | 256 | words_16 | 5 | 86528 | 175611 | 1.880 | 2.480 | 4.300 | 5.290 | 0.100 | 0.000 | 2.150 | 0.010 | 0.020 | 0.050 |
| blockbpe | 512 | words_16 | 5 | 86528 | 175611 | 1.900 | 3.540 | 5.440 | 6.390 | 0.090 | 0.000 | 3.210 | 0.010 | 0.020 | 0.050 |
| blockbpe | 1024 | words_16 | 5 | 86528 | 175611 | 1.800 | 8.610 | 10.450 | 11.410 | 0.090 | 0.000 | 8.270 | 0.010 | 0.020 | 0.050 |
| hybrid | 0 | words_64 | 5 | 80499 | 160836 | 1.740 | 3.670 | 5.380 | 6.350 | 0.060 | 0.370 | 3.110 | 0.010 | 0.020 | 0.040 |
| blockbpe | 128 | words_64 | 5 | 80499 | 181580 | 1.730 | 2.060 | 3.790 | 4.730 | 0.060 | 0.000 | 1.870 | 0.010 | 0.020 | 0.040 |
| blockbpe | 256 | words_64 | 5 | 80499 | 181580 | 1.780 | 2.280 | 4.060 | 5.040 | 0.060 | 0.000 | 2.090 | 0.010 | 0.020 | 0.040 |
| blockbpe | 512 | words_64 | 5 | 80499 | 181580 | 1.770 | 3.850 | 5.610 | 6.560 | 0.060 | 0.000 | 3.660 | 0.010 | 0.020 | 0.040 |
| blockbpe | 1024 | words_64 | 5 | 80499 | 181580 | 1.870 | 9.520 | 11.370 | 12.570 | 0.060 | 0.000 | 8.290 | 0.010 | 0.020 | 0.040 |
| hybrid | 0 | words_256 | 5 | 78978 | 122855 | 1.730 | 3.920 | 5.600 | 6.500 | 0.060 | 0.010 | 3.300 | 0.010 | 0.050 | 0.040 |
| blockbpe | 128 | words_256 | 5 | 78978 | 183161 | 1.760 | 4.110 | 5.870 | 8.710 | 0.060 | 0.000 | 3.700 | 0.010 | 0.050 | 0.040 |
| blockbpe | 256 | words_256 | 5 | 78978 | 183161 | 3.930 | 3.440 | 7.450 | 9.040 | 0.060 | 0.000 | 3.260 | 0.010 | 0.050 | 0.040 |
| blockbpe | 512 | words_256 | 5 | 78978 | 183161 | 1.710 | 4.720 | 6.430 | 7.360 | 0.060 | 0.000 | 4.550 | 0.010 | 0.040 | 0.040 |
| blockbpe | 1024 | words_256 | 5 | 78978 | 183161 | 1.750 | 8.730 | 10.480 | 11.510 | 0.050 | 0.000 | 8.560 | 0.010 | 0.040 | 0.040 |
| hybrid | 0 | words_1024 | 5 | 78310 | 80849 | 2.200 | 5.180 | 7.280 | 8.240 | 0.060 | 0.010 | 4.910 | 0.010 | 0.130 | 0.040 |
| blockbpe | 128 | words_1024 | 5 | 78310 | 183064 | 2.570 | 12.400 | 15.460 | 16.390 | 0.050 | 0.000 | 12.150 | 0.010 | 0.140 | 0.040 |
| blockbpe | 256 | words_1024 | 5 | 78310 | 183064 | 1.580 | 8.600 | 10.180 | 11.110 | 0.050 | 0.000 | 8.370 | 0.010 | 0.120 | 0.040 |
| blockbpe | 512 | words_1024 | 5 | 78310 | 183064 | 2.100 | 7.920 | 10.860 | 13.720 | 0.060 | 0.000 | 7.660 | 0.010 | 0.130 | 0.040 |
| blockbpe | 1024 | words_1024 | 5 | 78310 | 183064 | 1.700 | 14.340 | 16.130 | 17.060 | 0.050 | 0.000 | 14.090 | 0.010 | 0.140 | 0.040 |
| hybrid | 0 | words_4096 | 5 | 77220 | 47897 | 1.650 | 22.600 | 24.260 | 25.230 | 0.050 | 0.010 | 22.340 | 0.010 | 0.150 | 0.040 |
| blockbpe | 128 | words_4096 | 5 | 77220 | 180890 | 1.730 | 86.490 | 88.200 | 89.190 | 0.050 | 0.000 | 86.250 | 0.010 | 0.130 | 0.040 |
| blockbpe | 256 | words_4096 | 5 | 77220 | 180890 | 1.800 | 59.980 | 61.740 | 62.750 | 0.060 | 0.000 | 59.730 | 0.010 | 0.140 | 0.040 |
| blockbpe | 512 | words_4096 | 5 | 77220 | 180890 | 1.700 | 44.010 | 45.720 | 46.710 | 0.050 | 0.000 | 43.720 | 0.010 | 0.160 | 0.040 |
| blockbpe | 1024 | words_4096 | 5 | 77220 | 180890 | 2.150 | 32.340 | 34.800 | 36.540 | 0.050 | 0.000 | 32.070 | 0.010 | 0.150 | 0.040 |

開跑前後的狀況：

```
before: 2026-12-02 08:04:15
uptime:  08:04:15 up 1 day, 10:27,  4 users,  load average: 0.04, 0.64, 1.57
who | wc -l: 0
gpu: util 0%, compute apps 0, 9 MiB used
worktree: /mnt/home/2026/shinewu/PP-BPE-project
git rev-parse HEAD: f27f86039576a7174ef281f05040101335bb3001
git status --porcelain:
  ?? results/blockbpe_20261202_0804/
  (end of git status)
after: 2026-12-02 08:13:14
uptime:  08:13:14 up 1 day, 10:36,  4 users,  load average: 1.73, 2.00, 1.93
who | wc -l: 0
gpu: util 13%, compute apps 0, 9 MiB used
worktree: /mnt/home/2026/shinewu/PP-BPE-project
git rev-parse HEAD: f27f86039576a7174ef281f05040101335bb3001
git status --porcelain:
  ?? results/blockbpe_20261202_0804/
  (end of git status)
```

每個設定的完整輸出在 `results/blockbpe_20261202_0804/raw/`，執行紀錄在 `results/blockbpe_20261202_0804/run.log`。

### K. Weak scaling（results/weak_20261203_0947）

`inputs.csv`：

| threads | target_bytes | bytes | words | tokens | seq_total_ms |
|---|---|---|---|---|---|
| 1 | 33554432 | 33554930 | 6471899 | 7347693 | 2415.88 |
| 2 | 67108864 | 67108996 | 12943817 | 14691462 | 4850.45 |
| 4 | 134217728 | 134218797 | 25897234 | 29350572 | 9573.51 |
| 8 | 268435456 | 268435924 | 51807422 | 58724351 | 19330.12 |
| 16 | 536870912 | 536871420 | 103599796 | 117388147 | 39052.99 |

`weak.csv`：

| set | threads | schedule | chunk | bytes | words | tokens | runs | pretok_ms | encode_ms | total_ms | total_min_ms | total_spikes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| best | 1 | static | 0 | 33554930 | 6471899 | 7347693 | 5 | 242.690 | 2050.870 | 2291.200 | 2271.790 | 0 |
| dyn16k | 1 | dynamic | 16384 | 33554930 | 6471899 | 7347693 | 5 | 244.960 | 2054.250 | 2299.210 | 2269.690 | 0 |
| best | 2 | guided | 1024 | 67108996 | 12943817 | 14691462 | 5 | 359.210 | 2163.400 | 2532.280 | 2496.220 | 0 |
| dyn16k | 2 | dynamic | 16384 | 67108996 | 12943817 | 14691462 | 5 | 351.650 | 2173.460 | 2529.750 | 2513.950 | 0 |
| best | 4 | dynamic | 16384 | 134218797 | 25897234 | 29350572 | 5 | 391.930 | 2122.610 | 2525.480 | 2487.650 | 0 |
| dyn16k | 4 | dynamic | 16384 | 134218797 | 25897234 | 29350572 | 5 | 388.180 | 2117.770 | 2513.370 | 2502.510 | 0 |
| best | 8 | guided | 1024 | 268435924 | 51807422 | 58724351 | 5 | 491.550 | 2351.930 | 2846.200 | 2817.320 | 0 |
| dyn16k | 8 | dynamic | 16384 | 268435924 | 51807422 | 58724351 | 5 | 502.070 | 2340.560 | 2846.360 | 2832.720 | 0 |
| best | 16 | dynamic | 16384 | 536871420 | 103599796 | 117388147 | 5 | 849.290 | 3193.500 | 4039.420 | 3981.080 | 0 |
| dyn16k | 16 | dynamic | 16384 | 536871420 | 103599796 | 117388147 | 5 | 854.860 | 3142.300 | 4022.740 | 3956.580 | 0 |

開跑前後的狀況：

```
before: 2026-12-03 09:47:28
uptime:  09:47:28 up 2 days, 12:10,  7 users,  load average: 0.52, 0.28, 0.16
who | wc -l: 0
gpu: util 0%, compute apps 0, 9 MiB used
worktree: /mnt/home/2026/shinewu/PP-BPE-project
git rev-parse HEAD: 95471752c756a1ddac063fec29978118cd8808d5
git status --porcelain:
  ?? results/weak_20261203_0947/
  ?? scripts/run_weak.sh
  (end of git status)
after: 2026-12-03 09:53:20
uptime:  09:53:20 up 2 days, 12:16,  7 users,  load average: 9.88, 4.46, 1.87
who | wc -l: 0
gpu: util 0%, compute apps 0, 9 MiB used
worktree: /mnt/home/2026/shinewu/PP-BPE-project
git rev-parse HEAD: 95471752c756a1ddac063fec29978118cd8808d5
git status --porcelain:
  ?? results/weak_20261203_0947/
  ?? scripts/run_weak.sh
  ?? scripts/weak_report.py
  (end of git status)
```

每個設定的完整輸出在 `results/weak_20261203_0947/raw/`，執行紀錄在 `results/weak_20261203_0947/run.log`。

### L. Thread 使用率（results/util_20261203_1003）

`cpu_time.csv`：

| version | threads | schedule | chunk | runs | wall_s | user_s | sys_s | cpus | util | total_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| omp | 1 | static | 0 | 3 | 37.950 | 35.590 | 2.330 | 1.000 | 1.000 | 36737.510 |
| omp | 2 | guided | 1024 | 3 | 21.420 | 38.240 | 3.220 | 1.937 | 0.969 | 20168.830 |
| omp | 4 | dynamic | 16384 | 3 | 11.310 | 37.710 | 3.350 | 3.641 | 0.910 | 10064.560 |
| omp | 8 | guided | 1024 | 3 | 7.020 | 42.340 | 3.980 | 6.623 | 0.828 | 5735.010 |
| omp | 16 | dynamic | 16384 | 3 | 5.230 | 57.140 | 5.730 | 12.031 | 0.752 | 4004.640 |
| cuda | 16 | - | - | 3 | 3.000 | 9.430 | 5.700 | 5.027 | 0.314 | 1254.590 |

`trace.csv`：

| name | input | threads | schedule | chunk | runs | total_off_ms | total_on_ms | overhead_pct | median_run |
|---|---|---|---|---|---|---|---|---|---|
| train8 | train | 8 | guided | 1024 | 5 | 5710.500 | 5550.810 | -2.80 | 4 |
| train16 | train | 16 | dynamic | 16384 | 5 | 4012.780 | 3926.410 | -2.15 | 5 |
| clust8_static | clustered | 8 | static | 0 | 5 | 3277.570 | 3311.880 | 1.05 | 1 |
| clust8_dyn64 | clustered | 8 | dynamic | 64 | 5 | 467.370 | 468.720 | 0.29 | 4 |

`raw/lanes_clustered.txt`：

```
input      : data/mixed/clustered.txt
bytes      : 5898622
words      : 751690  (short 746690, long 5000; threshold 64)
tokens     : 1450508
self-check : 0 mismatches vs encode_word
k_short unsorted: warps 23179  lane util (iterations) 0.3924  (lookups) 0.2292
k_short sorted  : warps 22600  lane util (iterations) 0.9859  (lookups) 0.9890
k_long          : words 5000  rounds 818848  active threads in lookup loop 0.7456  (mean 190.9 of 256)
```

`raw/lanes_train.txt`：

```
input      : data/wikitext-103/train.txt
bytes      : 539295549
words      : 104066999  (short 104066991, long 8; threshold 64)
tokens     : 117920140
self-check : 0 mismatches vs encode_word
k_short unsorted: warps 3252094  lane util (iterations) 0.3942  (lookups) 0.2302
k_short sorted  : warps 3212861  lane util (iterations) 0.9875  (lookups) 0.9902
k_long          : words 8  rounds 196  active threads in lookup loop 0.1687  (mean 43.2 of 256)
```

`raw/lanes_words_4096.txt`：

```
input      : data/long/words_4096.txt
bytes      : 258110
words      : 63  (short 0, long 63; threshold 64)
tokens     : 77220
self-check : 0 mismatches vs encode_word
k_short unsorted: warps 0  lane util (iterations) 0.0000  (lookups) 0.0000
k_short sorted  : warps 0  lane util (iterations) 0.0000  (lookups) 0.0000
k_long          : words 63  rounds 47960  active threads in lookup loop 1.0000  (mean 256.0 of 256)
```

`raw/lanes_words_64.txt`：

```
input      : data/long/words_64.txt
bytes      : 262079
words      : 4032  (short 1, long 4031; threshold 64)
tokens     : 80499
self-check : 0 mismatches vs encode_word
k_short unsorted: warps 1  lane util (iterations) 0.0312  (lookups) 0.0312
k_short sorted  : warps 1  lane util (iterations) 0.0312  (lookups) 0.0312
k_long          : words 4031  rounds 164867  active threads in lookup loop 0.1561  (mean 40.0 of 256)
```

開跑前後的狀況：

```
before: 2026-12-03 10:03:02
uptime:  10:03:02 up 2 days, 12:26,  7 users,  load average: 0.31, 1.04, 1.23
who | wc -l: 0
gpu: util 0%, compute apps 0, 9 MiB used
worktree: /mnt/home/2026/shinewu/PP-BPE-project
git rev-parse HEAD: 81403d5e220214e07213530b9ef280ccf943bb3d
git status --porcelain:
   M Makefile
   M src/main_omp.cpp
   M src/pretok_par.cpp
  ?? results/util_20261203_1003/
  ?? scripts/plot_gantt.py
  ?? scripts/run_util.sh
  ?? src/thread_trace.hpp
  ?? src/util_gpu_lanes.cpp
  (end of git status)
after: 2026-12-03 10:14:57
uptime:  10:14:57 up 2 days, 12:38,  7 users,  load average: 4.36, 4.63, 2.93
who | wc -l: 0
gpu: util 0%, compute apps 0, 9 MiB used
worktree: /mnt/home/2026/shinewu/PP-BPE-project
git rev-parse HEAD: 81403d5e220214e07213530b9ef280ccf943bb3d
git status --porcelain:
   M Makefile
   M src/main_omp.cpp
   M src/pretok_par.cpp
  ?? results/util_20261203_1003/
  ?? scripts/plot_gantt.py
  ?? scripts/run_util.sh
  ?? scripts/util_report.py
  ?? src/thread_trace.hpp
  ?? src/util_gpu_lanes.cpp
  (end of git status)
```

每次 trace 的原始資料在 `results/util_20261203_1003/raw/trace_*.csv`；圖由 `scripts/plot_gantt.py` 重新產生（指令在 `scripts/run_util.sh`）。

另外的兩個小實驗（臨時版本，未 commit；patch 與數字在 `results/util_20261203_1003/side_experiments.md`）：

```
# Side experiments (Task 11, 2026-12-03, after run_util.sh; implementer)

Not part of run_util.sh. Built from temporary copies of the sources in the scratchpad (not committed);
the patches are below so they can be redone. Machine: ws-2080ti-01, train, 8 threads, guided 1024,
--pretok par. These ran right after run_util.sh, with load 2.7-5.8 (mostly these runs themselves), so
the numbers are indicative; each comparison alternates the variants in the same loop.

## A. Why "trace on" was faster than "trace off" (trace.csv: train8 -2.80%, train16 -2.15%)

1. Reversed order (on first, then off), 4 pairs, encode phase1 ms:
   on 4422.80 / off 4598.41, on 4447.28 / off 4636.34, on 4560.66 / off 4633.09, on 4457.04 / off 4605.46
   -> not an order effect.
2. Alignment of the per-thread buffer headers (`std::vector<std::vector<int32_t>> tbuf(threads)`;
   every push_back in the encode loop writes the owning thread's header, 24 bytes each, so 8 headers
   share 3-4 cache lines): printed `tbuf.data() % 64` on test.txt:
   trace off: 0, trace on: 48 (the trace's own allocations shift the heap).
3. Padded headers (one 64-byte line per thread), 3 rounds, encode phase1 ms:
   round 1: orig_off 4618.16  orig_on 4428.68  pad_off 4278.52  pad_on 4260.91
   round 2: orig_off 4584.19  orig_on 4457.19  pad_off 4290.23  pad_on 4341.01
   round 3: orig_off 4563.99  orig_on 4433.17  pad_off 4280.35  pad_on 4317.34
   -> padded: on and off within ~1.5% of each other, and ~7% faster than the current code with the
      trace off. The current code has false sharing on the tbuf headers; how much it costs depends on
      where the heap happens to place the array. The trace itself adds no measurable cost.
   The padded build's output was checked with cmp against bpe_seq (test.txt): identical.
   Patch (src/main_omp.cpp):
     -            std::vector<std::vector<int32_t>> tbuf(threads); // per-thread token buffer
     +            struct alignas(64) PadVec { std::vector<int32_t> v; };
     +            std::vector<PadVec> tbuf(threads); // padded: one cache line per header
     and tbuf[x] -> tbuf[x].v in the three places that use it.

## B. The serial gap after the concat (trace: ~58 ms between pretok_concat and enc_alloc)

Explicitly freeing `parts` (the per-piece Span vectors, ~1.66 GB in total) at the end of
pretokenize_parallel, timed: 62.86 ms, 63.26 ms (2 runs). This is the gap: the destructor runs on the
master thread while the other threads wait.
   Patch (src/pretok_par.cpp, before `if (times) *times = tm; return out;`):
     {
         const double f0 = omp_get_wtime();
         std::vector<std::vector<Span>>().swap(parts);
         std::fprintf(stderr, "free parts: %.2f ms\n", (omp_get_wtime() - f0) * 1000);
     }
```

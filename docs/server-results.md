# 課程 server 上的三版本延遲比較（循序、OpenMP、CUDA）

量測日期 2026-12-01。這是**我們自己**在課程 server 上量的結果；`results.md` 是組員在另一台機器（2080 Ti 工作站）上的數據，
兩者不能直接相除，只能互相對照。

**GPU 為 GTX 1060 6GB（sm_61）**：第三次執行（`versions_run3.csv`）記錄了環境，節點 cmpt047。前兩次執行當時沒有記錄 GPU，
但 CUDA total 與第三次的差異（中位數 2.8% 與 2.6%）和前兩次之間的差異（2.3%）相同量級，所以**很可能是同一張卡**（推論，不是記錄）。
**本報告的主結論只用 GTX 1060（節點 cmpt047）**，因為它有三次重複與完整的條件記錄。另有一次在 RTX 5050 節點（cmpt046）的執行，只放在「與 RTX 5050 的對照」一節，不併入主結論；每次實驗仍以 `.conditions.txt` 為準。

![三版本延遲與加速](img/versions.svg)

## 環境與方法

| 項目 | 內容 | 確定程度 |
|---|---|---|
| 啟動方式 | `run -c 6 -- bash scripts/bench_versions.sh -n 20 -o versions.csv` | 確定 |
| `run -c` 上限 | 6 | 確定（使用者實測） |
| GPU | NVIDIA GeForce GTX 1060 6GB（sm_61，驅動 570.86.10，6,144 MiB，執行時使用率 2%）；`bpe_cuda` 自己也回報 `GTX 1060 6GB, sm_61` | 確定（run3 的 `.conditions.txt`）；run1、run2 為推論（見上） |
| 節點與 CPU | 節點 cmpt047；Intel Core i5-10500 @ 3.10 GHz，節點上顯示 12 個 CPU，`SLURM_CPUS_ON_NODE=6`，程式看得到 6 個 | 確定（run3） |
| 實體核心 | 配給的 6 個 CPU 之間沒有 hyper-thread 共用：用 `scripts/probe_ht.sh` 讓同一個單 thread 程式（約 4.4 秒）釘在任兩個 CPU 上同時跑，15 對的變慢倍率都是 0.99 到 1.02（共用核心預期約 1.4 以上）。KVM 內的 `lscpu` 看不出拓撲，所以用量的 | 確定（2026-12-01，一次量測，每對 3 次中位數） |
| 節點差異 | 不同節點的 GPU 不同：cmpt047 為 GTX 1060，cmpt046 為 RTX 5050（見 `results/server_pretok_20261201/pretok.conditions.txt`）。每次實驗以 `.conditions.txt` 為準 | 確定 |
| 其他 | GPU 是否與他人共用未驗證。先前有一次單次執行（test 切分）回報過另一張 GPU，**本報告不採用該次數據** | 未驗證 |
| CUDA 的 binary | 先前沒有確認為哪個架構編譯；run3 在 GTX 1060 上能執行，所以含有 sm_61 的程式碼 | 推論 |
| OpenMP | 6 threads，`--schedule guided`（預設 chunk），`--pretok par`（平行 pretokenize） | 確定（腳本內設定） |
| CUDA | `--threads 6`（CPU 端 pretokenize 的 thread 數），`--no-selftest` | 確定（腳本內設定） |
| 輸入 | `scripts/make_workload.py` 把 WikiText-103 test 的開頭截成 15 種長度（500 到 20 萬 token，以 bytes 估算，實際 token 數見表） | 確定 |
| 統計 | 每格 20 次，丟掉 1 次暖機，取中位數（CSV 只存中位數，沒有 min / max） | 確定 |
| 正確性 | 每個版本在計時前先用 `cmp` 與循序 naive 的輸出比對，不一致就中止；所以所有格子的輸出皆與循序版逐位元組相同 | 確定 |

計時範圍：total = pretokenize + encode（各程式自己的計時器）。CUDA 的 **e2e** 另外加上 pinned memory 的配置與 pin；
**CUDA context 建立（約 200 ms）與 hash table 上傳（約 200 ms）是一次性成本，不計入**。speedup 的分母是循序 naive 的 total。
原始資料：[results/server_versions_20261201/versions.csv](../results/server_versions_20261201/versions.csv)。

## 結果表（單位 ms，中位數）

| token | 循序 total | OpenMP total | CUDA total | CUDA e2e | OpenMP 加速 | CUDA 加速（e2e） |
|---|---|---|---|---|---|---|
| 397 | 0.150 | 0.530 | 0.630 | 1.325 | 0.28× | 0.11× |
| 984 | 0.330 | 0.560 | 0.670 | 1.410 | 0.59× | 0.23× |
| 1,940 | 0.650 | 0.685 | 0.705 | 1.425 | 0.95× | 0.46× |
| 2,870 | 0.935 | 0.775 | 0.710 | 1.540 | 1.21× | 0.61× |
| 4,942 | 1.610 | 0.905 | 0.770 | 1.545 | 1.78× | 1.04× |
| 7,526 | 2.470 | 1.025 | 0.860 | 1.875 | 2.41× | 1.32× |
| 9,972 | 3.205 | 1.245 | 0.860 | 1.910 | 2.57× | 1.68× |
| 15,540 | 4.680 | 1.650 | 0.965 | 1.945 | 2.84× | 2.41× |
| 20,590 | 6.235 | 2.025 | 1.040 | 2.065 | 3.08× | 3.02× |
| 30,456 | 9.355 | 2.805 | 1.315 | 2.180 | 3.34× | 4.29× |
| 50,191 | 15.615 | 3.975 | 1.630 | 2.485 | 3.93× | 6.28× |
| 76,336 | 24.610 | 5.390 | 2.180 | 3.235 | 4.57× | 7.61× |
| **101,081** | **31.795** | **7.665** | **2.525** | **3.700** | **4.15×** | **8.59×** |
| 151,334 | 48.285 | 11.125 | 3.765 | 4.820 | 4.34× | 10.02× |
| 200,198 | 64.525 | 14.035 | 4.765 | 6.030 | 4.60× | 10.70× |

## 交叉點（內插，非實測點）

| 比較 | 交叉點 |
|---|---|
| OpenMP 勝過循序 | 約 2.1K token（約 10 KB） |
| CUDA（e2e）勝過循序 | 約 4.7K token（約 21 KB） |
| CUDA（不含 pin 與 alloc 的 total）勝過循序 | 約 2.1K token |
| CUDA（e2e）勝過 OpenMP | 約 21K token |

與組員在 2080 Ti 上的結論（8.6 KB 循序較快、99.7 KB 時 CUDA 較快）一致。

### 重複性：同一天的第二次完整執行

2026-12-01 15:01 又跑了一次同一個指令（[versions_run2.csv](../results/server_versions_20261201/versions_run2.csv)；
第一次是 14:46 左右）。逐格比較兩次的中位數：

| 欄位 | 兩次差異的中位數 | 最大差異 |
|---|---|---|
| 循序 total | 1.2% | 3.0% |
| OpenMP total | 2.9% | 14.3% |
| CUDA total（不含 pin 與 alloc） | 2.3% | 5.8% |
| CUDA e2e | 6.0% | **20.4%** |

- 循序與 CUDA total 很穩定；OpenMP 與 **CUDA e2e 較不穩**（e2e 含 pinned memory 的配置，單次成本大且變動大）。
- 交叉點因此是**範圍**而不是單一數字：OpenMP 勝過循序約 2.1K（兩次一致）；CUDA e2e 勝過循序約 **4.7K 到 5.5K**；CUDA e2e 勝過 OpenMP 約 **17K 到 21K**。
- 兩次的 100K token：循序 31.8 / 31.9 ms，OpenMP 7.7 / 7.2 ms，CUDA e2e 3.70 / 3.42 ms。
- 第三次執行（[versions_run3.csv](../results/server_versions_20261201/versions_run3.csv)，附 `.conditions.txt`）是第一次有環境紀錄的：
  GTX 1060 6GB。它與前兩次的差異：循序 total 中位數 0.5% 到 0.7%，OpenMP 2.1% 到 2.3%，CUDA total 2.6% 到 2.8%，CUDA e2e 5.9%（最大 22% 到 24%）。
  100K token：循序 31.7 ms、OpenMP 7.24 ms、CUDA e2e 3.75 ms（total 2.63 ms）。
- 前兩次執行當時沒有記錄 GPU（記錄環境的修改當時還沒推到 server）。

## 觀察

1. **長 context 時加速明顯。** 100K token（接近一個 128K context 模型的常見用量）：循序 31.8 ms，OpenMP 7.7 ms，CUDA 3.7 ms
   （不含 pin 與 alloc 為 2.5 ms），單次呼叫省下約 24 到 29 ms。
2. **OpenMP 的 encode 擴展得很好，pretokenize 幾乎沒有。** 200K token：encode 59.5 → 10.7 ms（5.5 倍，6 threads 的效率約 0.92），
   pretokenize 5.07 → 2.86 ms（只有 1.8 倍）。所以 total 只有 4.6 倍，pretokenize 占 OpenMP total 的約 20%。
3. **CUDA 的瓶頸轉到 CPU 端。** 200K token：encode 2.0 ms（相對循序的 encode 約 30 倍），但 pretokenize 2.78 ms 比 encode 還大，
   total 只有 13.5 倍、e2e 10.7 倍。100K token 的 e2e 3.70 ms 中：pretokenize 1.46 ms（39%）、encode 1.06 ms（29%）、
   pin 與 alloc 約 1.18 ms（32%）。
4. **平行 pretokenize 有固定成本。** 397 token 時它要 0.48 ms（OpenMP 與 CUDA 皆然），循序只要 0.01 ms；要到約 40K token 才比循序 pretokenize 快
   （30K：0.91 對 0.67 ms；50K：1.04 對 1.27 ms）。因此小輸入時這個固定成本是兩個平行版本輸給循序的主因。
5. **CUDA 的 pin 與 alloc 約 0.8 到 1.3 ms，是每次呼叫的固定成本**；若像服務那樣預先配置、重複使用 buffer，這部分可以不計入（組員的 `--batch-words`
   模式即是為此，但本次沒有量那種用法）。

## 循序 pretokenize 能否降低交叉點（`bench_pretok.sh`）

觀察 4 說平行 pretokenize 有約 0.5 ms 的固定成本；這一節實測「小輸入改用循序 pretokenize」是否降低交叉點。
同一支腳本跑了兩次：**主結果為 GTX 1060（cmpt047，2026-12-01 17:06，[results/server_pretok_20261201_gtx1060/](../results/server_pretok_20261201_gtx1060/)）**，
另一次在 RTX 5050（cmpt046，16:58，[results/server_pretok_20261201/](../results/server_pretok_20261201/)）作為對照。
每種變體計時前都與循序輸出 `cmp` 一致。

GTX 1060（單位 ms，e2e 中位數；CUDA 含 pin）：

| token | 循序 | OpenMP 平行 pretok | OpenMP 循序 pretok | CUDA 平行 pretok | CUDA 循序 pretok |
|---|---|---|---|---|---|
| 397 | 0.14 | 0.53 | 0.54 | 1.34 | 1.17 |
| 1,940 | 0.64 | 0.65 | 0.61 | 1.60 | 1.28 |
| 4,942 | 1.59 | 0.81 | 0.84 | 1.45 | 1.37 |
| 9,972 | 3.19 | 1.17 | 1.27 | 1.66 | 1.50 |
| 20,590 | 6.22 | 1.96 | 2.10 | 2.12 | 1.75 |
| 50,191 | 15.63 | 3.81 | 4.17 | 2.40 | 2.69 |
| 101,081 | 31.90 | 7.90 | 8.85 | 3.81 | 4.66 |
| 200,198 | 64.02 | 14.16 | 17.06 | 5.90 | 8.05 |

交叉點（內插，單次執行）：

| 比較 | 1060 平行 pretok | 1060 循序 pretok | 5050 平行 | 5050 循序 |
|---|---|---|---|---|
| OpenMP 勝過循序 | 約 2.0K token | 約 1.8K | 約 1.7K | 約 1.6K |
| CUDA（e2e）勝過循序 | 約 4.5K | 約 4.0K | 約 3.6K | 約 2.9K |
| CUDA 勝過 OpenMP（同種 pretok） | 約 24K | 約 15K | 約 16K | 約 9K |
| 平行 pretok 開始比循序 pretok 好（CUDA） | 約 3.4 萬 | | 約 4.4 萬 | |

- **兩張 GPU 的方向一致：循序 pretokenize 對 CUDA 有幫助，對 OpenMP 幾乎沒有。** 1060 上 CUDA 勝過 OpenMP 的交叉點從約 24K 降到約 15K，
  勝過循序從約 4.5K 降到約 4.0K；OpenMP 只動約 0.2K。
- **約 3.4 萬 token 以上要用平行 pretokenize**（1060）。之後循序 pretokenize 成為瓶頸（200K：CUDA 8.05 對 5.90 ms，OpenMP 17.1 對 14.2 ms）。
  所以做法是依輸入大小選擇 pretokenize 模式：小輸入循序、大輸入平行。
- 平行 pretokenize 的固定成本再次看到（397 token：0.48 ms 對 0.01 ms）。
- 注意：CUDA e2e 雜訊較大（pin 的成本會變動），0.2 ms 以內的單格差異不應解讀；交叉點是內插值，各只有一次執行。
  絕對的交叉點不是一個定值（1060 與 5050 差 0.5 到 1.5 倍），可靠的是方向與數量級。

## 與 RTX 5050 的對照（僅定性，不併入主結論）

`pretok.csv`（節點 cmpt046，RTX 5050）的 `seq`、`omp-par`、`cuda-par` 三列設定與 `bench_versions.sh` 相同。下表每個節點都用**自己那次執行的循序**算加速，不跨節點相除。

| token | 1060：循序 / OpenMP / CUDA e2e (加速) | 5050：循序 / OpenMP / CUDA e2e (加速) |
|---|---|---|
| 4,942 | 1.60 / 0.86 / 1.51 (1.06×) | 1.95 / 0.94 / 1.66 (1.18×) |
| 20,590 | 6.24 / 2.00 / 1.88 (3.33×) | 6.79 / 2.06 / 1.86 (3.65×) |
| 101,081 | 31.70 / 7.24 / 3.75 (8.46×) | 32.74 / 7.93 / 3.05 (10.74×) |
| 200,198 | 63.56 / 14.24 / 5.97 (10.65×) | 65.00 / 14.02 / 4.97 (13.08×) |

單位 ms，中位數。1060 為 run3（20 次），5050 為單次執行（20 次）。

- 兩個節點的交叉點很接近（CUDA 勝過循序：約 4.7K 與約 3.6K token；內插值、單次，差異不宜解讀為 GPU 效應）。
- 長輸入時 5050 的 CUDA e2e 低約 15 到 20%（100K：3.05 對 3.75 ms），但 CUDA total 的降幅更大（2.0 對 2.6 ms），e2e 仍有 pretokenize 與 pin 這些與 GPU 無關的 CPU 端成本，所以換更新的 GPU 不會讓延遲等比下降。
- **兩節點的 CPU 不完全相同**：5050 節點的循序在 1K 到 5K token 慢約 20%（4,942：1.95 對 1.60 ms），100K 以上只差 3 到 5%。所以跨節點的差異不能全歸因於 GPU。
- 只有一次執行；要把它升為主結論，需要在 5050 節點再重複並保留 `.conditions.txt`。

## 限制與尚未驗證

- 觀察 4 的「若改用循序 pretokenize」已用 `bench_pretok.sh` 實測（見上一節，僅 RTX 5050 的一次執行）；觀察 5 的「預先配置後的成本」仍是**推論**。
- OpenMP 各 thread 的時間不一致（先前單次量測：兩個約 12 ms、四個約 18 ms，工作量相同）原先疑似與 hyper-thread 有關，但 `probe_ht.sh` 顯示 6 個 CPU 之間沒有互相干擾（見環境表），**這個解釋不成立**；原因未明（可能是該次執行時其他使用者的負載、或 thread 的 CPU 頻率差異），需要時再用每個 thread 的計時多量幾次。
- 輸入只有 WikiText 前綴（英文維基散文）；沒有程式碼、JSON 或長 word 的資料。CUDA 的長 word 路徑（超過 64 bytes）在這些輸入裡**完全沒被執行**，正確性待另外驗證。
- 只量單次呼叫的延遲，沒有量多個請求同時進來的情況，也沒有與 GPU 推論同時競爭 CPU 的情況。
- CUDA 的一次性成本（context、table 上傳約 400 ms）不計入；對只處理一次的任務，這比整個 tokenization 還貴。
- 每格只有中位數，沒有範圍；單次量測的雜訊約 7%，所以相差 7% 以內的格子（例如 OpenMP 在 20K 到 30K 之間的小幅起伏）不應過度解讀。

## 重現

```
git checkout feat/analysis
make bin/bpe_seq bin/bpe_omp
make cuda NVCC=$(which nvcc) CUDA_ARCH=sm_120
python scripts/make_workload.py
run -c 6 -- bash scripts/bench_versions.sh -n 20 -o versions.csv
python scripts/plot_versions.py versions.csv -o docs/img/versions.svg
```

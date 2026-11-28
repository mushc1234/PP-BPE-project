# BlockBPE 對照（`--kernel blockbpe`）

## 來源

[venugopalkadamba/gpu-tokenizer](https://github.com/venugopalkadamba/gpu-tokenizer)（Apache-2.0）的
`gputok_blockbpe_optimized.cu`，實作 BlockBPE（arXiv:2507.11941）的 Algorithm 1。我們把它的 kernel
`bpe_merge_kernel_blockbpe` 移植成 `src/bpe_cuda.cu` 的 `k_blockbpe`。

## 保留的部分（和原 repo 相同）

- 一個 block 處理一個序列；每個 thread 以 stride = blockDim 查自己負責的 pair，保留最小的 (rank, position)。
- shared memory 的 tree reduction 求 argmin，同 rank 取最左邊的位置。
- 每一輪只 merge 一個 pair（最左邊的那個），再用 double buffer 把後面的 token 往左移一格。
- block 大小預設 512（原 repo 的 `BLOCK_SIZE`），可用 `--bbpe-block 128|256|512|1024` 改。

## 改掉的部分（為了接上我們的架構）

| 原 repo | 這裡 | 原因 |
|---|---|---|
| 不做 regex pretokenize，整段 byte 每 2048 token 硬切一段 | 用我們的 pretokenize，一個 word 一個 block | 原 repo 的輸出和 GPT-2／tiktoken 不同（Pride and Prejudice：155,780 vs 153,086 個 token），無法用 `cmp` 驗證 |
| `cuco::static_map` | 我們自己的 open addressing hash table（`lookup()`） | 只比較 kernel 設計；也符合「不用現成平行函式庫」 |
| 超過 shared memory 的序列直接跳過 | 超過 `SMEM_WORD`（2048 bytes）的 word 用 `k_long` 的 global workspace | 不能漏掉任何 word |
| 自己的 H2D／D2H 與輸出格式 | 寫進 `scratch`／`count`，共用 scan、compact、D2H | pipeline 其他部分完全相同，差異只來自 kernel |

每輪只 merge 最左邊一個，和 `encode_word` 每輪把最佳 pair 全部由左到右 merge 結果相同：merge 產生的新 pair，rank 一定比這一輪的大。

## 用法

```
make cuda
bin/bpe_cuda data/wikitext-103/train.txt --kernel blockbpe --bbpe-block 512 -o ids_bbpe.bin
bin/bpe_seq  data/wikitext-103/train.txt --algo naive -o ids_ref.bin
cmp ids_bbpe.bin ids_ref.bin
```

`--kernel blockbpe` 時 `--long-threshold`、`--sort` 不作用；`stage gpu` 裡的 `k_long` 欄是 `k_blockbpe` 的時間，
`k_short` 欄只剩把 `count` 清零；`long rounds` 是所有 word 的 merge 輪數總和。

完整實驗：`bash scripts/run_blockbpe.sh`（hybrid 與 blockbpe 128／256／512／1024，輸入為 train、
`data/mixed`、`data/long`，每個設定計時前都先 `cmp`），結果在 `results/blockbpe_<date>/blockbpe.csv`。

## 驗證狀態

- 在沒有 GPU 的環境用 nvcc 12.0、`-arch=sm_75` 編譯通過，無 warning；`k_blockbpe` 用 29–30 個 register、17–25 KB shared memory。
- 用 CPU 逐階段模擬 `k_blockbpe`（每個 `__syncthreads` 之間的階段對所有 thread 跑完），在 Pride and Prejudice
  加上長度 65–5000 的合成長 word（共 152,410 個 word，含超過 2048 bytes 的）上，block 128／512 和 `encode_word` 全部一致。
- **尚未在 GPU 上執行**：要在 ws-2080ti-01 跑 `run_blockbpe.sh` 才算驗證完成。

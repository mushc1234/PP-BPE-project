#!/usr/bin/env python3
"""Generate docs/results.md from the output directory of scripts/run_m4.sh (stdlib only).

Usage: python3 scripts/make_results.py results/m4_<date> [-o docs/results.md]

Layout (REVIEW.md D38, D39):
  1. comparison table: one row per version, train encode / total / end-to-end, speedup, tokens/s
  2. what made it faster / slower: one entry per factor with the same-machine A/B numbers,
     the reason, and the evidence level (measured / inferred)
  3. appendix: full tables and measurement conditions
A run made with `run_m4.sh -q` is marked as a trial run (試跑) everywhere.
"""
import argparse
import csv
import os
import re
from pathlib import Path

import blockbpe_report  # scripts/blockbpe_report.py (Task 9)
import util_report  # scripts/util_report.py (Task 11)
import weak_report  # scripts/weak_report.py (Task 10)
import crossover_report  # scripts/crossover_report.py (Task 7 / Task 8)


# ------------------------------------------------------------------ helpers
def read_csv(path):
    p = Path(path)
    if not p.exists():
        return []
    with open(p, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v) if v not in ("", "nan") else None
            except (TypeError, ValueError):
                pass
    return rows


def ms(x, digits=None):
    if x is None:
        return "—"
    if digits is None:
        digits = 0 if x >= 1000 else (1 if x >= 100 else 2)
    return f"{x:,.{digits}f}"


def ratio(a, b, digits=2):
    if a is None or b is None or b == 0:
        return "—"
    return f"{a / b:.{digits}f}×"


def pct(a, b):
    """change from a to b in percent"""
    if a is None or b is None or a == 0:
        return "—"
    return f"{100.0 * (b - a) / a:+.1f}%"


def verdict(before, after, better, worse):
    """direction text decided by the measured numbers (lower time = better)"""
    if before is None or after is None:
        return "—"
    if after < before * 0.98:
        return better
    if after > before * 1.02:
        return worse + "（**本次量測和預期相反**）"
    return "差異在 ±2% 內（本次量測看不出效果）"


def rate(x):
    if x is None:
        return "—"
    return f"{x / 1e6:,.1f} M" if x >= 1e5 else f"{x / 1e3:,.1f} K"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out) + "\n"


def csv_table(rows, cols=None):
    if not rows:
        return "(沒有資料)\n"
    cols = cols or list(rows[0].keys())
    def fmt(v):
        if isinstance(v, float):
            return f"{v:g}" if abs(v) < 1e6 else f"{v:.0f}"
        return "" if v is None else str(v)
    return table(cols, [[fmt(r.get(c)) for c in cols] for r in rows])


def first(rows, **cond):
    for r in rows:
        if all(r.get(k) == v for k, v in cond.items()):
            return r
    return None


def best(rows, **cond):
    cand = [r for r in rows if all(r.get(k) == v for k, v in cond.items()) and r.get("total_ms") is not None]
    return min(cand, key=lambda r: r["total_ms"]) if cand else None


def chunk_name(c):
    return "預設" if c in (0, 0.0, None) else str(int(c))


def raw_field(path, key):
    """first value of '<key> : <number>' in a raw output file"""
    p = Path(path)
    if not p.exists():
        return None
    m = re.search(r"^" + re.escape(key) + r"\s*:\s*([0-9.]+)", p.read_text(), re.M)
    return float(m.group(1)) if m else None


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("-o", "--out", default="docs/results.md")
    ap.add_argument("--crossover", action="append", default=[],
                    help="Task 7 run directory (size.csv + raw/); repeat for run1, run2 (D46)")
    ap.add_argument("--warm", action="append", default=[],
                    help="Task 8 cold/warm run directory (size_warm.csv + raw/); repeat for run1, run2 (D48)")
    ap.add_argument("--blockbpe", default=None,
                    help="Task 9 run directory of scripts/run_blockbpe.sh (blockbpe.csv + raw/)")
    ap.add_argument("--weak", default=None,
                    help="Task 10 run directory of scripts/run_weak.sh (weak.csv + inputs.csv + raw/)")
    ap.add_argument("--util", default=None,
                    help="Task 11 run directory of scripts/run_util.sh (cpu_time.csv, trace.csv, raw/)")
    args = ap.parse_args()
    d = Path(args.run_dir)
    # Paths shown in the document are relative to the repo that holds the output (docs/..).
    repo_root = Path(args.out).resolve().parent.parent
    shown = os.path.relpath(d.resolve(), repo_root)

    system = (d / "system.txt").read_text() if (d / "system.txt").exists() else ""
    quick = "quick: 1" in system
    log = (d / "run.log").read_text() if (d / "run.log").exists() else ""
    conditions = (d / "conditions.txt").read_text() if (d / "conditions.txt").exists() else ""
    cpu = re.search(r"Model name:\s*(.+)", system)
    cpu = cpu.group(1).strip() if cpu else "?"
    phys = re.search(r"physical cores: (\d+)\s+nproc: (\d+)", system)
    phys_cores, nproc = (int(phys.group(1)), int(phys.group(2))) if phys else (8, 16)
    gpu = re.search(r"^(NVIDIA[^,]+), ([0-9.]+), (\d+ MiB)", system, re.M)
    gpu_s = f"{gpu.group(1)}（driver {gpu.group(2)}，{gpu.group(3)}）" if gpu else "?"
    host = re.search(r"host: (\S+)", system)
    host = host.group(1) if host else "?"
    gitrev = re.search(r"^git: (.+)$", system, re.M)
    gitrev = gitrev.group(1) if gitrev else "?"
    sections = re.findall(r"^=== (\d\w*) .*?(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\s+load ([0-9. ]+)$", log, re.M)
    ends = re.findall(r"^--- end of .*?(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\s+load ([0-9. ]+)$", log, re.M)
    t_start = sections[0][1] if sections else "?"
    t_end = ends[-1][0] if ends else "?"
    loads = [float(x[2].split()[0]) for x in sections] + [float(x[1].split()[0]) for x in ends]
    load_s = f"{min(loads):.2f}–{max(loads):.2f}" if loads else "?"

    seq = read_csv(d / "seq.csv")
    omp = read_csv(d / "omp_main.csv")
    cuda = read_csv(d / "cuda.csv")
    batch = read_csv(d / "cuda_batch.csv")
    size = read_csv(d / "size.csv")
    sc_on, sc_off = read_csv(d / "omp_scratch_on.csv"), read_csv(d / "omp_scratch_off.csv")
    pt_seq, pt_par = read_csv(d / "omp_pretok_seq.csv"), read_csv(d / "omp_pretok_par.csv")
    zf_b, zf_a = read_csv(d / "omp_zerofill_before.csv"), read_csv(d / "omp_zerofill_after.csv")
    mix_c, mix_s = read_csv(d / "omp_mixed" / "omp_clustered.csv"), read_csv(d / "omp_mixed" / "omp_shuffled.csv")

    main_name = "test" if quick else "train"
    seq_main = [r for r in seq if r["input"] == main_name]
    naive = first(seq_main, algo="naive")
    heap = first(seq_main, algo="heap")
    base = naive["total_ms"] if naive else None
    tokens = raw_field(d / "raw" / f"seq_{main_name}_naive.txt", "tokens")
    words = raw_field(d / "raw" / f"seq_{main_name}_naive.txt", "words")
    nbytes = raw_field(d / "raw" / f"seq_{main_name}_naive.txt", "bytes")
    cu = first(cuda, variant="default")

    L = []
    w = L.append
    trial = "（**試跑**：quick 模式，輸入是 WikiText test，每項只量 1 次，數字只用來檢查格式）" if quick else ""
    w(f"# 結果{'（試跑）' if quick else ''}\n")
    rel = lambda x: os.path.relpath(Path(x).resolve(), repo_root)
    cmd_extra = "".join(f" --crossover {rel(x)}" for x in args.crossover) + "".join(f" --warm {rel(x)}" for x in args.warm)
    if args.blockbpe:
        cmd_extra += f" --blockbpe {rel(args.blockbpe)}"
    if args.weak:
        cmd_extra += f" --weak {rel(args.weak)}"
    if args.util:
        cmd_extra += f" --util {rel(args.util)}"
    w(f"由 `python3 scripts/make_results.py {shown}{cmd_extra}` 產生，不要手改。{trial}\n")

    # ------------------------------------------------------------ 1. comparison table
    w(f"## 1. 結果對照表（{main_name}）\n")
    rows = []

    def tps(t):
        return rate(tokens / (t / 1000)) if tokens and t else "—"

    def add(name, enc, tot, e2e, note=""):
        rows.append([name, ms(enc), ms(tot), ms(e2e), ratio(base, tot), ratio(base, e2e), tps(tot), "是（cmp）", note])

    if naive:
        add("sequential naive", naive["encode_ms"], naive["total_ms"], naive["total_ms"], "speedup 的分母")
    if heap:
        add("sequential heap", heap["encode_ms"], heap["total_ms"], heap["total_ms"])
    for t in (phys_cores, nproc):
        b = best(omp, threads=t)
        if b:
            label = f"OpenMP {t} threads" + ("（HT）" if t > phys_cores else "")
            add(label, b["encode_ms"], b["total_ms"], b["total_ms"], f"{b['schedule']}，chunk {chunk_name(b['chunk'])}，平行 pretokenize")
    if cu:
        add("CUDA", cu["encode_ms"], cu["total_ms"], cu["end_to_end_ms"], "pretokenize 在 CPU（16 threads）")
    w(table(["版本", "encode (ms)", "total (ms)", "end-to-end (ms)", "speedup (total)", "speedup (e2e)",
             "tokens/s", "逐 token 一致", "設定"], rows))
    w("")
    w(f"- 機器：`{host}`，{cpu}（{phys_cores} 實體核心／{nproc} 邏輯核心），{gpu_s}。")
    w(f"- 量測時段：{t_start} – {t_end}；每段開始／結束的 1 分鐘 load average：{load_s}。"
      + (f"\n- 開跑前後的狀況：\n\n```\n{conditions.strip()}\n```" if conditions else ""))
    w(f"- 重複次數：{main_name} 每項 {int(naive['runs']) if naive else '?'} 次（另加 1 次暖機），表中是中位數；完整範圍在附錄的 raw 輸出。")
    w("- total = pretokenize + encode。CUDA 的 encode 包含 CPU 端的 pack、H2D、所有 kernel 與 D2H；"
      "end-to-end 另外加上 pinned memory 的配置與 text 的 pin（CUDA context 建立和 hash table 上傳是一次性成本，不計入）。")
    w("- 「逐 token 一致」：每個量測的設定在計時前都先用 `cmp` 和 `bpe_seq --algo naive` 的輸出比對（`run_m4.sh`），不一致會直接中止。")
    w("- 組員在課程 server 上量的 sequential naive（train，5 次中位數）是 total 39,053 ms（`docs/baseline-results.md` §1）。"
      "**不同機器，不能和上表直接相除。**")
    w(f"- 程式版本：`{gitrev}`。\n")

    # ------------------------------------------------------------ 2. faster / slower
    w("## 2. 變快／變慢的因素\n")
    w("每一項：方向、同一台機器上的 A/B 數字、原因（初稿，待審查）、證據等級（已查證＝有量測；推斷＝理論或估算）。\n")
    items = []

    def item(title, direction, ab, reason, level, extra=()):
        items.append((title, direction, ab, reason, level, list(extra)))

    # thread scaling
    s1 = best(omp, threads=1)
    s8 = best(omp, threads=phys_cores)
    s16 = best(omp, threads=nproc)
    if s1 and s8 and s16:
        item("OpenMP 多執行緒", "變快",
             f"total：1 thread {ms(s1['total_ms'])} ms → {phys_cores} threads {ms(s8['total_ms'])} ms（{ratio(base, s8['total_ms'])}，"
             f"efficiency {s8['efficiency']:.2f}）→ {nproc} threads {ms(s16['total_ms'])} ms（{ratio(base, s16['total_ms'])}）",
             "每個 word 的 encode 互相獨立，平行度等於 word 數；沒有共享寫入，只在最後做一次 prefix sum。",
             "已查證")
        item(f"Hyper-threading（{phys_cores} → {nproc} threads）", "變快，但效率下降",
             f"total {ms(s8['total_ms'])} → {ms(s16['total_ms'])} ms（{ratio(s8['total_ms'], s16['total_ms'])}）；"
             f"efficiency {s8['efficiency']:.2f} → {s16['efficiency']:.2f}",
             f"超過 {phys_cores} 個 thread 時兩個 thread 共用一個實體核心的執行單元；encode 是 hash lookup 為主、IPC 低（約 1），"
             "所以 HT 還能填補部分 stall，但每個 thread 變慢。", "已查證（數字）／推斷（原因）")
    # dynamic chunk 1
    for t in (phys_cores, nproc):
        d1 = first(omp, threads=t, schedule="dynamic", chunk=0.0)
        bt = best(omp, threads=t)
        if d1 and bt:
            item(f"排程開銷：dynamic、chunk 1（{t} threads）", "變慢",
                 f"encode {ms(d1['encode_ms'])} ms vs 最好的 {bt['schedule']}/{chunk_name(bt['chunk'])} {ms(bt['encode_ms'])} ms"
                 f"（慢 {ratio(d1['encode_ms'], bt['encode_ms'])}）",
                 "WikiText 一個 word 約 5 bytes，encode 只要約 0.3 µs；chunk 1 時每個 word 都要原子地搶一次共用計數器，"
                 "排程開銷和工作量同一個數量級。", "已查證")
            break
    # load balance
    if mix_c:
        for t in (phys_cores, nproc):
            st = first(mix_c, threads=t, schedule="static", chunk=0.0)
            gd = first(mix_c, threads=t, schedule="guided", chunk=0.0)
            dy = best(mix_c, threads=t, schedule="dynamic")
            if st and dy:
                item(f"Load imbalance：長 word 集中在檔案前段（mixed clustered，{t} threads）", "變慢（static、guided）",
                     f"imbalance（max/mean）static {st['imbalance']:.2f}、guided {gd['imbalance']:.2f}、dynamic {dy['imbalance']:.2f}；"
                     f"encode static {ms(st['encode_ms'])} ms vs dynamic {ms(dy['encode_ms'])} ms",
                     "static 把前 1/T 的 word 整段給 thread 0，而 5,000 個長 word（占 93% 的 encode 時間）都在那一段；"
                     "guided 的第一塊大小約為剩餘量／T，一樣把它們包在一起。dynamic 小 chunk 才能分散。", "已查證")
                break
    # pretok par
    for t in (phys_cores, nproc):
        a, b = first(pt_seq, threads=t), first(pt_par, threads=t)
        if a and b:
            item(f"平行 pretokenize（{t} threads）", verdict(a["pretok_ms"], b["pretok_ms"], "變快", "變慢"),
                 f"pretokenize {ms(a['pretok_ms'])} → {ms(b['pretok_ms'])} ms（{ratio(a['pretok_ms'], b['pretok_ms'])}）；"
                 f"total {ms(a['total_ms'])} → {ms(b['total_ms'])} ms",
                 "sequential pretokenize 是 Amdahl 的序列部分；在安全切點（D6）切塊後各塊獨立。"
                 "加速不到 thread 數，因為各塊仍要串接、Span 陣列的 page fault 與記憶體頻寬。", "已查證")
            break
    # zero fill
    for t in (phys_cores, nproc):
        a, b = first(zf_b, threads=t), first(zf_a, threads=t)
        if a and b:
            item(f"大陣列的單執行緒補零（D24，{t} threads）",
                 verdict(a["total_ms"], b["total_ms"], "補零讓它變慢，修正後變快", "修正後變慢"),
                 f"修正前 → 後：pretokenize {ms(a['pretok_ms'])} → {ms(b['pretok_ms'])} ms，encode {ms(a['encode_ms'])} → "
                 f"{ms(b['encode_ms'])} ms，total {ms(a['total_ms'])} → {ms(b['total_ms'])} ms（{pct(a['total_ms'], b['total_ms'])}）",
                 "`std::vector<T> v(n)` 會由一個 thread 把整塊記憶體補零（train 的 Span 陣列 1.66 GB），這段是序列的；"
                 "改用不初始化的 allocator 後，頁面由平行迴圈裡各 thread 第一次寫入（first-touch）。", "已查證")
            break
    # scratch
    rows_sc, sc_pairs = [], []
    for t in (1, phys_cores, nproc):
        a, b = first(sc_off, threads=t), first(sc_on, threads=t)
        if a and b:
            sc_pairs.append((a["encode_ms"], b["encode_ms"]))
            rows_sc.append(f"{t} threads {ms(a['encode_ms'])} → {ms(b['encode_ms'])} ms（{pct(a['encode_ms'], b['encode_ms'])}）")
    if rows_sc:
        item("每個 thread 重用 scratch buffer（不每個 word 都 malloc）",
             verdict(sc_pairs[-2][0] if len(sc_pairs) > 1 else sc_pairs[-1][0],
                     sc_pairs[-2][1] if len(sc_pairs) > 1 else sc_pairs[-1][1], "變快", "變慢") + f"（依 {phys_cores} threads 判斷）",
             "encode，無 → 有：" + "；".join(rows_sc),
             "原本每個 word 都 `new` 一個 vector；多執行緒下 glibc malloc 的 arena／鎖與 cache 汙染讓這個成本變大。", "已查證")
    # naive vs heap
    if naive and heap:
        item("heap 版（O(n log n)）取代 naive（O(n²)）", verdict(naive["encode_ms"], heap["encode_ms"], "變快", "變慢").replace("（**本次量測和預期相反**）", "（WikiText 上）"),
             f"encode naive {ms(naive['encode_ms'])} ms vs heap {ms(heap['encode_ms'])} ms（heap 慢 {ratio(heap['encode_ms'], naive['encode_ms'])}）",
             "WikiText 平均 word 約 5 bytes，漸近複雜度用不上，heap 的配置與間接存取反而更貴；交叉點約 10 bytes（課程 server；本機約 16）。", "已查證")
    # GPU thread vs block per word
    bp = first(cuda, variant="block_per_word")
    if cu and bp:
        item("GPU：一個 thread 一個 word（D8）vs 全部用 block-per-word",
             verdict(bp["encode_ms"], cu["encode_ms"], "D8 變快", "D8 變慢"),
             f"encode {ms(bp['encode_ms'])} → {ms(cu['encode_ms'])} ms（{ratio(bp['encode_ms'], cu['encode_ms'])}）；"
             f"kernel：block-per-word 的 k_long {ms(bp['k_long_ms'])} ms vs thread-per-word 的 k_short {ms(cu['k_short_ms'])} ms",
             "一個 word 平均只有約 4 個 pair，block（256 threads）裡絕大多數 thread 閒置，每一輪還要多次 __syncthreads；"
             "thread-per-word 讓 2080 Ti 的 68 個 SM 同時處理數十萬個 word。", "已查證")
    # sort
    so = first(cuda, variant="sort_length")
    if cu and so:
        item("GPU：依 word 長度排序後再分配（D34，減少 warp divergence）",
             "kernel：" + verdict(cu["k_short_ms"], so["k_short_ms"], "變快", "變慢") + "；encode 整體："
             + verdict(cu["encode_ms"], so["encode_ms"], "變快", "變慢").replace("（**本次量測和預期相反**）", ""),
             f"k_short {ms(cu['k_short_ms'])} → {ms(so['k_short_ms'])} ms（{pct(cu['k_short_ms'], so['k_short_ms'])}），"
             f"但 CPU 排序 {ms(so['sort_ms'])} ms、H2D {ms(cu['h2d_ms'])} → {ms(so['h2d_ms'])} ms；encode {ms(cu['encode_ms'])} → {ms(so['encode_ms'])} ms",
             "同一個 warp 裡長短不同的 word 要等最長的做完；排序後 divergence 減少。但排序在 CPU 上、order 陣列還要多傳一次，"
             "抵銷了 kernel 的收益。要划算得在 GPU 上排序或和 pack 合併。", "已查證")
    # pinned
    pg = first(cuda, variant="pageable")
    if cu and pg:
        once_pg = pg["end_to_end_ms"]
        once_cu = cu["end_to_end_ms"]
        xfer_pg = (pg["h2d_ms"] or 0) + (pg["d2h_ms"] or 0)
        xfer_cu = (cu["h2d_ms"] or 0) + (cu["d2h_ms"] or 0)
        item("Pinned vs pageable host memory", "看情境：只跑一次時 "
             + verdict(once_pg, once_cu, "pinned 較快", "pinned 較慢").replace("（**本次量測和預期相反**）", "")
             + "；重複處理多個輸入時 " + verdict(xfer_pg, xfer_cu, "pinned 較快", "pinned 較慢").replace("（**本次量測和預期相反**）", ""),
             f"(a) **只跑一次**（含一次性的 pin＋配置）：end-to-end pageable {ms(once_pg)} ms vs pinned {ms(once_cu)} ms；"
             f"pin＋配置 {ms((pg['pin_ms'] or 0) + (pg['alloc_ms'] or 0))} → {ms((cu['pin_ms'] or 0) + (cu['alloc_ms'] or 0))} ms。"
             f"(b) **重複跑**（buffer 已配置好、可重用，只剩傳輸）：H2D {ms(pg['h2d_ms'])} → {ms(cu['h2d_ms'])} ms，"
             f"D2H {ms(pg['d2h_ms'])} → {ms(cu['d2h_ms'])} ms，每次省 {ms(xfer_pg - xfer_cu)} ms",
             "pageable 記憶體要先經過 driver 的 staging buffer（多一次 CPU 複製），D2H 寫到還沒被碰過的 malloc 頁面還要 page fault；"
             "pinned 可以直接 DMA。但 `cudaMallocHost`／`cudaHostRegister` 本身很貴：只跑一次時這個成本可能大於省下的傳輸時間；"
             "重複處理多個輸入時配置只做一次，每次都省下傳輸時間，pinned 才划算。",
             "(a) 已查證；(b) 推斷——用單次執行的 H2D／D2H 代表重複執行，沒有實際量多個輸入連續處理；"
             "重複執行時 pageable 的頁面已經碰過，D2H 的 page fault 會少一些")
    # offsets vs span
    if cu and words and nbytes and cu.get("h2d_ms"):
        bw = (nbytes + 4 * (words + 1)) / (cu["h2d_ms"] / 1000)  # bytes/s
        extra = 16 * words - 4 * (words + 1)
        item("GPU 只傳 uint32 offset，不傳 16 B 的 Span（D36）", "變快",
             f"實測 H2D 頻寬 {bw / 1e9:.1f} GB/s（text＋offset 共 {(nbytes + 4 * (words + 1)) / 1e6:,.1f} MB 用了 {ms(cu['h2d_ms'])} ms）；"
             f"改傳 Span 會多傳 {extra / 1e6:,.1f} MB → 約多 {ms(extra / bw * 1000)} ms 的 H2D",
             "pretokenize 的 word 連續覆蓋整段文字，長度可由相鄰 offset 相減得到，所以只需要 4 B／word。", "推斷（依實測頻寬估算）")
    # Amdahl
    if cu:
        share = cu["pretok_ms"] / cu["total_ms"] if cu["total_ms"] else None
        item("Amdahl：GPU 版的 total 被 CPU pretokenize 卡住（D37）", "限制加速",
             f"CUDA total {ms(cu['total_ms'])} ms 中 pretokenize 占 {ms(cu['pretok_ms'])} ms（{100 * share:.0f}%）；"
             f"只看 encode 是 {ratio(naive['encode_ms'] if naive else None, cu['encode_ms'], 1)}，total 只有 {ratio(base, cu['total_ms'], 1)}",
             "GPU 把 encode 壓到幾百 ms 後，剩下在 CPU 上的 pretokenize（即使已平行）成為主要時間。", "已查證")
    # batch
    if batch:
        smallest = min(batch, key=lambda r: r["batch_words"] if r["batch_words"] else 1e18)
        whole = first(batch, batch_words=0.0)
        if whole:
            item("GPU batch size", "小 batch 變慢",
                 f"每段 {int(smallest['batch_words'])} 個 word：encode {ms(smallest['encode_ms'])} ms（{rate(smallest['tokens_per_s'])} tokens/s）"
                 f" vs 整份一次：{ms(whole['encode_ms'])} ms（{rate(whole['tokens_per_s'])} tokens/s）；"
                 f"每段的 GPU 時間中位數 {ms(smallest['batch_median_ms'], 3)} ms",
                 "每一段都有固定成本（數個 kernel 啟動、兩次同步、cudaMemcpy 的延遲，約數十 µs），batch 小時無法攤銷，GPU 也填不滿。", "已查證")
    # crossover: the two measured sizes between which a parallel version first beats seq (total)
    if size:
        by_size = {}
        for r in size:
            by_size.setdefault(int(r["bytes"]), {})[r["version"]] = r
        sizes = sorted(by_size)
        tpb = tokens / nbytes if tokens and nbytes else None  # tokens per byte of train (inputs are train prefixes)

        def sz(b):
            kb = f"{b:,} bytes" if b < 1000 else (f"{b / 1e3:.1f} KB" if b < 1e6 else f"{b / 1e6:.1f} MB")
            if not tpb:
                return kb
            t = b * tpb
            tk = f"{t:.0f}" if t < 1000 else (f"{t / 1e3:.1f}K" if t < 1e6 else f"{t / 1e6:.2f}M")
            return f"{kb}（約 {tk} token）"

        def crossing(ver):
            prev = None
            for b in sizes:
                v = by_size[b]
                if ver in v and "seq" in v:
                    if v[ver]["total_ms"] < v["seq"]["total_ms"]:
                        return prev, b
                    prev = b
            return prev, None

        parts = []
        for ver in ("cuda", "omp16"):
            lo, hi = crossing(ver)
            if hi is None:
                parts.append(f"seq 對 {ver}：量測範圍內 {ver} 都沒有比 seq 快")
            elif lo is None:
                parts.append(f"seq 對 {ver}：最小的 {sz(hi)} {ver} 就比 seq 快")
            else:
                parts.append(f"seq 對 {ver}：{sz(lo)} 時 seq 快，{sz(hi)} 時 {ver} 快（seq {ms(by_size[lo]['seq']['total_ms'])} vs {ms(by_size[lo][ver]['total_ms'])} ms → "
                             f"{ms(by_size[hi]['seq']['total_ms'])} vs {ms(by_size[hi][ver]['total_ms'])} ms）")
        small = by_size[sizes[0]]
        ab = (f"{sz(sizes[0])}：seq {ms(small['seq']['total_ms'])} ms、omp16 {ms(small.get('omp16', {}).get('total_ms'))} ms、"
              f"cuda {ms(small.get('cuda', {}).get('total_ms'))} ms。交叉點：" + "；".join(parts) + "。")
        if tpb:
            ab += f"token 數用 train 的比例換算（每 byte 約 {tpb:.3f} token）。"
        direction = "變慢（小輸入）"
        extra = []
        if args.crossover or args.warm:
            extra, x_app = crossover_report.report(
                d, args.crossover, args.warm, tpb or crossover_report.TPB_DEFAULT,
                shown=lambda p: os.path.relpath(Path(p).resolve(), repo_root))
            ab = "M4 §4（粗略，下面的補量取代它的交叉區間）：" + ab + " 補量的完整表格見附錄 H、I。"
            if args.warm:
                direction = "變慢（小輸入，冷啟動）；暖機後交叉點大幅下降"
        item("輸入很小時平行版變慢（CPU／GPU 交叉點）", direction, ab,
             "thread 建立（第一個 parallel region）、平行 pretokenize 的切塊與串接、H2D／kernel 啟動都是固定成本，"
             "輸入小時大於工作本身；暖機（thread team、buffer 常駐）後只剩後兩者。", "已查證", extra)

    bbpe_app = ""
    if args.blockbpe:
        b_ab, b_reason, b_extra, bbpe_app = blockbpe_report.report(
            args.blockbpe, shown=lambda p: os.path.relpath(Path(p).resolve(), repo_root))
        item("BlockBPE kernel 對照（同一條 pipeline，只換 merge kernel）", "hybrid 較快（短 word 為主時差距最大）",
             b_ab, b_reason, "已查證（數字、輪數）／推斷（block 大小與 words_64 的原因）", b_extra + ["完整表格見附錄 J。"])

    weak_app = ""
    if args.weak:
        strong = {int(r["threads"]): r["efficiency"] for r in omp if r.get("threads") and best(omp, threads=r["threads"]) is r}
        w_dir, w_ab, w_reason, w_extra, weak_app = weak_report.report(
            args.weak, strong, phys_cores, shown=lambda p: os.path.relpath(Path(p).resolve(), repo_root))
        item("Weak scaling（每個 thread 固定約 32 MiB）", w_dir, w_ab, w_reason,
             "已查證（數字、分段時間）／推斷（記憶體頻寬、turbo 頻率）", w_extra + ["完整表格見附錄 K。"])

    util_app = ""
    if args.util:
        u_dir, u_ab, u_reason, u_extra, util_app = util_report.report(
            args.util, cuda, shown=lambda p: os.path.relpath(Path(p).resolve(), repo_root))
        item("Thread 使用率（每個 thread 有多少時間在做事、閒置在哪裡）", u_dir, u_ab, u_reason,
             "已查證（/usr/bin/time、trace、重算、附錄 L 的兩個小實驗）／推斷（每個 thread 變慢的硬體原因）",
             u_extra + ["完整表格見附錄 L。"])

    for i, (title, direction, ab, reason, level, extra) in enumerate(items, 1):
        w(f"### 2.{i} {title}\n")
        w(f"- **方向**：{direction}")
        w(f"- **A/B**：{ab}")
        w(f"- **原因**：{reason}")
        for e in extra:
            w(f"\n{e}\n" if e.startswith(("|", "![")) else f"- {e}")  # tables and images are not bullets
        w(f"- **證據等級**：{level}\n")

    # ------------------------------------------------------------ 3. appendix
    w("## 附錄\n")
    w("### A. 量測條件\n")
    w("```\n" + system.strip() + "\n```\n")
    hs = Path(d / "raw" / "cuda_selftest.txt")
    if hs.exists():
        lines = [l for l in hs.read_text().splitlines() if l.startswith(("selftest", "hash table"))]
        w("GPU hash table：\n\n```\n" + "\n".join(lines) + "\n```\n")
        w("linear probing 的理論值（α = 0.381）：命中 ½(1+1/(1−α)) = 1.308、未命中 ½(1+1/(1−α)²) = 1.806。\n")
    w("### B. sequential（seq.csv）\n")
    w(csv_table(seq))
    w("### C. OpenMP 掃描（omp_main.csv）\n")
    w(csv_table(omp, ["threads", "schedule", "chunk", "pretok_ms", "encode_ms", "total_ms", "imbalance", "speedup", "efficiency"]))
    for name, rows_ in (("scratch on", sc_on), ("scratch off", sc_off), ("pretokenize seq", pt_seq), ("pretokenize par", pt_par),
                        ("補零修正前（6ccc487）", zf_b), ("補零修正後", zf_a), ("mixed clustered", mix_c), ("mixed shuffled", mix_s)):
        w(f"#### {name}\n")
        w(csv_table(rows_, ["threads", "schedule", "chunk", "pretok_ms", "encode_ms", "total_ms", "imbalance", "speedup"]))
    w("### D. CUDA（cuda.csv）\n")
    w(csv_table(cuda))
    w("### E. CUDA batch size（cuda_batch.csv）\n")
    w(csv_table(batch))
    w("### F. 輸入大小（size.csv）\n")
    w(csv_table(size))
    w("### G. 原始輸出\n")
    w(f"每個量測的完整程式輸出在 `{shown}/raw/`，完整的執行紀錄在 `{shown}/run.log`，開跑前後的狀況在 `{shown}/conditions.txt`。\n")
    if size and (args.crossover or args.warm):
        w(x_app)
    if bbpe_app:
        w(bbpe_app)
    if weak_app:
        w(weak_app)
    if util_app:
        w(util_app)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(L))
    print(f"wrote {args.out} ({len(items)} factors{', trial run' if quick else ''})")


if __name__ == "__main__":
    main()

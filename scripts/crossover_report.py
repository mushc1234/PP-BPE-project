"""Crossover analysis for docs/results.md section 2.15 (REVIEW.md Task 7 / Task 8, D46-D48).

Reads the raw program outputs (one file per configuration, RUNS concatenated outputs):
  * Task 7 (cold only):  <m4>/raw/size_<S>_<v>.txt  +  <crossover run>/raw/size_<S>_<v>.txt
    every Task 7 run is merged with the M4 section 4 points (D46: run1 and run2 side by side)
  * Task 8 (cold/warm):  <warm run>/raw/size_<S>_<v>_<mode>.txt

A cell (size, version, mode, metric) of one run is "disturbed" when its median is more than
2 x the reference of that cell: the lowest median over the runs of the same task (with a single run,
its smallest measurement). A single measurement is a "spike" when it is above 2 x the reference.
Crossovers are computed per run on the medians with the disturbed cells left out.
"""
import re
import statistics
from pathlib import Path

VERSIONS = ["seq", "omp8", "omp16", "cuda"]
TPB_DEFAULT = 0.219  # tokens per byte of WikiText-103 train (REVIEW.md 5.12)


def _values(text, key):
    return [float(x) for x in re.findall(r"^" + re.escape(key) + r"\s*:\s*([0-9.]+)", text, re.M)]


def _cell(path):
    t = Path(path).read_text()
    tot = _values(t, "total")
    e2e = _values(t, "end-to-end") or tot
    pre = _values(t, "pretokenize")
    by = _values(t, "bytes")
    return {"bytes": int(by[0]), "total": tot, "e2e": e2e, "pretok": pre}


def load_run(raw_dirs, warm):
    """{(bytes, version, mode): cell} from one or more raw/ directories"""
    run = {}
    pat = re.compile(r"^size_(\d+)_(seq|omp8|omp16|cuda)" + (r"_(cold|warm)" if warm else "") + r"\.txt$")
    for rd in raw_dirs:
        rd = Path(rd)
        if not rd.is_dir():
            continue
        for p in sorted(rd.iterdir()):
            m = pat.match(p.name)
            if not m:
                continue
            c = _cell(p)
            if c["bytes"] > 2_000_000:  # the 10 MB+ points are not about the crossover
                continue
            mode = m.group(3) if warm else "cold"
            run[(c["bytes"], m.group(2), mode)] = c
    return run


def _ref(runs, key, metric):
    have = [r for r in runs if key in r and r[key][metric]]
    if not have:
        return None
    if len(have) == 1:
        return min(have[0][key][metric])
    return min(statistics.median(r[key][metric]) for r in have)


def disturbed(runs, run, key, metric):
    g = _ref(runs, key, metric)
    return g is not None and statistics.median(run[key][metric]) > 2 * g


def med(run, key, metric):
    return statistics.median(run[key][metric])


def crossing(runs, run, a, b, mode, metric):
    """(lo, hi): largest size before the first size where b beats a, and that size"""
    prev = None
    for s in sorted({k[0] for k in run}):
        ka, kb = (s, a, mode), (s, b, mode)
        if ka not in run or kb not in run:
            continue
        if disturbed(runs, run, ka, metric) or disturbed(runs, run, kb, metric):
            continue
        if med(run, kb, metric) < med(run, ka, metric):
            return prev, s
        prev = s
    return prev, None


def _b(b):
    return f"{b:,} B" if b < 1000 else (f"{b / 1e3:.1f} KB" if b < 1e6 else f"{b / 1e6:.1f} MB")


def _t(b, tpb):
    t = b * tpb
    return f"{t:.0f}" if t < 1000 else f"{t / 1e3:.1f}K"


def sz(b, tpb=TPB_DEFAULT):
    return f"{_b(b)}（約 {_t(b, tpb)} token）"


def interval(lo, hi, tpb):
    if hi is None:
        return "範圍內不交叉"
    if lo is None:
        return f"< {_b(hi)}（{_t(hi, tpb)} token）"
    return f"{_b(lo)} – {_b(hi)}（{_t(lo, tpb)}–{_t(hi, tpb)} token）"


def pair_cell(runs, names, a, b, mode, metric, tpb):
    res = [interval(*crossing(runs, r, a, b, mode, metric), tpb) for r in runs]
    if len(set(res)) == 1:
        return res[0]
    return "<br>".join(f"{n}: {x}" for n, x in zip(names, res))


def spike_fraction(runs, version, mode, max_bytes=200_000):
    """share of single runs (all sizes <= max_bytes, all runs) whose total is > 2 x the cell minimum"""
    n = s = 0
    for r in runs:
        for k, c in r.items():
            if k[1] != version or k[2] != mode or k[0] > max_bytes:
                continue
            g = _ref(runs, k, "total")
            n += len(c["total"])
            s += sum(1 for x in c["total"] if x > 2 * g)
    return s, n


def table(runs, names, mode, metric):
    sizes = sorted({k[0] for r in runs for k in r if k[2] == mode})
    out = ["| bytes | 約 token | 來源 | " + " | ".join(VERSIONS) + " | 最快 |", "|---" * (len(VERSIONS) + 4) + "|"]
    for s in sizes:
        for r, n in zip(runs, names):
            if not any((s, v, mode) in r for v in VERSIONS):
                continue
            cells, best, bv = [], None, None
            for v in VERSIONS:
                k = (s, v, mode)
                if k not in r:
                    cells.append("—")
                    continue
                m = med(r, k, metric)
                bad = disturbed(runs, r, k, metric)
                cells.append(f"{m:,.3f}" + (" †" if bad else ""))
                if not bad and (best is None or m < best):
                    best, bv = m, v
            out.append(f"| {s:,} | {s * TPB_DEFAULT / 1e3:.1f}K | {n} | " + " | ".join(cells) + f" | {bv or '—'} |")
    return "\n".join(out)


def _from_text(runs, a, b, mode, metric):
    """"<size> 起" where b first beats a, if all runs agree; else the per-run sizes"""
    his = [crossing(runs, r, a, b, mode, metric)[1] for r in runs]
    if len(set(his)) == 1 and his[0] is not None:
        return f"{_b(his[0])} 起"
    return "（" + "、".join("—" if h is None else _b(h) for h in his) + " 起）"


def report(m4_dir, crossover_dirs, warm_dirs, tpb=TPB_DEFAULT, shown=lambda p: str(p)):
    """returns (bullets, appendix_markdown). A bullet starting with "|" is a table (printed as a block)."""
    t7 = [load_run([Path(m4_dir) / "raw", Path(d) / "raw"], warm=False) for d in crossover_dirs]
    t7n = [f"run{i + 1}" for i in range(len(t7))]
    t8 = [load_run([Path(d) / "raw"], warm=True) for d in warm_dirs]
    t8n = [f"run{i + 1}" for i in range(len(t8))]
    out, app = [], []
    pairs = [("seq", "omp8"), ("seq", "omp16"), ("seq", "cuda"), ("omp8", "omp16"), ("omp16", "cuda"), ("omp8", "cuda")]

    def bad_list(runs, names, metrics):
        return [f"{n} {_b(k[0])} {k[1]}{' ' + k[2] if len(runs) and runs is t8 else ''}"
                f"{' ' + m if len(metrics) > 1 else ''}（{med(r, k, m):.2f} ms）"
                for r, n in zip(runs, names) for k in sorted(r) for m in metrics if disturbed(runs, r, k, m)]

    if t7 or t8:
        out.append("**交叉點**：「A 對 B」那一格是 B 開始比 A 快的區間（前一個量測點 A 快、下一個點 B 快）。"
                   "兩次不同時分開寫。受干擾的格子不納入判斷（見下）。")
        head = ["A 對 B"]
        cols = []
        if t7:
            head.append("Task 7 冷 total")
            cols.append((t7, t7n, "cold", "total"))
        if t8:
            head += ["Task 8 冷 total", "Task 8 冷 e2e", "Task 8 暖 total", "Task 8 暖 e2e"]
            cols += [(t8, t8n, "cold", "total"), (t8, t8n, "cold", "e2e"), (t8, t8n, "warm", "total"), (t8, t8n, "warm", "e2e")]
        rows = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
        for a, b in pairs:
            rows.append(f"| {a} 對 {b} | " + " | ".join(pair_cell(r, n, a, b, m, met, tpb) for r, n, m, met in cols) + " |")
        out.append("\n".join(rows))
    if t7:
        out.append("Task 7：M4 的點加上 15–70 KB，" + "、".join(f"{n} `{shown(d)}`" for n, d in zip(t7n, crossover_dirs))
                   + "；兩次並列（D46）。受干擾的格子：" + ("、".join(bad_list(t7, t7n, ["total"])) or "無") + "。")
    if t8:
        out.append("Task 8：" + "、".join(f"{n} `{shown(d)}`" for n, d in zip(t8n, warm_dirs))
                   + "。受干擾的格子：" + ("、".join(bad_list(t8, t8n, ["total", "e2e"])) or "無") + "。")
        s0 = min(k[0] for r in t8 for k in r)
        pre = []
        for v in VERSIONS[1:]:
            c = statistics.median(statistics.median(r[(s0, v, "cold")]["pretok"]) for r in t8)
            wv = statistics.median(statistics.median(r[(s0, v, "warm")]["pretok"]) for r in t8)
            pre.append(f"{v} {c:.2f} → {wv:.2f} ms")
        out.append(f"**暖機的效果**：{sz(s0, tpb)} 的 pretokenize（冷 → 暖，兩次中位數的中位數）是 " + "、".join(pre)
                   + "。冷啟動的固定成本主要是第一個 parallel region 建立 OpenMP thread team。"
                   + "omp16 開始比 omp8 快的區間：冷 " + pair_cell(t8, t8n, "omp8", "omp16", "cold", "total", tpb).replace("<br>", "；")
                   + "，暖 " + pair_cell(t8, t8n, "omp8", "omp16", "warm", "total", tpb).replace("<br>", "；") + "（total）。")
        out.append("warm 的定義：同一個 process 先把同一份輸入完整跑一次不計時，計時第二次（`--warm`；seq 用 `bin/bpe_seq_warm`）。"
                   "CUDA 的 warm end-to-end = total + pin（每次 encode 都重新 `cudaHostRegister` 輸入）+ alloc"
                   "（device 與 pinned buffer 沿用，所以是 0）；不含 context 和 hash table。"
                   "warm 的輸入已在 cache 裡，對伺服器來說是樂觀的估計。")

    if t7 or t8:
        fr = []
        for v in VERSIONS:
            s = n = 0
            for runs, mode in ((t7, "cold"), (t8, "cold"), (t8, "warm")):
                if runs:
                    a, b = spike_fraction(runs, v, mode)
                    s, n = s + a, n + b
            fr.append(f"{v} {s}/{n}（{100 * s / n:.1f}%）" if n else f"{v} —")
        out.append("**16 threads 的雙峰（D47）**：同一個設定的單次執行要嘛接近正常值，要嘛慢 15–40 ms，中間很少；"
                   "多出來的時間落在同步點（parallel pretokenize 的 concat、encode 的 scan）。"
                   "≤ 200 KB 的單次執行中超過該格參考值（各次中位數的最小值）2 倍的比例：" + "、".join(fr) + "。"
                   "原因（**推斷**）：機器上有間歇性的其他負載，16 threads 用滿所有 logical CPU，只要一個 thread 被換下，"
                   "barrier 就要等一個 time slice；cuda 版的 pretokenize 也是 16 threads，所以也會中。"
                   "因此 omp8 的單次執行比 omp16 穩（尖峰少），表中以中位數為準並標出受干擾的格子。"
                   + ("「小輸入時 omp8 比 omp16 快」只在冷啟動成立（冷 total 的交叉 "
                      + pair_cell(t8, t8n, "omp8", "omp16", "cold", "total", tpb).replace("<br>", "；")
                      + "）；暖機後 " + _from_text(t8, "omp8", "omp16", "warm", "total")
                      + " omp16 就比較快（交叉在 "
                      + pair_cell(t8, t8n, "omp8", "omp16", "warm", "total", tpb).replace("<br>", "；")
                      + "），差別來自建立 16 個 thread 的 team。" if t8 else ""))

    if t7:
        app.append("### H. 交叉點補量（Task 7，冷啟動，total 中位數 ms；† = 受干擾）\n")
        app.append(table(t7, t7n, "cold", "total") + "\n")
    if t8:
        for k, (mode, metric, mlabel) in enumerate((("cold", "total", "total"), ("cold", "e2e", "end-to-end"),
                                                   ("warm", "total", "total"), ("warm", "e2e", "end-to-end"))):
            app.append(f"### I{k + 1}. Task 8 {'冷啟動' if mode == 'cold' else '暖機'}，{mlabel} 中位數 ms（† = 受干擾）\n")
            app.append(table(t8, t8n, mode, metric) + "\n")
        app.append("每一格的最小值與尖峰次數在各 run 的 `size_warm.csv`（`total_min_ms`、`total_spikes`、`e2e_min_ms`、`e2e_spikes`；"
                   "那裡的尖峰是「> 2 × 該 run 的最小值」）。\n")
    return out, "\n".join(app)

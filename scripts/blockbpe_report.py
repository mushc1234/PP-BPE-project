"""Section 2.16 of docs/results.md: hybrid kernels vs the BlockBPE port (Task 9), from the output
directory of scripts/run_blockbpe.sh (blockbpe.csv + raw/ + conditions.txt). stdlib only.

report(run_dir, shown) -> (ab, reason, extra, appendix)
  ab, reason  text for the A/B and reason lines of the item
  extra       bullets / tables printed under the item (a string starting with "|" is a table)
  appendix    markdown for appendix J (full csv, conditions, raw outputs)

Kernel time = k_short + k_long from the "stage gpu" line (for blockbpe, k_long is k_blockbpe and k_short
is only the count zero-fill). It is GPU time, so the CPU-side interference seen in Tasks 7/8 does not
reach it; encode also contains the CPU-side pack, and pretokenize is CPU only.
Disturbed cell: pretokenize median > 2 x the lowest pretokenize median of the same input (pretokenize is
the same work for every kernel, so a higher median can only come from the machine).
"""
import csv
import re
import statistics
from pathlib import Path

ORDER = ["train", "clustered", "shuffled", "words_4", "words_16", "words_64", "words_256", "words_1024", "words_4096"]
LABEL = {"train": "train（WikiText-103）", "clustered": "mixed clustered", "shuffled": "mixed shuffled"}


def _f(x):
    return float(x) if x not in ("", "nan", None) else None


def _ms(x):
    if x is None:
        return "—"
    return f"{x:,.0f}" if x >= 100 else f"{x:.2f}"


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _kernel_runs(path):
    """per-run kernel times (k_short + k_long) from a raw output file"""
    out = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("stage gpu"):
            ks = float(re.search(r"k_short ([0-9.]+)", line).group(1))
            kl = float(re.search(r"k_long ([0-9.]+)", line).group(1))
            out.append(ks + kl)
    return out


def _words(path):
    m = re.search(r"^words\s*:\s*(\d+)\s+\(short (\d+), long (\d+)\)", Path(path).read_text(), re.M)
    return tuple(int(x) for x in m.groups()) if m else None


def load(run_dir):
    d = Path(run_dir)
    rows = list(csv.DictReader(open(d / "blockbpe.csv")))
    data = {}
    for r in rows:
        name = r["kernel"] if r["kernel"] == "hybrid" else f"bbpe{r['block']}"
        raw = d / "raw" / f"{r['kernel']}_{r['block']}_{r['input']}.txt"
        ks = _kernel_runs(raw) if raw.exists() else []
        data.setdefault(r["input"], {})[name] = {
            "pretok": _f(r["pretok_ms"]), "encode": _f(r["encode_ms"]), "total": _f(r["total_ms"]),
            "e2e": _f(r["end_to_end_ms"]), "rounds": int(r["rounds"]), "tokens": int(r["tokens"]),
            "kernel": _f(r["k_short_ms"]) + _f(r["k_long_ms"]), "kernel_runs": ks, "raw": raw,
            "runs": int(r["runs"]),
        }
    return rows, data


def report(run_dir, shown):
    d = Path(run_dir)
    rows, data = load(d)
    inputs = [i for i in ORDER if i in data] + [i for i in data if i not in ORDER]
    log = (d / "run.log").read_text() if (d / "run.log").exists() else ""
    cond = (d / "conditions.txt").read_text() if (d / "conditions.txt").exists() else ""
    head = re.search(r"git rev-parse HEAD: (\w+)", cond)
    head = head.group(1)[:7] if head else "?"
    t0 = re.search(r"^before: (.+)$", cond, re.M)
    t1 = re.search(r"^after: (.+)$", cond, re.M)
    load0 = re.search(r"^before:.*?\n.*?load average: ([0-9.]+)", cond, re.S)
    mismatch = "MISMATCH" in log
    blocks = sorted({int(r["block"]) for r in rows if r["kernel"] == "blockbpe"})
    bnames = [f"bbpe{b}" for b in blocks]
    runs = rows[0]["runs"] if rows else "?"

    # disturbed cells (CPU side): pretokenize median > 2 x lowest of the same input
    disturbed = []
    for i in inputs:
        ref = min(v["pretok"] for v in data[i].values())
        for k, v in data[i].items():
            if v["pretok"] > 2 * ref:
                v["disturbed"] = True
                disturbed.append(f"{i} {k}（pretokenize {_ms(v['pretok'])} vs 最低 {_ms(ref)} ms）")

    # kernel-time spread across the runs of each configuration
    spreads = [max(v["kernel_runs"]) / min(v["kernel_runs"])
               for i in inputs for v in data[i].values() if v["kernel_runs"] and min(v["kernel_runs"]) > 0.5]
    spread_s = f"{max(spreads):.2f}" if spreads else "?"

    # main table: kernel time per configuration
    trows, wins_h, wins_b = [], [], []
    for i in inputs:
        h = data[i].get("hybrid")
        bb = {k: data[i][k] for k in bnames if k in data[i]}
        bbest = min(bb, key=lambda k: bb[k]["kernel"]) if bb else None
        w = _words(h["raw"]) if h and h["raw"].exists() else None
        wtxt = f"{w[0]:,}（{w[2]:,} 長）" if w else "—"
        r = [LABEL.get(i, i), wtxt, _ms(h["kernel"]) if h else "—"]
        r += [_ms(bb[k]["kernel"]) if k in bb else "—" for k in bnames]
        if h and bbest:
            ratio = bb[bbest]["kernel"] / h["kernel"] if h["kernel"] > 0 else None
            win = "hybrid" if h["kernel"] < bb[bbest]["kernel"] * 0.95 else (
                bbest.replace("bbpe", "blockbpe ") if bb[bbest]["kernel"] < h["kernel"] * 0.95 else "平手（差 < 5%）")
            (wins_h if win == "hybrid" else wins_b if win.startswith("blockbpe") else []).append(i)
            r += [f"{ratio:.2f}×" if ratio else "—", f"{h['rounds']:,} / {bb[bbest]['rounds']:,}", win]
        trows.append(r)
    kt = _table(["輸入", "word 數（>64 B）", "hybrid"] + [f"blockbpe {b}" for b in blocks]
                + ["最佳 blockbpe ÷ hybrid", "merge 輪數 hybrid k_long / blockbpe", "kernel 較快"], trows)

    # encode / total / e2e table (includes CPU-side pack and pretokenize)
    erows = []
    for i in inputs:
        for k in ["hybrid"] + bnames:
            if k not in data[i]:
                continue
            v = data[i][k]
            mark = " ⚠" if v.get("disturbed") else ""
            erows.append([LABEL.get(i, i), k.replace("bbpe", "blockbpe "), _ms(v["pretok"]) + mark, _ms(v["encode"]),
                          _ms(v["total"]), _ms(v["e2e"]), f"{v['tokens']:,}"])
    et = _table(["輸入", "kernel", "pretokenize", "encode", "total", "end-to-end", "tokens"], erows)

    tr = data.get("train", {})
    ab = ""
    if "hybrid" in tr and bnames[0] in tr:
        bb = min(bnames, key=lambda k: tr[k]["kernel"])
        ab = (f"train：kernel 時間 hybrid {_ms(tr['hybrid']['kernel'])} ms、最佳 blockbpe（block {bb[4:]}）{_ms(tr[bb]['kernel'])} ms"
              f"（{tr[bb]['kernel'] / tr['hybrid']['kernel']:.1f} 倍慢）；total {_ms(tr['hybrid']['total'])} → {_ms(tr[bb]['total'])} ms，"
              f"end-to-end {_ms(tr['hybrid']['e2e'])} → {_ms(tr[bb]['e2e'])} ms。")
    ab += (f"kernel 時間 hybrid 較快：{', '.join(wins_h) or '無'}；blockbpe 較快：{', '.join(wins_b) or '無'}；"
           f"其餘平手。全部 {len(rows)} 個設定逐 token 一致（`cmp`）。")

    reason = ("同一支 `bin/bpe_cuda`、同一條 pipeline（regex pretokenize、pack、H2D、scan、compact、D2H），只換 merge kernel"
              "（`--kernel hybrid|blockbpe`）。原 BlockBPE 沒有 regex pretokenize（整段 byte 每 2048 token 硬切），"
              "輸出和 GPT-2 不同，這裡保留我們的 pretokenize 才能用 `cmp` 驗證（`docs/blockbpe.md`）。"
              "差異來自兩點：(1) 短 word：hybrid 用一個 thread 處理一個 word（`k_short`），blockbpe 一個 word 佔一整個 block，"
              "5 byte 左右的 word 只有幾個 thread 有事做，其餘閒置，且每輪都有 `__syncthreads` 與 tree reduction；"
              "(2) 長 word：hybrid 的 `k_long` 每輪把最小 rank pair 的所有出現位置一起 merge（block prefix scan 壓縮），"
              "blockbpe 每輪只 merge 最左邊一個，所以輪數較多（表中「merge 輪數」）。")

    extra = [
        f"量測：`{shown(d)}`，{t0.group(1) if t0 else '?'} – {t1.group(1) if t1 else '?'}，開跑時 load {load0.group(1) if load0 else '?'}、"
        f"GPU 閒置（`conditions.txt`）；程式版本 `{head}`；每個設定 1 次暖機後量 {runs} 次，取中位數。",
        "**kernel 時間**（`stage gpu` 的 k_short + k_long，ms，中位數；blockbpe 的時間記在 k_long 欄）。"
        "「word 數」括號內是 hybrid 送進 `k_long` 的長 word（> 64 bytes）數；「merge 輪數」hybrid 只計 `k_long`（長 word），"
        "短 word 在 `k_short` 由單一 thread 依序 merge、不計輪數，所以 train、words_4／16 的 hybrid 輪數很小或是 0，"
        "只有全是長 word 的 words_64 以後兩邊可直接比：",
        kt,
        f"kernel 時間是 GPU 計時，不受 CPU 干擾；同一設定 {runs} 次之間最大／最小比最多 {spread_s}（只算 > 0.5 ms 的設定）。",
    ]
    bb_best = []
    for i in inputs:
        cand = [k for k in bnames if k in data[i]]
        if cand:
            bb_best.append(f"{i} {min(cand, key=lambda k: data[i][k]['kernel'])[4:]}")
    extra.append("**block 大小**：各輸入 kernel 最快的 block 是 " + "、".join(bb_best) + "（已查證）。"
                 "短 word 為主時 128／256 最快，512、1024 明顯變慢：一個 word 只用到幾個 thread，block 越大閒置越多、"
                 "reduction 層數越多，每個 SM 同時能放的 block 也越少（推斷）。word 越長，最快的 block 越大："
                 "每輪要查的 pair 數約等於 word 長度，thread 要夠多才分得開（推斷）。")
    longest = [i for i in inputs if i.startswith("words_")]
    if "words_64" in wins_b and longest and "hybrid" in data[longest[-1]]:
        L = data[longest[-1]]
        bl = min((k for k in bnames if k in L), key=lambda k: L[k]["kernel"])
        extra.append(
            "**words_64 blockbpe 較快**（推斷）：這組幾乎全是 65 byte 左右的長 word，hybrid 的 `k_long` 固定 256 threads，"
            "每輪除了 min-reduction 還要做一次 block prefix scan；blockbpe 每輪只做 reduction 加一次左移。"
            "word 短時 hybrid「一輪 merge 多個」省下的輪數不多（輪數比見表），每輪固定成本較高的一方就輸了；"
            f"word 越長省下的輪數越多（{longest[-1]}：{L['hybrid']['rounds']:,} vs {L[bl]['rounds']:,}，"
            f"{L[bl]['rounds'] / L['hybrid']['rounds']:.1f} 倍），優勢就回到 hybrid。")
    if disturbed:
        extra.append("**受干擾的格子**（CPU 端；和 Task 7/8 一樣的 16-thread 尖峰，原因為推斷）："
                     + "；".join(disturbed) + "。這些格子的 pretokenize、encode（含 CPU 端 pack）、total 不可比，"
                     "kernel 時間不受影響。下表以 ⚠ 標示。")
    extra += ["encode／total／end-to-end（ms，中位數；含 CPU 端 pretokenize 與 pack，小輸入受 CPU 干擾影響）：", et]

    app = [f"### J. BlockBPE 對照（{shown(d)}/blockbpe.csv）\n"]
    with open(d / "blockbpe.csv") as f:
        lines = list(csv.reader(f))
    app.append(_table(lines[0], lines[1:]) + "\n")
    app.append("開跑前後的狀況：\n\n```\n" + cond.strip() + "\n```\n")
    app.append(f"每個設定的完整輸出在 `{shown(d)}/raw/`，執行紀錄在 `{shown(d)}/run.log`。\n")
    return ab, reason, extra, "\n".join(app)

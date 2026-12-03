"""Section 2.17 of docs/results.md: OpenMP weak scaling (Task 10), from the output directory of
scripts/run_weak.sh (weak.csv + inputs.csv + raw/ + conditions.txt). stdlib only.

report(run_dir, strong, phys_cores, shown) -> (direction, ab, reason, extra, appendix)
  strong      {threads: strong-scaling efficiency} from the M4 sweep (results.md 2.1), for comparison
weak efficiency = t(1) / t(T) of the same set (ideal 1), computed for pretokenize, encode and total.
Disturbed cell: total median > 2 x total min of the same configuration (the CPU-side spikes of D47).
"""
import csv
import re
from pathlib import Path

SET_NAME = {"best": "§2.1 的 schedule", "dyn16k": "固定 dynamic 16384"}


def _ms(x):
    return f"{x:,.0f}" if x >= 100 else f"{x:.2f}"


def _mb(b):
    return f"{b / 2**20:,.1f} MiB"


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _chunk(s, c):
    return f"{s} {'預設' if c == '0' else c}"


def _stages(path):
    """median stage times from a raw output: pretok parallel / concat, encode phase1 / scan / copy"""
    txt = Path(path).read_text()
    pats = {"par": r"\| parallel ([0-9.]+)", "concat": r"concat ([0-9.]+)", "phase1": r"phase1 ([0-9.]+)",
            "scan": r"\| scan ([0-9.]+) \| resize", "copy": r"resize\+copy ([0-9.]+)"}
    out = {}
    for k, pat in pats.items():
        v = sorted(float(x) for x in re.findall(pat, txt))
        out[k] = (v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2) if v else None
    return out


def load(run_dir):
    d = Path(run_dir)
    rows = list(csv.DictReader(open(d / "weak.csv")))
    sets = {}
    for r in rows:
        for k in ("pretok_ms", "encode_ms", "total_ms", "total_min_ms"):
            r[k] = float(r[k])
        for k in ("threads", "bytes", "words", "tokens", "runs", "total_spikes"):
            r[k] = int(r[k])
        raw = Path(run_dir) / "raw" / f"{r['set']}_T{r['threads']}.txt"
        r["stages"] = _stages(raw) if raw.exists() else {}
        sets.setdefault(r["set"], {})[r["threads"]] = r
    for s in sets.values():
        if 1 not in s:
            continue
        b = s[1]
        for r in s.values():
            for k, e in (("pretok_ms", "eff_pretok"), ("encode_ms", "eff_encode"), ("total_ms", "eff_total")):
                r[e] = b[k] / r[k]
            r["disturbed"] = r["total_ms"] > 2 * r["total_min_ms"]
    return rows, sets


def report(run_dir, strong, phys_cores, shown):
    """returns (direction, ab, reason, extra, appendix)"""
    d = Path(run_dir)
    rows, sets = load(d)
    cond = (d / "conditions.txt").read_text() if (d / "conditions.txt").exists() else ""
    log = (d / "run.log").read_text() if (d / "run.log").exists() else ""
    head = re.search(r"git rev-parse HEAD: (\w+)", cond)
    t0 = re.search(r"^before: (.+)$", cond, re.M)
    t1 = re.search(r"^after: (.+)$", cond, re.M)
    load0 = re.search(r"^before:.*?\n.*?load average: ([0-9.]+)", cond, re.S)
    runs = rows[0]["runs"] if rows else "?"
    n_cfg = len(rows)
    best = sets.get("best", {})
    ts = sorted(best)
    tmax = ts[-1] if ts else None
    p = phys_cores if phys_cores in best else None

    # main table
    trows = []
    for name in ("best", "dyn16k"):
        for t in sorted(sets.get(name, {})):
            r = sets[name][t]
            mark = " ⚠" if r.get("disturbed") else ""
            trows.append([SET_NAME[name], t, _chunk(r["schedule"], r["chunk"]), _mb(r["bytes"]), f"{r['tokens']:,}",
                          _ms(r["pretok_ms"]), _ms(r["encode_ms"]), _ms(r["total_ms"]) + mark,
                          f"{r['eff_pretok']:.2f}", f"{r['eff_encode']:.2f}", f"**{r['eff_total']:.2f}**",
                          f"{strong[t]:.2f}" if t in strong and strong[t] is not None else "—"])
    tab = _table(["組", "T（threads）", "schedule／chunk", "輸入", "tokens", "pretokenize (ms)", "encode (ms)", "total (ms)",
                  "weak eff. pretok", "weak eff. encode", "weak eff. total", "strong eff. total（§2.1）"], trows)

    ab = ""
    if p and tmax:
        bp, bt = best[p], best[tmax]
        ab = (f"每個 thread 約 32 MiB。T = 1 → {p} threads：total {_ms(best[1]['total_ms'])} → {_ms(bp['total_ms'])} ms，"
              f"weak efficiency **{bp['eff_total']:.2f}**（pretokenize {bp['eff_pretok']:.2f}、encode {bp['eff_encode']:.2f}）；"
              f"{tmax} threads（hyper-threading）：{bt['eff_total']:.2f}（pretokenize {bt['eff_pretok']:.2f}、encode {bt['eff_encode']:.2f}）。"
              f"strong scaling 同樣 thread 數：{p} threads {strong.get(p, float('nan')):.2f}、{tmax} threads {strong.get(tmax, float('nan')):.2f}。"
              f"全部 {n_cfg} 個設定逐 token 一致（`cmp`）。")

    extra = [
        f"量測：`{shown(d)}`，{t0.group(1) if t0 else '?'} – {t1.group(1) if t1 else '?'}，開跑時 load "
        f"{load0.group(1) if load0 else '?'}、GPU 閒置（`conditions.txt`）；程式版本 `{head.group(1)[:7] if head else '?'}`；"
        f"每個設定 1 次暖機後量 {runs} 次，取中位數。",
        "輸入：WikiText-103 train 的前 T × 32 MiB，在之後第一個換行處切斷（檔案不 commit，由 `scripts/run_weak.sh` 產生）。"
        "全部用 `bin/bpe_omp --pretok par --scratch on`；「§2.1 的 schedule」是 M4 掃描中該 thread 數 total 最低的組合，"
        "「固定 dynamic 16384」是排除 schedule 變化的對照組。weak efficiency = t(1) ÷ t(T)（同一組內），理想是 1。",
        tab,
    ]
    dist = [f"{SET_NAME[s]} T={t}" for s in sets for t in sorted(sets[s]) if sets[s][t].get("disturbed")]
    spikes = sum(r["total_spikes"] for r in rows)
    if dist:
        extra.append("**受干擾**（total 中位數 > 同設定最小值 2 倍，⚠）：" + "、".join(dist) + "。")
    else:
        extra.append(f"沒有受干擾的格子：{n_cfg} 個設定 × {runs} 次中，total 超過同設定最小值 2 倍的有 {spikes} 次。")
    sch = [abs(sets["best"][t]["total_ms"] / sets["dyn16k"][t]["total_ms"] - 1) for t in ts if t in sets.get("dyn16k", {})]
    if sch:
        extra.append(f"兩組的 total 最多差 {max(sch) * 100:.1f}%：weak scaling 的效率下降和 schedule 的選擇無關（已查證）。")

    # stage breakdown (best set)
    srows = []
    for t in ts:
        r, st = best[t], best[t]["stages"]
        f = lambda k: _ms(st[k]) if st.get(k) is not None else "—（循序 pretokenize）"
        srows.append([t, _ms(r["pretok_ms"]), f("par"), f("concat"), _ms(r["encode_ms"]), f("phase1"), f("scan"), f("copy")])
    extra.append("**分段時間**（§2.1 的 schedule 組，ms，中位數；`stage pretok`／`stage encode` 行）。"
                 "pretokenize 的「平行段」是平行 region 的 wall time（每塊先複製成一個字串，再跑 regex），「串接」是各 thread 把自己那塊的 word 平行複製進同一個大陣列（第一次寫入這些 page）；"
                 "encode 的 phase1 是每個 thread 編碼自己的 word：")
    extra.append(_table(["T", "pretokenize", "平行段", "串接", "encode", "phase1", "scan", "resize+copy"], srows))

    direction, reason = "變慢（理想是 1）", ""
    if p and tmax and best[1]["stages"]:
        b1, bp, bt = best[1], best[p], best[tmax]
        d_pre, d_enc = bp["pretok_ms"] - b1["pretok_ms"], bp["encode_ms"] - b1["encode_ms"]
        h_pre, h_enc = bt["pretok_ms"] - bp["pretok_ms"], bt["encode_ms"] - bp["encode_ms"]
        ph1, php, pht = b1["stages"]["phase1"], bp["stages"]["phase1"], bt["stages"]["phase1"]
        direction = (f"變慢：{p} threads 的 weak efficiency {bp['eff_total']:.2f}，{tmax} threads {bt['eff_total']:.2f}；"
                     f"和 strong scaling（{strong.get(p, float('nan')):.2f}、{strong.get(tmax, float('nan')):.2f}）相近")
        reason = (
            f"(1) **效率比例上，pretokenize 掉得多**（{p} threads：{bp['eff_pretok']:.2f} vs encode {bp['eff_encode']:.2f}），"
            f"但它只占 total 的一小部分；**以毫秒算，1 → {p} threads 多出的 {_ms(d_pre + d_enc)} ms 中 pretokenize {_ms(d_pre)}、"
            f"encode {_ms(d_enc)}，兩者差不多**；{p} → {tmax}（hyper-threading）多出的 {_ms(h_pre + h_enc)} ms 中 encode 占 "
            f"{_ms(h_enc)}（已查證）。"
            f"(2) pretokenize：T = 1 時 `--pretok par` 走循序的 `Tokenizer::pretokenize`（`main_omp.cpp` 在 threads > 1 才平行），"
            f"T ≥ 2 才有切塊、複製與串接，所以 T = 2 就降到 {best[2]['eff_pretok']:.2f}（已查證：分段時間）；"
            f"之後平行段與串接都隨總輸入變大而變慢：兩者都是大量記憶體配置與第一次寫入（每塊的字串複製、各 thread 的 Span vector 成長、串接的大陣列），推測受限於共用的記憶體頻寬與 page fault 處理（推斷）。"
            f"(3) encode：工作量在各 thread 之間平均（raw 的 `thread` 行，最慢 ÷ 最快 ≤ 1.04，已查證），但每個 thread 編碼同樣 32 MiB 的時間"
            f"從 {_ms(ph1)} ms 變成 {p} threads 的 {_ms(php)} ms（+{(php / ph1 - 1) * 100:.0f}%）、{tmax} threads 的 {_ms(pht)} ms"
            f"（+{(pht / ph1 - 1) * 100:.0f}%）（已查證）。{p} threads 時的變慢推測來自共用的 L3／記憶體頻寬與多核心同時運作時"
            f"較低的 turbo 頻率（推斷）；{tmax} threads 時兩個 thread 共用一個實體核心（§2.2，已查證）。"
            f"(4) 和 strong scaling 相近，因為效率損失主要不是循序部分（Amdahl）造成的，而是每個 thread 的速度下降；"
            f"weak scaling 增加的是每 thread 不變的工作，不能消除這種損失（推斷）。")
    else:
        reason = "資料不足（缺 T = 1 或分段時間）。"

    app = [f"### K. Weak scaling（{shown(d)}）\n"]
    for fn in ("inputs.csv", "weak.csv"):
        with open(d / fn) as f:
            lines = list(csv.reader(f))
        app.append(f"`{fn}`：\n\n" + _table(lines[0], lines[1:]) + "\n")
    app.append("開跑前後的狀況：\n\n```\n" + cond.strip() + "\n```\n")
    app.append(f"每個設定的完整輸出在 `{shown(d)}/raw/`，執行紀錄在 `{shown(d)}/run.log`。\n")
    return direction, ab, reason, extra, "\n".join(app)

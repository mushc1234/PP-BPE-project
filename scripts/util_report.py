"""Section 2.18 of docs/results.md: thread utilization (Task 11), from the output directory of
scripts/run_util.sh (cpu_time.csv, trace.csv, raw/trace_*.csv, raw/lanes_*.txt, gantt_*.svg). stdlib only.

report(run_dir, m4_cuda_rows, shown) -> (direction, ab, reason, extra, appendix)

Stage utilization (from bpe_omp --thread-trace): for every run, utilization of a stage = sum of the
threads' busy time in it / (T x the stage's wall time); time not inside any recorded stage (short serial
code between regions) is counted as a serial stage "other serial" (busy on the master only). The tables
show the median over the traced runs.
"""
import csv
import re
import statistics
from pathlib import Path

STAGES = ["pretok_cut", "pretok_pieces", "pretok_alloc", "pretok_concat", "pretok_seq", "enc_alloc", "encode",
          "scan", "resize", "copy", "other"]
NAME = {"pretok_cut": "切點（循序）", "pretok_pieces": "pretokenize 各塊", "pretok_alloc": "配置（循序）",
        "pretok_concat": "串接", "pretok_seq": "pretokenize（循序）", "enc_alloc": "encode 配置（循序）",
        "encode": "encode 迴圈", "scan": "scan（兩趟）", "resize": "輸出配置（循序）", "copy": "copy（寫出）",
        "other": "其他循序段"}
CFG = {"train8": "train，8 threads（guided 1024）", "train16": "train，16 threads（dynamic 16384）",
       "clust8_static": "mixed clustered，8 threads，static", "clust8_dyn64": "mixed clustered，8 threads，dynamic 64"}


def _ms(x):
    return f"{x:,.0f}" if x >= 100 else f"{x:.2f}"


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def stage_util(path):
    """{stage: (wall_ms, busy_ms, util)} for one trace file, plus 'all' and T"""
    busy, wall = {}, {}
    T = 0
    walls = []
    with open(path) as f:
        for r in csv.DictReader(f):
            t0, t1 = float(r["start_ms"]), float(r["end_ms"])
            if r["kind"] == "wall":
                wall[r["stage"]] = wall.get(r["stage"], 0) + (t1 - t0)
                walls.append((t0, t1))
            else:
                busy[r["stage"]] = busy.get(r["stage"], 0) + (t1 - t0)
                T = max(T, int(r["tid"]) + 1)
    walls.sort()
    span = walls[-1][1] if walls else 0
    covered, last = 0.0, 0.0
    for t0, t1 in walls:
        covered += max(0.0, t1 - max(t0, last))
        last = max(last, t1)
    other = span - covered
    wall["other"], busy["other"] = other, other
    out = {s: (wall[s], busy.get(s, 0), busy.get(s, 0) / (T * wall[s]) if wall[s] > 0 else 0) for s in wall}
    tb = sum(busy.values())
    out["all"] = (span, tb, tb / (T * span) if span else 0)
    return out, T


def load_traces(d, name, runs):
    per = [stage_util(d / "raw" / f"trace_{name}_r{r}.csv") for r in range(1, runs + 1)
           if (d / "raw" / f"trace_{name}_r{r}.csv").exists()]
    T = per[0][1] if per else 0
    keys = set().union(*[p[0].keys() for p in per]) if per else set()
    med = {k: tuple(statistics.median(p[0][k][i] for p in per if k in p[0]) for i in range(3)) for k in keys}
    return med, T


def lanes(path):
    t = Path(path).read_text()
    g = lambda pat: re.search(pat, t)
    r = {"words": g(r"words\s*: (\d+)\s+\(short (\d+), long (\d+)"), "self": g(r"self-check : (\d+) mismatches"),
         "un": g(r"k_short unsorted: warps (\d+)\s+lane util \(iterations\) ([0-9.]+)\s+\(lookups\) ([0-9.]+)"),
         "so": g(r"k_short sorted  : warps (\d+)\s+lane util \(iterations\) ([0-9.]+)\s+\(lookups\) ([0-9.]+)"),
         "long": g(r"k_long\s*: words (\d+)\s+rounds (\d+)\s+active threads in lookup loop ([0-9.]+)\s+\(mean ([0-9.]+)")}
    return r


def report(run_dir, m4_cuda, shown):
    d = Path(run_dir)
    cond = (d / "conditions.txt").read_text() if (d / "conditions.txt").exists() else ""
    log = (d / "run.log").read_text() if (d / "run.log").exists() else ""
    head = re.search(r"git rev-parse HEAD: (\w+)", cond)
    t0 = re.search(r"^before: (.+)$", cond, re.M)
    t1 = re.search(r"^after: (.+)$", cond, re.M)
    load0 = re.search(r"^before:.*?\n.*?load average: ([0-9.]+)", cond, re.S)
    cpu = list(csv.DictReader(open(d / "cpu_time.csv")))
    tr = {r["name"]: r for r in csv.DictReader(open(d / "trace.csv"))}
    runs = int(next(iter(tr.values()))["runs"]) if tr else 0
    st = {n: load_traces(d, n, runs) for n in tr}
    extra = []
    extra.append(f"量測：`{shown(d)}`，{t0.group(1) if t0 else '?'} – {t1.group(1) if t1 else '?'}，開跑時 load "
                 f"{load0.group(1) if load0 else '?'}、GPU 閒置（`conditions.txt`）；程式版本 `{head.group(1)[:7] if head else '?'}`。"
                 f"沒有 perf（`perf_event_paranoid` = 4）也沒有 ncu／nsys，所以用下面三種方法；全部設定計時前都先 `cmp`"
                 f"（{'有不一致' if 'MISMATCH' in log else '全部一致'}）。")

    # 1. whole process
    rows = []
    for r in cpu:
        wall, tot = float(r["wall_s"]), float(r["total_ms"]) / 1000
        rows.append(["CUDA（預設）" if r["version"] == "cuda" else f"OpenMP {r['threads']}",
                     "—" if r["version"] == "cuda" else f"{r['schedule']} {'預設' if r['chunk'] == '0' else r['chunk']}",
                     f"{wall:.2f}", f"{float(r['user_s']):.2f}", f"{float(r['sys_s']):.2f}", f"{float(r['cpus']):.2f}",
                     f"**{float(r['util']):.2f}**" if r["version"] != "cuda" else f"{float(r['util']):.2f}（÷16）",
                     f"{tot:.2f}", f"{wall - tot:.2f}"])
    extra.append(f"**(1) 整個 process 的 CPU 使用率**（`/usr/bin/time -f \"%e %U %S\"`，train，1 次暖機後 {cpu[0]['runs'] if cpu else '?'} 次的中位數）。"
                 "平均同時在跑的核心數 = (user + sys) ÷ wall，使用率 = 它 ÷ T。wall 包含程式計時區間（total）以外的部分："
                 "載入 vocab／merges、讀 539 MB 的檔案、CUDA 的 context 建立與 hash table 上傳，這段大多是循序的，所以使用率會被它拉低；"
                 "表中最後一欄列出這段的長度：")
    extra.append(_table(["版本", "schedule", "wall (s)", "user (s)", "sys (s)", "平均核心數", "使用率", "其中 total (s)", "total 以外 (s)"], rows))

    # 2. stage utilization
    def stage_rows(name):
        med, T = st[name]
        out = []
        idle_all = sum(max(0.0, T * w - b) for s, (w, b, u) in med.items() if s != "all")
        for s in STAGES:
            if s not in med or med[s][0] < 0.005:
                continue
            w, b, u = med[s]
            idle = max(0.0, T * w - b)
            out.append([NAME[s], _ms(w), f"{u:.2f}", _ms(idle), f"{idle / idle_all * 100:.0f}%" if idle_all else "—"])
        w, b, u = med["all"]
        out.append(["**全部**", _ms(w), f"**{u:.2f}**", _ms(idle_all), "100%"])
        return out, T

    hdr = ["階段", "wall (ms)", "使用率", "閒置 thread·ms", "占全部閒置"]
    for name in ("train8", "train16"):
        if name in st:
            r_, T = stage_rows(name)
            extra.append(f"**(2) 各階段的使用率：{CFG[name]}**（`--thread-trace`，{runs} 次的中位數；使用率 = Σ 各 thread 忙碌時間 ÷ "
                         f"(T × 該階段 wall)，閒置 = T × wall − Σ 忙碌，也就是等 barrier 或還沒開始的時間）：")
            extra.append(_table(hdr, r_))
    if "clust8_static" in st and "clust8_dyn64" in st:
        a, _ = st["clust8_static"]
        b, _ = st["clust8_dyn64"]
        rows = []
        for s in ("pretok_pieces", "pretok_concat", "encode", "scan", "copy", "all"):
            if s in a and s in b:
                rows.append([NAME.get(s, "**全部**"), _ms(a[s][0]), f"{a[s][2]:.2f}", _ms(b[s][0]), f"{b[s][2]:.2f}"])
        extra.append("**mixed clustered（長 word 集中在一段），8 threads：static vs dynamic 64**（中位數）：")
        extra.append(_table(["階段", "static wall (ms)", "static 使用率", "dynamic 64 wall (ms)", "dynamic 64 使用率"], rows))
    orow = [[CFG[n], r["runs"], _ms(float(r["total_off_ms"])), _ms(float(r["total_on_ms"])), f"{float(r['overhead_pct']):+.2f}%"]
            for n, r in tr.items()]
    extra.append("**trace 的額外成本**（同一設定 trace 關／開交替各量 "
                 f"{runs} 次，total 中位數；要求 ≤ 2%）：")
    extra.append(_table(["設定", "次數", "total 關 (ms)", "total 開 (ms)", "差"], orow))
    gs = sorted(p.name for p in d.glob("gantt_*.svg"))
    if gs:
        extra.append("時間軸圖（每個 thread 一列，色塊是忙碌，空白是等 barrier／閒置；畫的是 total 為中位數的那一次）："
                     + "、".join(f"[`{g}`]({'../' + shown(d)}/{g})" for g in gs) + "。")
        for g in ("gantt_train8", "gantt_clustered8"):
            if (d / f"{g}.png").exists():
                extra.append(f"![{g}](../{shown(d)}/{g}.png)")

    # 3. GPU lanes
    L = {p.stem[len("lanes_"):]: lanes(p) for p in sorted(d.glob("raw/lanes_*.txt"))}
    lrows = []
    for k in ("train", "clustered", "words_64", "words_4096"):
        if k not in L:
            continue
        r = L[k]
        w = r["words"]
        un, so, lg = r["un"], r["so"], r["long"]
        lrows.append([k, f"{int(w.group(2)):,} / {int(w.group(3)):,}",
                      f"{float(un.group(2)):.2f} / {float(un.group(3)):.2f}" if un and int(un.group(1)) else "—",
                      f"{float(so.group(2)):.2f} / {float(so.group(3)):.2f}" if so and int(so.group(1)) else "—",
                      f"{float(lg.group(3)):.2f}（平均 {float(lg.group(4)):.0f} / 256）" if lg else "—",
                      r["self"].group(1) if r["self"] else "?"])
    extra.append("**(3) GPU 的 lane 使用率**（不是硬體量到的 warp execution efficiency，而是「lane 有沒有工作」的比例："
                 "用 `bin/util_gpu_lanes` 在 CPU 上照 kernel 的迴圈重跑一遍，算出每個 GPU thread 的工作量）。"
                 "k_short：warp = launch 順序上連續 32 個 word，使用率 = Σ lane 工作 ÷ (32 × 最大 lane 工作)，以 32 × 最大值加權平均；"
                 "工作量用兩種算法：merge 迴圈次數（題目定義）／hash 查詢次數（每輪查 n − 1 個 pair，較接近實際時間）。"
                 "排序 = D34 的 `--sort length`。k_long：每輪查 pair 的迴圈中有 pair 可查的 thread 數 ÷ 256。"
                 "重跑的 merge 結果和 `encode_word` 逐 word 比對（最後一欄），長 word 的輪數也和 GPU 回報的 `long rounds` 相同"
                 "（GPU 不計最後一輪找不到 pair 的那次，差值正好是長 word 數）。")
    extra.append(_table(["輸入", "短／長 word", "k_short 未排序（次數／查詢）", "k_short 排序", "k_long active threads",
                         "不一致 word 數"], lrows))
    d_ = {r["variant"]: r for r in m4_cuda} if m4_cuda else {}
    if "default" in d_ and "sort_length" in d_:
        a, b = d_["default"]["k_short_ms"], d_["sort_length"]["k_short_ms"]
        extra.append(f"對照實測（M4 `cuda.csv`，train）：k_short 未排序 {_ms(a)} ms、排序 {_ms(b)} ms（{a / b:.2f} 倍）；"
                     f"但排序本身（CPU）{_ms(d_['sort_length']['sort_ms'])} ms，加上 H2D 多傳 order 陣列，encode 反而從 "
                     f"{_ms(d_['default']['encode_ms'])} 變成 {_ms(d_['sort_length']['encode_ms'])} ms（§2 的 D34）。")

    app = [f"### L. Thread 使用率（{shown(d)}）\n"]
    for fn in ("cpu_time.csv", "trace.csv"):
        with open(d / fn) as f:
            lines = list(csv.reader(f))
        app.append(f"`{fn}`：\n\n" + _table(lines[0], lines[1:]) + "\n")
    for k, r in L.items():
        app.append(f"`raw/lanes_{k}.txt`：\n\n```\n" + (d / "raw" / f"lanes_{k}.txt").read_text().strip() + "\n```\n")
    app.append("開跑前後的狀況：\n\n```\n" + cond.strip() + "\n```\n")
    app.append(f"每次 trace 的原始資料在 `{shown(d)}/raw/trace_*.csv`；圖由 `scripts/plot_gantt.py` 重新產生"
               f"（指令在 `scripts/run_util.sh`）。\n")
    if (d / "side_experiments.md").exists():
        app.append(f"另外的兩個小實驗（臨時版本，未 commit；patch 與數字在 `{shown(d)}/side_experiments.md`）：\n\n"
                   + "```\n" + (d / "side_experiments.md").read_text().strip() + "\n```\n")

    # summary text
    c = {(r["version"], int(r["threads"])): r for r in cpu}
    t8, t16 = st.get("train8", ({}, 0))[0], st.get("train16", ({}, 0))[0]

    def idle_share(med, T, stage):
        tot = sum(max(0.0, T * w - b) for k, (w, b, u) in med.items() if k != "all")
        return max(0.0, T * med[stage][0] - med[stage][1]) / tot if tot and stage in med else 0

    direction = "使用率高；損失主要不是閒置，而是每個 thread 變慢（Task 10）"
    ab = ""
    if ("omp", 8) in c and t8:
        ab = (f"整個 process（train，含讀檔）：OpenMP 8 threads 平均 {float(c[('omp', 8)]['cpus']):.2f} 個核心在跑（使用率 "
              f"{float(c[('omp', 8)]['util']):.2f}），16 threads {float(c[('omp', 16)]['cpus']):.2f}（{float(c[('omp', 16)]['util']):.2f}），"
              f"CUDA {float(c[('cuda', 16)]['cpus']):.2f}。程式計時區間內（trace）：8 threads {t8['all'][2]:.2f}、16 threads "
              f"{t16['all'][2]:.2f}；encode 迴圈 {t8['encode'][2]:.2f}／{t16['encode'][2]:.2f}。")
        if "clust8_static" in st and "clust8_dyn64" in st:
            a, b = st["clust8_static"][0]["encode"], st["clust8_dyn64"][0]["encode"]
            ab += f"mixed clustered 8 threads 的 encode：static 使用率 {a[2]:.2f}（{_ms(a[0])} ms）→ dynamic 64 {b[2]:.2f}（{_ms(b[0])} ms）。"
        if "train" in L and L["train"]["un"]:
            ab += (f"GPU k_short（train）lane 使用率：未排序 {float(L['train']['un'].group(2)):.2f}，依長度排序 "
                   f"{float(L['train']['so'].group(2)):.2f}（以 merge 迴圈次數計）。")
    reason = ""
    if t8 and ("omp", 1) in c:
        u1, u8, u16 = (float(c[("omp", k)]["user_s"]) + float(c[("omp", k)]["sys_s"]) for k in (1, 8, 16))
        reason = (
            f"(1) **train 上 thread 幾乎都在做事**：8 threads 的計時區間內只有 {(1 - t8['all'][2]) * 100:.0f}% 是閒置（已查證）。"
            f"閒置主要在兩處：pretokenize 各塊（占閒置的 {idle_share(t8, 8, 'pretok_pieces') * 100:.0f}%）是每個 thread 固定一塊，"
            f"各塊 byte 數相同但內容不同，最快的一塊比最慢的少約 20%，沒有負載平衡（已查證：trace）；"
            f"「其他循序段」（{idle_share(t8, 8, 'other') * 100:.0f}%）是 pretokenize 結束時 master 釋放各塊的 Span 陣列"
            f"（約 1.66 GB，約 60 ms，其他 thread 等它；已查證：附錄 L 的小實驗 B）。encode 迴圈的 barrier 等待幾乎是 0。"
            f"(2) **效率損失不是閒置**：CPU 總時間（user + sys）從 1 thread 的 {u1:.1f} s 增加到 8 threads 的 {u8:.1f} s、"
            f"16 threads 的 {u16:.1f} s（已查證），同樣的工作花了更多 CPU 時間，也就是每個 thread 變慢；這和 Task 10 的 weak "
            f"scaling 結論一致（原因：共用的 L3／記憶體頻寬、hyper-threading，推斷）。整個 process 的使用率（8 threads "
            f"{float(c[('omp', 8)]['util']):.2f}）比計時區間內低，是因為 wall 還包含循序的載入 vocab 與讀檔（約 "
            f"{float(c[('omp', 8)]['wall_s']) - float(c[('omp', 8)]['total_ms']) / 1000:.1f} s）。"
            f"(3) **long word 集中時 static 會讓多數 thread 閒置**：mixed clustered 的 5,000 個長 word 都落在同一段，"
            f"static 把它們分給同一個 thread，其他 thread 很快做完就等（已查證：時間軸圖）；dynamic 64 把它們分散，使用率接近 1。"
            f"(4) **GPU**：k_short 一個 thread 一個 word，同一個 warp 的 32 個 word 長度不同，merge 迴圈次數不同，"
            f"短的先做完就閒置，要等最長的（lane 使用率約 0.39，以查詢次數算約 0.23）；依長度排序後同一個 warp 的 word 長度相同，"
            f"使用率接近 1（已查證：重算）。這和 M4 實測 k_short 變快一致，但排序本身的成本比省下的多（D34）。"
            f"k_long 在 words_64 時每輪只有約 40 個 thread 有 pair 可查（0.16），words_4096 時 256 個全滿（已查證：重算）；"
            f"這也是 Task 9 中 words_64 輸給 blockbpe 128 的原因之一（推斷）。"
            f"(5) **trace 的額外成本**：train 上 trace 開反而快 2–3%。小實驗 A（附錄 L）查證這是 heap 位置造成的："
            f"`tbuf`（各 thread 輸出 buffer 的 vector 標頭，24 bytes 一個，在 encode 迴圈中每次 push_back 都會寫）有 false sharing，"
            f"trace 的配置讓這個陣列換了 cache line 對齊；把每個標頭補滿一條 cache line 後，trace 開關差距 ≤ 1.5%，而且 encode 迴圈"
            f"快約 7%。trace 本身沒有可量到的成本。")
    return direction, ab, reason, extra, "\n".join(app)

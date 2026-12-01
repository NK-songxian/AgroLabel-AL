"""Generate per-class and per-density stratified tables from g1 report §3.3.

Source data: teammate g1 report (clean v2), per-image F1 / elapsed_ms table.
IMPORTANT: timing here is elapsed_ms (auxiliary口径), NOT the competition
primary口径 elapsed_from_open_ms. Sample n=8; class/density strata are tiny.
"""
import csv
import statistics as st
from pathlib import Path

OUT = Path(r"F:\AgroLabel-AL\runtime\sahi_tta_pilot\g1_stratified")
OUT.mkdir(parents=True, exist_ok=True)

# (image, disease_class, n_gt_lesions, F1_a, F1_m, F1_n, t_a, t_m, t_n)
ROWS = [
    ("apple_rust_68",                  "Apple",     2, 0.67, 0.50, 0.67,  2.2,  7.6,  1.4),
    ("banana_anthracnose_Baidu_0019",  "Banana",   30, 0.67, 0.23, 0.67,  6.5, 62.4,  6.9),
    ("cabbage_black_rot_Bing_0045",    "Cabbage",   7, 0.36, 0.00, 0.36,  3.1, 14.3,  5.1),
    ("corn_smut_google_0000",          "Corn",      3, 0.00, 1.00, 0.00, 26.3, 16.7,  7.8),
    ("corn_smut_google_0217",          "Corn",      3, 0.80, 0.57, 0.86,  2.3, 20.3,  6.4),
    ("grape_downy_mildew_150",         "Grape",     1, 1.00, 0.00, 1.00, 33.3, 17.1, 35.5),
    ("grapevine_leafroll_disease_86",  "Grapevine", 1, 1.00, 1.00, 1.00,  4.5,  4.9,  4.1),
    ("wheat_head_scab_Baidu_0001",     "Wheat",     2, 0.00, 0.00, 0.00,  6.0,  4.0,  1.5),
]

def density(n):
    if n <= 3:
        return "D1_le3"
    if n <= 20:
        return "D2_4to20"
    return "D3_gt20"

def agg(key_fn, key_name):
    groups = {}
    for r in ROWS:
        k = key_fn(r)
        groups.setdefault(k, []).append(r)
    out = []
    for k in sorted(groups):
        g = groups[k]
        out.append({
            key_name: k,
            "n_img": len(g),
            "n_lesions_total": sum(r[2] for r in g),
            "F1_assisted_mean": round(st.mean(r[3] for r in g), 3),
            "F1_manual_mean": round(st.mean(r[4] for r in g), 3),
            "F1_noprompt_mean": round(st.mean(r[5] for r in g), 3),
            "t_assisted_median": round(st.median(r[6] for r in g), 1),
            "t_manual_median": round(st.median(r[7] for r in g), 1),
            "t_noprompt_median": round(st.median(r[8] for r in g), 1),
        })
    return out

by_density = agg(lambda r: density(r[2]), "density")
by_class = agg(lambda r: r[1], "class")

def write_csv(name, rows, keys):
    p = OUT / name
    with p.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("written", p)

write_csv("by_density.csv", by_density, list(by_density[0].keys()))
write_csv("by_class.csv", by_class, list(by_class[0].keys()))

lines = [
    "# g1 三臂实验 · 分层统计（有限证据版）",
    "",
    "数据来源：g1 报告 v2（干净数据）§3.3 逐图明细，n=8 张图 × 3 臂。",
    "**计时口径**：此处为 `elapsed_ms`（动手时间，辅助口径），非比赛主口径 `elapsed_from_open_ms`。",
    "**统计效力**：每类仅 1–2 张，密度 D3 仅 1 张，以下为描述性统计，不作推断性结论。",
    "",
    "## 按病斑密度分层",
    "",
    "| 密度层 | 图数 | 病斑总数 | F1(assisted) | F1(manual) | F1(noprompt) | t_a中位(s) | t_m中位(s) |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]
for r in by_density:
    lines.append(
        f"| {r['density']} | {r['n_img']} | {r['n_lesions_total']} | "
        f"{r['F1_assisted_mean']} | {r['F1_manual_mean']} | {r['F1_noprompt_mean']} | "
        f"{r['t_assisted_median']} | {r['t_manual_median']} |"
    )
lines += [
    "",
    "**观察**：assisted 的 F1 优势集中在 D3（>20 病斑）层；D1（≤3 病斑）层三臂 F1 接近，",
    "且个别图（corn_smut_google_0000）出现 assisted 显著变慢（26.3s vs manual 16.7s），",
    "对应 g1 报告观察④「预标注给错方向时，纠正比重画更贵」。",
    "",
    "## 按类别分层",
    "",
    "| 类别 | 图数 | F1(assisted) | F1(manual) | F1(noprompt) | t_a中位(s) | t_m中位(s) |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for r in by_class:
    lines.append(
        f"| {r['class']} | {r['n_img']} | {r['F1_assisted_mean']} | "
        f"{r['F1_manual_mean']} | {r['F1_noprompt_mean']} | "
        f"{r['t_assisted_median']} | {r['t_manual_median']} |"
    )
lines += [
    "",
    "**观察**：Banana（30 病斑密集体）与 Cabbage 上 assisted F1 明显高于 manual；",
    "Corn / Wheat / Grape 上出现 assisted 为 0 的失败案例，且样本量过小，",
    "不足以支撑「某类预标注有效/无效」的结论。需 g2–g4 扩充后才可用于细分类别评分。",
    "",
    "## 对比赛评分的含义",
    "",
    "该分层表**不足以**支撑「细分类别/小样本 12 分」的高分 claim，",
    "但可作为「已识别差异、已定位失败模式」的证据，配合 g2–g4 使用。",
    "",
]
(OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")
print("written", OUT / "README.md")

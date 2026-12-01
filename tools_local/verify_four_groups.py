"""Independent verification of four-group three-arm experiment.

Reads raw exp_all CSVs (read-only from QQ download dir), recomputes key metrics,
adds paired statistical tests (Wilcoxon signed-rank) missing from the report.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SRC = Path(r"D:\QQDownloads\exp_all")
OUT = Path(r"F:\AgroLabel-AL\runtime\g1_stratified")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SRC / "per_image.csv", encoding="utf-8-sig")

print("=== macro/micro verification ===")
for arm in ["assisted", "manual", "noprompt"]:
    d = df[df.arm == arm]
    tp, fp, fn = d.tp.sum(), d.fp.sum(), d.fn.sum()
    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * p * r / (p + r) if p + r else 0
    print(f"{arm:9s} tp={tp:3d} fp={fp:3d} fn={fn:3d} "
          f"P={p:.4f} R={r:.4f} F1={f1:.4f} "
          f"t_med={d.elapsed_ms.median()/1000:.2f}s "
          f"t_open_med={d.elapsed_from_open_ms.median()/1000:.2f}s")

# wide format for paired tests
w = df.pivot_table(index="image_id", columns="arm",
                   values=["elapsed_ms", "elapsed_from_open_ms", "f1", "mask_iou"],
                   aggfunc="first")
print(f"\n=== paired Wilcoxon signed-rank (n={len(w)} pairs) ===")
rows = []
for a, b in [("assisted", "manual"), ("assisted", "noprompt"), ("manual", "noprompt")]:
    for metric in ["elapsed_ms", "elapsed_from_open_ms", "f1", "mask_iou"]:
        da = w[(metric, a)].astype(float)
        db = w[(metric, b)].astype(float)
        d = (da - db).dropna()
        if len(d) < 5 or (d == 0).all():
            continue
        try:
            stat, p = stats.wilcoxon(d, zero_method="wilcox")
        except ValueError:
            stat, p = float("nan"), float("nan")
        faster = int((d < 0).sum()) if "elapsed" in metric else int((d > 0).sum())
        rows.append({
            "pair": f"{a}-{b}", "metric": metric, "n": len(d),
            "median_diff": round(float(d.median()), 4),
            "mean_diff": round(float(d.mean()), 4),
            "win_count": faster,
            "wilcoxon_p": round(float(p), 8) if not np.isnan(p) else "nan",
            "significant_0.05": bool(p < 0.05) if not np.isnan(p) else False,
        })
res = pd.DataFrame(rows)
res.to_csv(OUT / "paired_significance.csv", index=False, encoding="utf-8-sig")
print(res.to_string(index=False))

# GT-viewed sensitivity
print("\n=== gt_viewed sensitivity ===")
for arm in ["assisted", "manual", "noprompt"]:
    d = df[df.arm == arm]
    clean = d[d.gt_viewed == 0]
    print(f"{arm:9s} all F1_micro={d.f1.mean():.4f} "
          f"clean(n={len(clean)}) F1_micro={clean.f1.mean():.4f} "
          f"n_gt_viewed={int(d.gt_viewed.sum())}")

# class balance
print("\n=== class coverage ===")
print(df.groupby("class_name").size().to_string())

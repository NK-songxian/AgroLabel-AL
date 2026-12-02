"""Compute per-class AP from already-saved gt.json/pred.json (no re-inference)."""
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path("/root/autodl-tmp/perclass")
OUT = ROOT / "out"
gt = json.loads((OUT / "gt.json").read_text(encoding="utf-8"))
preds = json.loads((OUT / "pred.json").read_text(encoding="utf-8"))
train_counts = {int(k): int(v) for k, v in
                json.loads((ROOT / "data/train_counts.json").read_text(encoding="utf-8")).items()}

rows = []
for cat in gt["categories"]:
    cid = cat["id"]
    g_anns = [a for a in gt["annotations"] if a["category_id"] == cid]
    p_anns = [p for p in preds if p["category_id"] == cid]
    ap50 = ap5095 = 0.0
    if g_anns and p_anns:
        sub = {**gt, "annotations": g_anns}
        gp, pp = OUT / f"s_gt_{cid}.json", OUT / f"s_pr_{cid}.json"
        gp.write_text(json.dumps(sub, ensure_ascii=False), encoding="utf-8")
        pp.write_text(json.dumps(p_anns, ensure_ascii=False), encoding="utf-8")
        c = COCO(str(gp)); d = c.loadRes(str(pp))
        e = COCOeval(c, d, "segm")
        e.evaluate(); e.accumulate(); e.summarize()
        ss = e.stats
        ap50 = float(ss[1]) if len(ss) > 1 else 0.0
        ap5095 = float(ss[0]) if len(ss) > 0 else 0.0
    rows.append({
        "id": cid, "name": cat["name"],
        "train": train_counts.get(cid, 0), "test_gt": len(g_anns),
        "n_pred": len(p_anns),
        "AP50": round(ap50, 4), "AP50_95": round(ap5095, 4),
    })

rows.sort(key=lambda r: r["AP50"])
(OUT / "per_class.csv").write_text(
    "id,name,train_inst,test_gt,n_pred,AP50,AP50_95\n" +
    "".join(f"{r['id']},{r['name']},{r['train']},{r['test_gt']},{r['n_pred']},"
            f"{r['AP50']},{r['AP50_95']}\n" for r in rows), encoding="utf-8")

print("=== bottom 15 by AP50 ===", flush=True)
for r in rows[:15]:
    print(f"  {r['name']:14s} AP50={r['AP50']:.4f} "
          f"train={r['train']:5d} test_gt={r['test_gt']:4d} pred={r['n_pred']:4d}", flush=True)
print("=== top 8 ===", flush=True)
for r in rows[-8:]:
    print(f"  {r['name']:14s} AP50={r['AP50']:.4f} "
          f"train={r['train']:5d} test_gt={r['test_gt']:4d}", flush=True)

tr = np.array([r["train"] for r in rows], float)
ap = np.array([r["AP50"] for r in rows], float)
corr = float(np.corrcoef(np.log1p(tr), ap)[0, 1])
print(f"[corr] log(train_inst) vs AP50 = {corr:.4f}", flush=True)
print("[saved]", OUT / "per_class.csv", flush=True)

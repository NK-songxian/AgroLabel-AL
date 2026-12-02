"""Per-class AP evaluation of B6 on full PlantSeg test (1560 imgs, 34 classes).

Outputs:
  - per-class AP50 / AP50-95, GT count, pred count
  - correlation between train instances and AP
  - weak-class ranking (bottom 12)
"""
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

ROOT = Path("/root/autodl-tmp/perclass")
IMG = ROOT / "data/images/test"
LBL = ROOT / "data/labels/test"
W = ROOT / "weights/b6_y26x_1280_best.pt"
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)

NAMES = [
    "Apple", "Banana", "Basil", "Bean", "Bell pepper", "Blueberry", "Broccoli",
    "Cabbage", "Carrot", "Cauliflower", "Celery", "Cherry", "Citrus", "Coffee",
    "Corn", "Cucumber", "Eggplant", "Garlic", "Ginger", "Grape", "Lettuce",
    "Maple", "Peach", "Plum", "Potato", "Raspberry", "Rice", "Soybean", "Squash",
    "Strawberry", "Tomato", "Wheat", "Cucumber2", "Cucumber3",
]

# read actual names from data.yaml if available
dy = Path("/root/autodl-tmp/perclass/data/data.yaml")
if dy.exists():
    txt = dy.read_text(encoding="utf-8")
    if "names:" in txt:
        names_part = txt.split("names:", 1)[1]
        parsed = []
        for line in names_part.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" in line:
                parsed.append(line.split(":", 1)[1].strip().strip("'\""))
            elif line.startswith("- "):
                parsed.append(line[2:].strip().strip("'\""))
            if parsed and len(parsed) >= 34:
                break
        if len(parsed) == 34:
            NAMES = parsed
            print("[info] names loaded from data.yaml", flush=True)


def parse_yolo(path, w, h):
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) < 7:
            continue
        c = int(p[0])
        xy = np.array([float(v) for v in p[1:]], dtype=np.float32).reshape(-1, 2)
        xy[:, 0] *= w
        xy[:, 1] *= h
        out.append((c, xy))
    return out


from PIL import Image
imgs = []
for p in sorted(IMG.glob("*.jpg")):
    with Image.open(p) as im:
        imgs.append((p.stem, im.width, im.height))
print(f"[info] images={len(imgs)}", flush=True)

images, anns = [], []
aid = 1
for iid, (stem, w, h) in enumerate(imgs, 1):
    images.append({"id": iid, "file_name": stem + ".jpg", "width": w, "height": h})
    for c, poly in parse_yolo(LBL / (stem + ".txt"), w, h):
        x, y = poly[:, 0], poly[:, 1]
        x0, y0, x1, y1 = float(x.min()), float(y.min()), float(x.max()), float(y.max())
        if x1 <= x0 or y1 <= y0:
            continue
        anns.append({
            "id": aid, "image_id": iid, "category_id": c,
            "segmentation": [[float(v) for v in poly.reshape(-1)]],
            "area": (x1 - x0) * (y1 - y0),
            "bbox": [x0, y0, x1 - x0, y1 - y0], "iscrowd": 0,
        })
        aid += 1

gt = {"images": images, "annotations": anns,
      "categories": [{"id": i, "name": NAMES[i]} for i in range(34)]}
gt_path = OUT / "gt.json"
gt_path.write_text(json.dumps(gt, ensure_ascii=False), encoding="utf-8")

model = YOLO(str(W))
preds = []
for iid, (stem, w, h) in enumerate(imgs, 1):
    res = model.predict(str(IMG / f"{stem}.jpg"), imgsz=1280, verbose=False)[0]
    if res.masks is None:
        continue
    for j, poly in enumerate(res.masks.xy):
        c = int(res.boxes.cls[j].item())
        conf = float(res.boxes.conf[j].item())
        x, y = poly[:, 0], poly[:, 1]
        x0, y0, x1, y1 = float(x.min()), float(y.min()), float(x.max()), float(y.max())
        if x1 <= x0 or y1 <= y0:
            continue
        preds.append({
            "image_id": iid, "category_id": c, "score": conf,
            "bbox": [x0, y0, x1 - x0, y1 - y0],
            "segmentation": [[float(v) for v in poly.reshape(-1)]],
        })
print(f"[info] predictions={len(preds)}", flush=True)

pr_path = OUT / "pred.json"
pr_path.write_text(json.dumps(preds, ensure_ascii=False), encoding="utf-8")

coco = COCO(str(gt_path))
det = coco.loadRes(str(pr_path))
ev = COCOeval(coco, det, "segm")
ev.evaluate()
ev.accumulate()
ev.summarize()
print(f"[result] overall mAP50={ev.stats[1]:.4f} mAP50_95={ev.stats[0]:.4f}", flush=True)

# per-category: this pycocotools build lacks ev.evals, so run one dedicated
# COCOeval per category. Unambiguous standard AP.
cat_ids = coco.getCatIds()
ap50_by_cat, ap5095_by_cat, gt_by_cat = {}, {}, {}
for cid in cat_ids:
    g_anns = [a for a in anns if a["category_id"] == cid]
    p_anns = [p for p in preds if p["category_id"] == cid]
    gt_by_cat[cid] = len(g_anns)
    if not g_anns or not p_anns:
        ap50_by_cat[cid], ap5095_by_cat[cid] = 0.0, 0.0
        continue
    sub_gt = {**gt, "annotations": g_anns}
    gp, pp = OUT / f"_gt_c{cid}.json", OUT / f"_pr_c{cid}.json"
    gp.write_text(json.dumps(sub_gt, ensure_ascii=False), encoding="utf-8")
    pp.write_text(json.dumps(p_anns, ensure_ascii=False), encoding="utf-8")
    c1 = COCO(str(gp))
    d1 = c1.loadRes(str(pp))
    e1 = COCOeval(c1, d1, "segm")
    e1.evaluate()
    e1.accumulate()
    ap50_by_cat[cid] = float(e1.stats[1])
    ap5095_by_cat[cid] = float(e1.stats[0])
print("[info] per-category AP computed", flush=True)
train_counts = {}
tc_path = ROOT / "data/train_counts.json"
if tc_path.exists():
    raw = json.loads(tc_path.read_text(encoding="utf-8"))
    train_counts = {int(k): int(v) for k, v in raw.items()}
    print("[info] train counts loaded", flush=True)

rows = []
for idx, cid in enumerate(cat_ids):
    name = next((c["name"] for c in gt["categories"] if c["id"] == cid), str(cid))
    rows.append({
        "id": cid, "name": name,
        "train_inst": train_counts.get(cid, 0),
        "test_gt": gt_by_cat.get(cid, 0),
        "AP50": round(ap50_by_cat.get(cid, 0.0), 4),
        "AP50_95": round(ap5095_by_cat.get(cid, 0.0), 4),
    })

rows.sort(key=lambda r: r["AP50"])
with (OUT / "per_class.csv").open("w", encoding="utf-8") as f:
    f.write("id,name,train_inst,test_gt,AP50,AP50_95\n")
    for r in rows:
        f.write(f"{r['id']},{r['name']},{r['train_inst']},{r['test_gt']},"
                f"{r['AP50']},{r['AP50_95']}\n")

print("\n=== bottom 12 classes by AP50 ===", flush=True)
for r in rows[:12]:
    print(f"  id={r['id']:2d} {r['name']:14s} AP50={r['AP50']:.4f} "
          f"train={r['train_inst']:5d} test_gt={r['test_gt']:4d}", flush=True)
print("\n=== top 5 ===", flush=True)
for r in rows[-5:]:
    print(f"  id={r['id']:2d} {r['name']:14s} AP50={r['AP50']:.4f} "
          f"train={r['train_inst']:5d} test_gt={r['test_gt']:4d}", flush=True)

tr = np.array([r["train_inst"] for r in rows], dtype=float)
ap = np.array([r["AP50"] for r in rows], dtype=float)
mask = tr > 0
if mask.sum() > 2:
    corr = float(np.corrcoef(np.log1p(tr[mask]), ap[mask])[0, 1])
    print(f"\n[corr] log(train_inst) vs AP50 = {corr:.4f}", flush=True)

(OUT / "summary.json").write_text(
    json.dumps({"overall_mAP50": float(ev.stats[1]),
                "overall_mAP50_95": float(ev.stats[0]),
                "corr_logtrain_ap50": corr if mask.sum() > 2 else None,
                "classes": rows}, indent=2, ensure_ascii=False),
    encoding="utf-8")
print("[saved]", OUT / "per_class.csv", flush=True)

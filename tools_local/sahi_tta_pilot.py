"""B6 + SAHI slicing + TTA pilot, self-contained (no sahi dependency).

Compares three inference modes on a fixed subset of PlantSeg test:
  1. baseline : single full-image inference at imgsz=1280
  2. sahi     : overlapping slices, each resized to 1280, results merged back
  3. sahi_tta : sahi + horizontal+vertical flip TTA per slice

Evaluation: COCOseg mAP50 / mAP50-95 via pycocotools, same as project COCOeval.
Small-object split: area < 32^2 px.

Usage:
  python tools_local/sahi_tta_pilot.py --limit 200 --slice 640 --overlap 0.2
"""
import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from ultralytics import YOLO

ROOT = Path(r"F:\AgroLabel-AL")
DATA = Path(r"F:\_plantseg\dataset_plantseg_34")
W = ROOT / "weights" / "b6_y26x_1280_best.pt"
OUT = ROOT / "runtime" / "sahi_tta_pilot"


def parse_yolo_lbl(path, w, h):
    """YOLO-seg txt -> list of (cls, polygon in pixels)."""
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


def build_gt(imgs, names):
    """Build COCO GT dict and image id map."""
    cats = [{"id": i, "name": n} for i, n in enumerate(names)]
    images, anns = [], []
    aid = 1
    for iid, (stem, w, h) in enumerate(imgs, start=1):
        images.append({"id": iid, "file_name": stem + ".jpg", "width": w, "height": h})
        lbl = DATA / "labels" / "test" / (stem + ".txt")
        for c, poly in parse_yolo_lbl(lbl, w, h):
            x, y = poly[:, 0], poly[:, 1]
            x0, y0, x1, y1 = x.min(), y.min(), x.max(), y.max()
            if x1 <= x0 or y1 <= y0:
                continue
            anns.append({
                "id": aid, "image_id": iid, "category_id": c,
                "segmentation": [[float(v) for v in poly.reshape(-1)]],
                "area": float((x1 - x0) * (y1 - y0)),
                "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
                "iscrowd": 0,
            })
            aid += 1
    return {"images": images, "annotations": anns, "categories": cats}


def pred_to_coco(res, iid, names):
    """Ultralytics seg result -> COCO detection entries (polygon -> bbox)."""
    if res.masks is None:
        return []
    boxes = res.boxes
    polys = res.masks.xy  # list of (N,2) in original image coords
    out = []
    for j, poly in enumerate(polys):
        c = int(boxes.cls[j].item())
        conf = float(boxes.conf[j].item())
        x, y = poly[:, 0], poly[:, 1]
        x0, y0, x1, y1 = x.min(), y.min(), x.max(), y.max()
        if x1 <= x0 or y1 <= y0:
            continue
        out.append({
            "image_id": iid, "category_id": c, "score": conf,
            "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
            "segmentation": [[float(v) for v in poly.reshape(-1)]],
        })
    return out


def clip_boxes_to_slice(bbox, sw, sh):
    x, y, bw, bh = bbox
    x0 = max(0.0, x)
    y0 = max(0.0, y)
    x1 = min(float(sw), x + bw)
    y1 = min(float(sh), y + bh)
    if x1 <= x0 or y1 <= y0:
        return None
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]


def infer_sahi(model, img, iid, slice_size, overlap, tta, imgsz=1280):
    """Slice inference with optional flip TTA; returns list of pred entries."""
    h, w = img.shape[:2]
    step = int(slice_size * (1 - overlap))
    slices = []
    for y in range(0, h, step):
        for x in range(0, w, step):
            x0, y0 = x, y
            x1, y1 = min(x + slice_size, w), min(y + slice_size, h)
            if x1 - x0 < 32 or y1 - y0 < 32:
                continue
            slices.append((x0, y0, x1, y1))

    preds = []
    for (x0, y0, x1, y1) in slices:
        crop = img[y0:y1, x0:x1]
        sh, sw = crop.shape[:2]
        variants = [crop]
        flips = []
        if tta:
            variants += [cv2.flip(crop, 1), cv2.flip(crop, 0)]
            flips = [None, "h", "v"]
        else:
            flips = [None]
        for variant, flip in zip(variants, flips):
            res = model.predict(variant, imgsz=imgsz, verbose=False)[0]
            entries = pred_to_coco(res, iid, model.names)
            for e in entries:
                bx, by, bw, bh = e["bbox"]
                # undo flip inside slice
                if flip == "h":
                    bx = sw - (bx + bw)
                elif flip == "v":
                    by = sh - (by + bh)
                e["bbox"] = [float(bx), float(by), float(bw), float(bh)]
                # clip to slice then shift to full image
                clipped = clip_boxes_to_slice(e["bbox"], sw, sh)
                if clipped is None:
                    continue
                e["bbox"] = [float(clipped[0] + x0), float(clipped[1] + y0),
                             float(clipped[2]), float(clipped[3])]
                preds.append(e)
    return preds


def nms_merge(preds, iou_thr=0.6):
    """Per-class greedy NMS over COCO-style det entries."""
    keep = []
    byc = {}
    for p in preds:
        byc.setdefault(p["category_id"], []).append(p)
    for c, items in byc.items():
        items = sorted(items, key=lambda z: -z["score"])
        used = [False] * len(items)
        for i in range(len(items)):
            if used[i]:
                continue
            keep.append(items[i])
            ax, ay, aw, ah = items[i]["bbox"]
            for j in range(i + 1, len(items)):
                if used[j]:
                    continue
                bx, by, bw, bh = items[j]["bbox"]
                ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
                iy = max(0, min(ay + ah, by + bh) - max(ay, by))
                inter = float(ix * iy)
                area = aw * ah + bw * bh - inter
                iou = inter / area if area > 0 else 0.0
                if iou >= iou_thr:
                    used[j] = True
    return keep


def evaluate(gt_dict, preds, label):
    """pycocotools mAP on GT json + pred list; returns dict."""
    gt_path = OUT / f"_gt_{label}.json"
    pr_path = OUT / f"_pred_{label}.json"
    gt_path.write_text(json.dumps(gt_dict, ensure_ascii=False), encoding="utf-8")
    pr_path.write_text(json.dumps(preds, ensure_ascii=False), encoding="utf-8")
    coco = COCO(str(gt_path))
    det = coco.loadRes(str(pr_path))
    ev = COCOeval(coco, det, "segm")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    stats = ev.stats
    # COCOeval standard area buckets:
    # stats[0]=AP_all, stats[1]=AP50_all, stats[3]=AP_small(0.50:0.95)
    return {
        "mode": label,
        "mAP50": float(stats[1]),
        "mAP50_95": float(stats[0]),
        "small_mAP50_95": float(stats[3]),
        "n_pred": len(preds),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--slice", type=int, default=640, dest="slice_size")
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--modes", default="baseline,sahi,sahi_tta")
    ap.add_argument("--device", default="0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only-large", action="store_true",
                    help="only sample images with max dimension > imgsz (where SAHI helps)")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(W))
    names = [model.names[i] for i in range(len(model.names))]

    import random
    rng = random.Random(args.seed)
    all_paths = sorted((DATA / "images" / "test").glob("*.jpg"))
    rng.shuffle(all_paths)
    imgs = []
    for p in all_paths:
        if len(imgs) >= args.limit:
            break
        with Image.open(p) as im:
            if args.only_large and max(im.size) <= args.imgsz:
                continue
            imgs.append((p.stem, im.width, im.height))
    dims = np.array([[w, h] for _, w, h in imgs])
    print(f"[info] images={len(imgs)} modes={args.modes} "
          f"median_size={np.median(dims, axis=0).astype(int).tolist()} "
          f"frac_large={float(np.mean(np.max(dims, axis=1) > args.imgsz)):.3f}", flush=True)

    gt_dict = build_gt(imgs, names)
    gt_path = OUT / "gt.json"
    gt_path.write_text(json.dumps(gt_dict, ensure_ascii=False), encoding="utf-8")

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    results = []
    for mode in modes:
        preds = []
        t0 = time.time()
        lat = []
        for iid, (stem, w, h) in enumerate(imgs, start=1):
            img = cv2.imread(str(DATA / "images" / "test" / f"{stem}.jpg"))
            ts = time.time()
            if mode == "baseline":
                res = model.predict(img, imgsz=args.imgsz, verbose=False,
                                    device=args.device)[0]
                preds += pred_to_coco(res, iid, names)
            else:
                tta = (mode == "sahi_tta")
                s = infer_sahi(model, img, iid, args.slice_size, args.overlap,
                               tta, args.imgsz)
                # NMS merge after mapping back to full image
                s = nms_merge(s)
                preds += s
            lat.append((time.time() - ts) * 1000)
        elapsed = time.time() - t0
        p95 = float(np.percentile(lat, 95))
        metric = evaluate(gt_dict, preds, mode)
        metric.update({"elapsed_s": round(elapsed, 1), "p95_ms": round(p95, 1),
                       "mean_ms": round(float(np.mean(lat)), 1)})
        results.append(metric)
        print(f"[done] {metric}", flush=True)

        # per-image raw latency dump for later audit
        (OUT / f"lat_{mode}.json").write_text(json.dumps(lat), encoding="utf-8")

    (OUT / "summary.json").write_text(
        json.dumps({"args": vars(args), "results": results}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    print("[saved]", OUT / "summary.json", flush=True)


if __name__ == "__main__":
    main()

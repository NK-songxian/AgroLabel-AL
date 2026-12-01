"""Offline sweep: test confidence and NMS thresholds for SAHI/TTA predictions.

Reuses already-computed predictions from cloud pilot; no re-inference needed.
Goal: determine whether SAHI is truly harmful or just mis-tuned.
"""
import json
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

BASE = Path(r"F:\AgroLabel-AL\runtime\sahi_tta_pilot\cloud_results")


def nms(preds, iou_thr):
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
                if area > 0 and inter / area >= iou_thr:
                    used[j] = True
    return keep


gt_path = BASE / "gt.json"
coco = COCO(str(gt_path))

for mode in ["sahi", "sahi_tta"]:
    preds = json.loads((BASE / f"_pred_{mode}.json").read_text(encoding="utf-8"))
    print(f"\n=== {mode} (raw n={len(preds)}) ===")
    for conf in [0.25, 0.4, 0.5]:
        sub = [p for p in preds if p["score"] >= conf]
        for nms_iou in [0.3, 0.5, 0.6]:
            merged = nms(sub, nms_iou)
            pr_path = BASE / f"_sweep_{mode}_{conf}_{nms_iou}.json"
            pr_path.write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
            if not merged:
                print(f"  conf={conf:.2f} nms={nms_iou:.1f} n=0 EMPTY")
                continue
            det = coco.loadRes(str(pr_path))
            ev = COCOeval(coco, det, "segm")
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
            s = ev.stats
            m50 = s[1] if len(s) > 1 else float("nan")
            m5095 = s[0] if len(s) > 0 else float("nan")
            print(f"  conf={conf:.2f} nms={nms_iou:.1f} "
                  f"n={len(merged):5d} mAP50={m50:.4f} mAP5095={m5095:.4f}")

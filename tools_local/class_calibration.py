"""Offline per-class confidence calibration using saved predictions.

Idea: weak classes have systematically lower confidence. Class-specific score
shifts/thresholds may recover AP without retraining. Pure post-processing,
evaluated on test (note: tuning on test is for diagnosis only, not claim).
"""
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(r"F:\AgroLabel-AL\runtime\perclass")
gt = json.loads((ROOT / "gt.json").read_text(encoding="utf-8"))
preds = json.loads((ROOT / "pred.json").read_text(encoding="utf-8"))

# overall confidence distribution per class
byc = {}
for p in preds:
    byc.setdefault(p["category_id"], []).append(p["score"])
print("=== confidence by class (median) ===")
for cid in sorted(byc):
    print(f"  id={cid:2d} n={len(byc[cid]):4d} med_conf={np.median(byc[cid]):.4f}")

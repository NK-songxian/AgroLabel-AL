"""Copy a fixed random subset of PlantSeg test images+labels for cloud pilot."""
import random
import shutil
from pathlib import Path

src = Path(r"F:\_plantseg\dataset_plantseg_34")
dst = Path(r"F:\AgroLabel-AL\runtime\sahi_tta_pilot\cloud_data")
(dst / "images").mkdir(parents=True, exist_ok=True)
(dst / "labels").mkdir(parents=True, exist_ok=True)

imgs = sorted((src / "images" / "test").glob("*.jpg"))
random.Random(42).shuffle(imgs)
sel = imgs[:300]

n = 0
for p in sel:
    shutil.copy2(p, dst / "images" / p.name)
    lbl = src / "labels" / "test" / (p.stem + ".txt")
    if lbl.exists():
        shutil.copy2(lbl, dst / "labels" / lbl.name)
    n += 1

print(f"copied {n} images to {dst}")

"""Find test images missing on cloud, copy them to a staging dir for scp."""
import shutil
import subprocess
from pathlib import Path

src = Path(r"F:\_plantseg\dataset_plantseg_34\images\test")
stage = Path(r"F:\AgroLabel-AL\runtime\perclass_stage")
stage.mkdir(parents=True, exist_ok=True)

r = subprocess.run(
    ["ssh", "-o", "BatchMode=yes", "-p", "41766",
     "root@connect.westd.seetacloud.com",
     "find /root/autodl-tmp/perclass/data/images/test -name '*.jpg' -printf '%f\\n'"],
    capture_output=True, text=True, encoding="utf-8", timeout=60,
)
remote = set(r.stdout.strip().splitlines())
local = {p.name for p in src.glob("*.jpg")}
missing = local - remote
print(f"local={len(local)} remote={len(remote)} missing={len(missing)}")
for name in sorted(missing):
    shutil.copy2(src / name, stage / name)
print(f"staged to {stage}")

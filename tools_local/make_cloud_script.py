"""Rewrite local pilot script paths for AutoDL container."""
from pathlib import Path

src = Path(r"F:\AgroLabel-AL\tools_local\sahi_tta_pilot.py")
dst = Path(r"F:\AgroLabel-AL\runtime\sahi_tta_pilot\sahi_tta_cloud.py")

s = src.read_text(encoding="utf-8")
s = s.replace('ROOT = Path(r"F:\\AgroLabel-AL")',
              'ROOT = Path("/root/autodl-tmp/sahi_pilot")')
s = s.replace('DATA = Path(r"F:\\_plantseg\\dataset_plantseg_34")',
              'DATA = ROOT / "data"')
dst.write_text(s, encoding="utf-8")

for line in s.splitlines():
    if line.startswith("ROOT =") or line.startswith("DATA =") or line.startswith("W ="):
        print(line)

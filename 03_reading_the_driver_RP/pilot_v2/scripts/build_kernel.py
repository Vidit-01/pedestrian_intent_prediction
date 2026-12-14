"""Embed config.json (+ its sha256) and the GPS shift into a script for Kaggle."""
import sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
src, dst, shift = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "0"
text = src.read_text(encoding="utf-8")
cfg = (root / "config.json").read_text(encoding="utf-8")
sha = (root / "config.sha256").read_text().strip()
assert '"""' not in cfg
dst.write_text(text.replace("@@CONFIG@@", cfg).replace("@@SHA@@", sha).replace("@@GPS_SHIFT@@", shift), encoding="utf-8")
print("built", dst)

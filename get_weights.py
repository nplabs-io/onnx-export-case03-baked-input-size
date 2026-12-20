"""Download the OFFICIAL yolov8n.pt and check its fingerprint (sha256)."""
import hashlib
import urllib.request
from pathlib import Path

URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt"
SHA256 = "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"
OUT = Path("yolov8n.pt")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


if __name__ == "__main__":
    if not OUT.exists():
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, OUT)
    digest = sha256(OUT)
    if digest != SHA256:
        raise SystemExit(f"yolov8n.pt MISMATCH (sha256 {digest[:12]}...), delete it and run again")
    print(f"yolov8n.pt OK (sha256 {digest[:12]}...)")

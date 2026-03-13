"""
setup.py  –  Run this once to download all required model files into models/
Usage:  python setup.py
"""

import os
import sys
import requests
from tqdm import tqdm

GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

def log_ok(msg):   print(f"{GREEN}  ✔  {msg}{RESET}")
def log_warn(msg): print(f"{YELLOW}  ⚠  {msg}{RESET}")
def log_err(msg):  print(f"{RED}  ✖  {msg}{RESET}")
def log_info(msg): print(f"     {msg}")

# ── Models go into the shared models/ folder one level up ────────────────────
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
os.makedirs(MODELS_DIR, exist_ok=True)

FILES = {
    "deploy.prototxt": {
        "size_mb": 0.03,
        "urls": [
            "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
        ],
    },
    "res10_300x300_ssd_iter_140000.caffemodel": {
        "size_mb": 10.1,
        "urls": [
            "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel",
            "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel",
        ],
    },
    "MobileNetSSD_deploy.prototxt": {
        "size_mb": 0.04,
        "urls": [
            "https://raw.githubusercontent.com/opencv/opencv_extra/master/testdata/dnn/MobileNetSSD_deploy.prototxt",
            "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/voc/MobileNetSSD_deploy.prototxt",
            "https://raw.githubusercontent.com/nikmart/pi-object-detection/master/MobileNetSSD_deploy.prototxt",
        ],
    },
    "MobileNetSSD_deploy.caffemodel": {
        "size_mb": 23.1,
        "urls": [
            "https://github.com/chuanqi305/MobileNet-SSD/raw/master/MobileNetSSD_deploy.caffemodel",
            "https://huggingface.co/spaces/Imran606/cds/resolve/main/MobileNetSSD_deploy.caffemodel",
            "https://github.com/nikmart/pi-object-detection/raw/master/MobileNetSSD_deploy.caffemodel",
        ],
    },
}


def download_with_progress(url: str, dest: str) -> bool:
    try:
        resp = requests.get(url, stream=True, timeout=60,
                            headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True,
            desc=f"  → {os.path.basename(dest)}", leave=False
        ) as bar:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
                bar.update(len(chunk))
        size = os.path.getsize(dest)
        if size < 1024:
            log_warn(f"File too small ({size} bytes) — likely an error page, skipping.")
            os.remove(dest)
            return False
        return True
    except Exception as exc:
        if os.path.exists(dest):
            os.remove(dest)
        log_warn(f"Failed ({exc})")
        return False


def setup_models():
    print(f"\n{BOLD}=== Camera Analysis — Model Setup ==={RESET}")
    print(f"     Models folder: {os.path.abspath(MODELS_DIR)}\n")
    all_ok = True

    for filename, info in FILES.items():
        dest = os.path.join(MODELS_DIR, filename)

        if os.path.exists(dest) and os.path.getsize(dest) > 1024:
            log_ok(f"{filename}  ({os.path.getsize(dest)/1e6:.1f} MB) — already present")
            continue

        print(f"\n  {BOLD}{filename}{RESET}  (~{info['size_mb']} MB)")

        success = False
        for i, url in enumerate(info["urls"], 1):
            log_info(f"Trying source {i}/{len(info['urls'])}: {url[:70]}...")
            if download_with_progress(url, dest):
                log_ok(f"{filename} — downloaded ({os.path.getsize(dest)/1e6:.1f} MB)")
                success = True
                break

        if not success:
            log_err(f"{filename} — all sources failed!")
            log_err(f"  Place it manually here: {dest}")
            all_ok = False

    print()
    if all_ok:
        print(f"{GREEN}{BOLD}✔  All models ready — run:  python main.py{RESET}\n")
    else:
        print(f"{RED}{BOLD}✖  Some models missing. Fix errors above, then re-run.{RESET}\n")
        sys.exit(1)


if __name__ == "__main__":
    setup_models()
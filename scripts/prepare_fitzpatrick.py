"""
CareBot AI - extra skin images from Fitzpatrick17k (training data only)

Fitzpatrick17k (Groh et al., CVPR-W 2021) lists 16,577 clinical photos from
two online dermatology atlases with condition labels.
  Repository / terms: https://github.com/mattgroh/fitzpatrick17k
  Annotations: CC BY-NC-SA 3.0 (non-commercial). The images themselves stay
  the property of the source atlases: they are downloaded for local training
  only and are git-ignored, never redistributed with CareBot.

Status (Nov 2026): the dermaamin.com URLs (~76% of the dataset) return 404;
the atlasdermatologico.com.br images still download, so only those are used.

These are clinical/atlas photos, not phone photos like SCIN, so they are
added to the TRAIN split only - validation and test stay pure SCIN, which
keeps the reported accuracy about real phone photos. A capped sample of
"other" inflammatory conditions is included so that "atlas-style photo" does
not become a shortcut for the named classes.

Output:
  datasets/fitz17k_images/<md5>.jpg
  datasets/fitz17k_processed/manifest.csv  (same columns as the SCIN manifest)
"""
import argparse
import io
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from PIL import Image

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW = os.path.join(BASE, "datasets", "fitz17k_raw")
IMAGES = os.path.join(BASE, "datasets", "fitz17k_images")
OUT = os.path.join(BASE, "datasets", "fitz17k_processed")
CSV_URL = "https://raw.githubusercontent.com/mattgroh/fitzpatrick17k/main/fitzpatrick17k.csv"
USER_AGENT = "CareBot-AI/1.0 (educational healthcare assistant)"
MAX_SIDE = 448

# Fitzpatrick17k label -> CareBot merged class (see prepare_scin.py).
LABEL_MAP = {
    "allergic contact dermatitis": "Eczema / Dermatitis",
    "eczema": "Eczema / Dermatitis",
    "dyshidrotic eczema": "Eczema / Dermatitis",
    "lichen simplex": "Eczema / Dermatitis",
    "neurodermatitis": "Eczema / Dermatitis",
    "urticaria": "Urticaria (Hives)",
    "tick bite": "Insect Bite",
    "acne": "Acne / Folliculitis",
    "acne vulgaris": "Acne / Folliculitis",
    "folliculitis": "Acne / Folliculitis",
    "psoriasis": "Psoriasis",
    "pustular psoriasis": "Psoriasis",
}
# Benign inflammatory conditions that SCIN also files under "Other".
OTHER_LABELS = {
    "lichen planus", "pityriasis rosea", "scabies", "seborrheic dermatitis", "prurigo nodularis",
    "granuloma annulare", "erythema multiforme", "drug eruption", "fixed eruptions", "rosacea",
    "keratosis pilaris", "perioral dermatitis",
}
OTHER = "Other Skin Condition"


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def download(row) -> str:
    dst = os.path.join(IMAGES, f"{row.md5hash}.jpg")
    if os.path.exists(dst):
        return dst
    time.sleep(0.5)  # be gentle with a small volunteer-run site
    img = Image.open(io.BytesIO(fetch(row.url))).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    tmp = dst + ".part"
    img.save(tmp, "JPEG", quality=92)
    os.replace(tmp, dst)
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-other", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(RAW, exist_ok=True)
    csv_path = os.path.join(RAW, "fitzpatrick17k.csv")
    if not os.path.exists(csv_path):
        with open(csv_path, "wb") as f:
            f.write(fetch(CSV_URL))
    df = pd.read_csv(csv_path)
    df = df[df.url.str.contains("atlasdermatologico", na=False)]
    # qc "3 Wrongly labelled" (dermatologist review in the original paper).
    df = df[~df.qc.fillna("").astype(str).str.startswith("3")]

    named = df[df.label.isin(LABEL_MAP)].assign(merged=lambda d: d.label.map(LABEL_MAP))
    other = df[df.label.isin(OTHER_LABELS)]
    other = other.sample(min(args.max_other, len(other)), random_state=args.seed).assign(merged=OTHER)
    sel = pd.concat([named, other]).drop_duplicates("md5hash")
    print(f"{len(sel)} atlas images selected; downloading...", flush=True)

    os.makedirs(IMAGES, exist_ok=True)
    paths, failed = {}, 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download, r): r.md5hash for r in sel.itertuples()}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                paths[futures[fut]] = fut.result()
            except Exception:
                failed += 1
            if i % 100 == 0:
                print(f"  {i}/{len(futures)}", flush=True)

    sel = sel[sel.md5hash.isin(paths)]
    out = pd.DataFrame({
        "path": sel.md5hash.map(lambda h: os.path.relpath(paths[h], BASE).replace("\\", "/")),
        "case_id": "fitz_" + sel.md5hash,
        "label": sel.merged,
        "fine_label": "",
        "scin_label": sel.label,
        "label_weight": 1.0,
        "split": "train",
        "source": "fitzpatrick17k",
    })
    os.makedirs(OUT, exist_ok=True)
    out.to_csv(os.path.join(OUT, "manifest.csv"), index=False)
    print(f"\nFailed downloads: {failed}")
    print(out.label.value_counts().to_string())


if __name__ == "__main__":
    main()

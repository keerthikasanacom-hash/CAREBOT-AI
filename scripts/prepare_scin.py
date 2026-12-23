"""
CareBot AI - SCIN skin-image dataset preparation

SCIN (Skin Condition Image Network, Google Research, 2024) contains ~10k
smartphone photos of skin conditions contributed by US internet users, with
condition labels from up to 3 dermatologists.
  Repository / terms: https://github.com/google-research-datasets/scin
  Paper: Ward et al., "Creating an Empirical Dermatology Dataset Through
         Crowdsourcing With Web Search Advertisements", JAMA Netw Open 2024.

This script:
  1. downloads scin_cases.csv / scin_labels.csv (if missing),
  2. keeps cases whose top dermatologist label has weight >= 0.5,
  3. maps SCIN condition names to CareBot's 11 fine classes (rarer conditions
     -> "Other Skin Condition") and to 8 *merged* classes used for training:
     look-alike conditions that phone photos cannot separate reliably are
     grouped (eczema + contact dermatitis + other dermatitis; acne +
     folliculitis; cold sores + shingles),
  4. splits train / val / test **by case** (a case has up to 3 photos of the
     same skin; splitting by photo would leak test answers into training).
     The split is stratified on the fine class with a fixed seed, so the
     test photos are identical to the original 11-class version,
  5. adds, to TRAIN only, cases whose top single label was < 0.5 but whose
     merged group reaches >= 0.5 (e.g. 0.4 eczema + 0.3 contact dermatitis),
  6. downloads only the needed photos, resized to max 448px JPEG.

Output:
  datasets/scin_images/<image_id>.jpg
  datasets/scin_processed/manifest.csv   (path, case_id, label, split)
  datasets/scin_processed/classes.json
"""
import argparse
import ast
import io
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from PIL import Image

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW = os.path.join(BASE, "datasets", "scin_raw")
IMAGES = os.path.join(BASE, "datasets", "scin_images")
OUT = os.path.join(BASE, "datasets", "scin_processed")
BUCKET = "https://storage.googleapis.com/dx-scin-public-data/"
USER_AGENT = "CareBot-AI/1.0 (educational healthcare assistant)"
MAX_SIDE = 448
MIN_LABEL_WEIGHT = 0.5

# SCIN dermatologist label -> CareBot class. Everything else that is
# confidently labeled becomes "Other Skin Condition".
CLASS_MAP = {
    "Eczema": "Eczema",
    "Allergic Contact Dermatitis": "Contact Dermatitis",
    "Irritant Contact Dermatitis": "Contact Dermatitis",
    "CD - Contact dermatitis": "Contact Dermatitis",
    "Urticaria": "Urticaria (Hives)",
    "Insect Bite": "Insect Bite",
    "Folliculitis": "Folliculitis",
    "Psoriasis": "Psoriasis",
    "Tinea": "Fungal Infection (Tinea)",
    "Tinea Versicolor": "Fungal Infection (Tinea)",
    "Acne": "Acne",
    "Herpes Zoster": "Shingles (Herpes Zoster)",
    "Herpes Simplex": "Cold Sores (Herpes Simplex)",
}
OTHER = "Other Skin Condition"

# Fine class / extra SCIN dermatitis labels -> merged training class.
DERMATITIS = "Eczema / Dermatitis"
MERGED = {
    "Eczema": DERMATITIS,
    "Contact Dermatitis": DERMATITIS,
    "Acne": "Acne / Folliculitis",
    "Folliculitis": "Acne / Folliculitis",
    "Cold Sores (Herpes Simplex)": "Herpes (Cold Sores / Shingles)",
    "Shingles (Herpes Zoster)": "Herpes (Cold Sores / Shingles)",
}
EXTRA_DERMATITIS = {  # SCIN labels that were "Other" in the fine scheme
    "Acute dermatitis, NOS", "Chronic dermatitis, NOS", "Acute and chronic dermatitis",
    "Lichen Simplex Chronicus", "Stasis Dermatitis", "Infected eczema",
    "Lichenified eczematous dermatitis", "Photodermatitis",
}


def merged_label(scin_label: str) -> str:
    if scin_label in EXTRA_DERMATITIS:
        return DERMATITIS
    fine = CLASS_MAP.get(scin_label, OTHER)
    return MERGED.get(fine, fine)


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def download_image(rel_path: str) -> str:
    """Download one SCIN image, resize, save as JPEG; returns local path."""
    image_id = os.path.splitext(os.path.basename(rel_path))[0]
    dst = os.path.join(IMAGES, f"{image_id}.jpg")
    if os.path.exists(dst):
        return dst
    img = Image.open(io.BytesIO(fetch(BUCKET + rel_path))).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    tmp = dst + ".part"
    img.save(tmp, "JPEG", quality=92)
    os.replace(tmp, dst)
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(RAW, exist_ok=True)
    for name in ("scin_cases.csv", "scin_labels.csv"):
        path = os.path.join(RAW, name)
        if not os.path.exists(path):
            print(f"Downloading {name}...")
            with open(path, "wb") as f:
                f.write(fetch(BUCKET + "dataset/" + name))

    cases = pd.read_csv(os.path.join(RAW, "scin_cases.csv"), dtype=str)
    labels = pd.read_csv(os.path.join(RAW, "scin_labels.csv"), dtype=str)
    df = cases.merge(labels, on="case_id")

    rows, extra_rows = [], []
    for _, r in df.iterrows():
        w = r.get("weighted_skin_condition_label")
        if not isinstance(w, str) or not w.strip() or w.strip() == "{}":
            continue
        weights = ast.literal_eval(w)
        cond, weight = max(weights.items(), key=lambda kv: kv[1])
        images = [r[c] for c in ("image_1_path", "image_2_path", "image_3_path") if isinstance(r[c], str) and r[c]]
        if weight >= MIN_LABEL_WEIGHT:
            for p in images:
                rows.append({"case_id": r["case_id"], "fine_label": CLASS_MAP.get(cond, OTHER),
                             "label": merged_label(cond), "scin_label": cond, "label_weight": weight, "rel_path": p})
            continue
        # Lower agreement on the exact condition: keep if the merged group is
        # confident (summed weight) - training data only.
        group_w = {}
        for c, v in weights.items():
            group_w[merged_label(c)] = group_w.get(merged_label(c), 0.0) + v
        group, gw = max(group_w.items(), key=lambda kv: kv[1])
        if gw >= MIN_LABEL_WEIGHT and group != OTHER:
            for p in images:
                extra_rows.append({"case_id": r["case_id"], "fine_label": "", "label": group, "scin_label": cond,
                                   "label_weight": round(gw, 3), "rel_path": p, "split": "train"})
    data = pd.DataFrame(rows)

    # Stratified split by case on the fine class: 70% train / 15% val / 15% test.
    rng = np.random.default_rng(args.seed)
    case_label = data.drop_duplicates("case_id").set_index("case_id")["fine_label"]
    split = {}
    for label, ids in case_label.groupby(case_label):
        ids = list(ids.index)
        rng.shuffle(ids)
        n_val, n_test = round(len(ids) * 0.15), round(len(ids) * 0.15)
        for i, cid in enumerate(ids):
            split[cid] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    data["split"] = data["case_id"].map(split)
    data = pd.concat([data, pd.DataFrame(extra_rows)], ignore_index=True)
    data["source"] = "scin"

    print(f"{data.case_id.nunique():,} cases / {len(data):,} images selected. Downloading (resized to {MAX_SIDE}px)...")
    os.makedirs(IMAGES, exist_ok=True)
    paths, failed = {}, []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_image, p): p for p in data["rel_path"]}
        for i, fut in enumerate(as_completed(futures), 1):
            p = futures[fut]
            try:
                paths[p] = fut.result()
            except Exception as exc:  # keep going; report at the end
                failed.append((p, str(exc)[:80]))
            if i % 500 == 0:
                print(f"  {i:,}/{len(futures):,}", flush=True)
    data["path"] = data["rel_path"].map(paths)
    data = data.dropna(subset=["path"])
    data["path"] = data["path"].map(lambda p: os.path.relpath(p, BASE).replace("\\", "/"))

    os.makedirs(OUT, exist_ok=True)
    data[["path", "case_id", "label", "fine_label", "scin_label", "label_weight", "split", "source"]].to_csv(
        os.path.join(OUT, "manifest.csv"), index=False)
    classes = sorted(data["label"].unique(), key=lambda c: (c == OTHER, c))
    with open(os.path.join(OUT, "classes.json"), "w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)

    print(f"\nFailed downloads: {len(failed)}" + (f" e.g. {failed[:2]}" if failed else ""))
    print(data.pivot_table(index="label", columns="split", values="path", aggfunc="count", fill_value=0)
          [["train", "val", "test"]].to_string())


if __name__ == "__main__":
    main()

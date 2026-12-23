"""
Image-Based Disease Detection Module (Module 3).

Primary path: a CNN fine-tuned on the SCIN dataset (real smartphone photos of
skin conditions with dermatologist labels) by scripts/train_image_model.py,
exported to ONNX and run here with onnxruntime (no PyTorch/TensorFlow needed).

The legacy colour/texture heuristic remains for research only; the API never
uses it as a substitute when the trained model is unavailable.

The API rejects unusable images and uncertain predictions. Quality checks
are simple, unvalidated heuristics rather than medical safety guarantees.
"""
import io
import json
import logging
import threading
from typing import List, Optional

import numpy as np
from PIL import Image, ImageOps

from app.core.config import settings

log = logging.getLogger(__name__)

# Classes of the fallback heuristic only; the CNN's classes come from
# models/image_model/config.json.
CLASSES = [
    "Eczema",
    "Psoriasis",
    "Fungal Skin Infection",
    "Acne",
    "Likely Normal / Healthy Skin",
]

RECOMMENDATIONS = {
    "Eczema": "Moisturize often with a fragrance-free cream, use mild soap, and avoid known irritants. See a doctor or dermatologist if it is widespread, oozing, or not improving.",
    "Contact Dermatitis": "Identify and avoid what touched the skin (new soaps, cosmetics, jewellery, plants). Cool compresses and a fragrance-free moisturizer can help; see a doctor if it spreads, blisters, or affects the face.",
    "Urticaria (Hives)": "Hives often settle within hours to days; a non-drowsy antihistamine from a pharmacist may help. Seek emergency care right away if you have lip, tongue or throat swelling or trouble breathing.",
    "Insect Bite": "Wash the area, apply a cold compress, and avoid scratching. See a doctor if redness spreads, it becomes hot or painful, or you develop fever.",
    "Folliculitis": "Keep the area clean, avoid shaving or tight clothing over it, and use warm compresses. See a doctor if it spreads, becomes painful, or keeps coming back.",
    "Psoriasis": "Keep the skin moisturized and note triggers such as stress or infections. A doctor or dermatologist can confirm it and recommend effective treatments.",
    "Fungal Infection (Tinea)": "Keep the area clean and dry; an over-the-counter antifungal cream used for 2-4 weeks often helps. See a doctor if it spreads, is on the scalp or nails, or doesn't improve.",
    "Fungal Skin Infection": "Keep the area clean and dry. Over-the-counter antifungal treatment may help; see a doctor if it spreads.",
    "Acne": "Wash gently twice a day, use non-comedogenic products, and avoid picking. See a dermatologist for painful, scarring or persistent acne.",
    "Shingles (Herpes Zoster)": "See a doctor soon - antiviral medicine works best within 3 days of the rash appearing. Seek urgent care if it is near the eye. Keep blisters covered and avoid contact with pregnant women and newborns.",
    "Cold Sores (Herpes Simplex)": "Cold sores usually heal in 1-2 weeks; antiviral creams from a pharmacist can shorten them. Avoid kissing and sharing cups while sores are present. See a doctor if they are frequent or near the eye.",
    # Merged classes (current model): look-alike conditions grouped together.
    "Eczema / Dermatitis": "This looks like eczema or dermatitis (including contact dermatitis from something that touched the skin). Moisturize often with a fragrance-free cream, use mild soap, and avoid likely triggers such as new soaps, cosmetics, jewellery or plants. See a doctor if it is widespread, oozing, blistering, on the face, or not improving.",
    "Acne / Folliculitis": "This looks like acne or folliculitis (inflamed hair follicles). Wash gently, avoid picking, shaving over it or tight clothing, and use non-comedogenic products; warm compresses can help folliculitis. See a doctor if it is painful, spreading, scarring, or keeps coming back.",
    "Herpes (Cold Sores / Shingles)": "This looks like a herpes-virus rash: cold sores (usually around the lips) or shingles (a painful band of blisters on one side of the body). See a doctor soon - antiviral medicine works best when started early, especially for shingles. Seek urgent care if it is near the eye. Keep blisters covered and avoid contact with pregnant women and newborns.",
    "Other Skin Condition": "This doesn't closely match the common conditions this tool recognises. Please have it checked by a doctor or dermatologist, especially if it is changing, painful, bleeding, or spreading.",
    "Likely Normal / Healthy Skin": "No obvious concerning features detected. Continue routine skin care and monitor for changes.",
}

# Below this top-1 probability the result is presented as uncertain.
LOW_CONFIDENCE = 0.35
MAX_IMAGE_PIXELS = 20_000_000


class ImageQualityError(ValueError):
    """The image is unsuitable for assessment."""


class ImageModelUnavailable(RuntimeError):
    """The trained classifier is unavailable; never substitute a diagnosis heuristic."""

_WORK_SIZE = 160  # heuristic analysis resolution

# --- trained CNN (ONNX) ----------------------------------------------------------
_cnn = None          # onnxruntime.InferenceSession
_cnn_cfg: dict = {}
_cnn_checked = False
_cnn_lock = threading.Lock()


def _try_load_cnn():
    """Load models/image_model/skin_cnn.onnx (+ config.json) with onnxruntime.
    Returns the session, or None if the trained model is unavailable."""
    global _cnn, _cnn_cfg, _cnn_checked
    if _cnn_checked:
        return _cnn
    _cnn_checked = True

    model_dir = settings.MODELS_DIR / "image_model"
    model_file, cfg_file = model_dir / "skin_cnn.onnx", model_dir / "config.json"
    if not (model_file.exists() and cfg_file.exists()):
        log.warning("No trained skin CNN at %s.", model_file)
        return None
    try:
        import onnxruntime as ort

        _cnn_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.add_session_config_entry("session.disable_prepacking", "1")
        _cnn = ort.InferenceSession(str(model_file), sess_options=options, providers=["CPUExecutionProvider"])
    except Exception:
        log.exception("Failed to load the skin CNN.")
        _cnn = None
    return _cnn


def _open_image(image_bytes: bytes) -> Image.Image:
    """Decode and apply the EXIF orientation phones store photos with."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        if img.format not in {"JPEG", "PNG", "WEBP"}:
            raise ImageQualityError("Please upload a JPEG, PNG or WEBP image.")
        if img.width * img.height > MAX_IMAGE_PIXELS or min(img.size) < 64:
            raise ImageQualityError("Use an image between 64 pixels per side and 20 megapixels.")
        return ImageOps.exif_transpose(img).convert("RGB")


# --- feature extraction --------------------------------------------------------
def _extract_features(image_bytes: bytes) -> dict:
    img = _open_image(image_bytes).resize((_WORK_SIZE, _WORK_SIZE))
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    hsv = np.asarray(img.convert("HSV"), dtype=np.float32) / 255.0
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b

    mean_v = float(v.mean())
    mean_s = float(s.mean())

    # Erythema / redness: how much red dominates green+blue (inflammation proxy).
    redness = float(np.clip((r - (g + b) / 2).mean() * 2.0, 0.0, 1.0))

    darkness = float(1.0 - mean_v)
    heterogeneity = float(np.clip(gray.std() * 2.0, 0.0, 1.0))

    # Texture / scaliness via gradient magnitude.
    gy, gx = np.gradient(gray)
    grad = np.hypot(gx, gy)
    edge_energy = float(np.clip(grad.mean() * 4.0, 0.0, 1.0))
    # Spottiness: fraction of clearly-stronger-gradient pixels (small bumps / spots).
    strong = grad > (grad.mean() + 1.5 * grad.std())
    spottiness = float(np.clip(strong.mean() * 2.0, 0.0, 1.0))

    # Brown/orange, moderately-saturated, darker regions (fungal patch proxy).
    hue = h * 255.0  # PIL hue is 0-255
    brownish = float(np.clip(((hue > 10) & (hue < 40) & (s > 0.25) & (v < 0.7)).mean() * 2.5, 0.0, 1.0))

    # Skin-likeliness: skin typically has R >= G >= B and mid brightness.
    skin_mask = (r >= g) & (g >= b) & (r > 0.2) & (v > 0.15) & (v < 0.98)
    skin_fraction = float(skin_mask.mean())

    glare = float((v > 0.96).mean())

    return {
        "mean_v": mean_v,
        "mean_s": mean_s,
        "redness": redness,
        "darkness": darkness,
        "heterogeneity": heterogeneity,
        "edge_energy": edge_energy,
        "spottiness": spottiness,
        "brownish": brownish,
        "skin_fraction": skin_fraction,
        "glare": glare,
    }


def _heuristic_scores(f: dict) -> np.ndarray:
    """Transparent, hand-tuned affinity of each class to the extracted
    features. Order matches CLASSES."""
    redness, tex, spot = f["redness"], f["edge_energy"], f["spottiness"]
    dark, brown, het, v = f["darkness"], f["brownish"], f["heterogeneity"], f["mean_v"]

    eczema = 1.7 * redness + 0.3 * tex - 0.3 * spot           # red & inflamed, not very spotty
    psoriasis = 1.0 * redness + 1.8 * tex + 0.6 * het         # red, scaly, textured plaques
    fungal = 2.0 * brown + 0.9 * dark + 0.3 * tex             # brown/darker ring-like patches
    acne = 0.7 * redness + 1.8 * spot                         # discrete spots / bumps
    normal = (1.2 * (1 - redness) + 0.9 * (1 - tex) + 0.5 * (1 - het)
              - 1.2 * redness - 1.0 * brown - 0.6 * spot)   # inflammation/spots push away from "healthy"
    return np.array([eczema, psoriasis, fungal, acne, normal], dtype=np.float64)


def _softmax(x: np.ndarray, temp: float = 0.6) -> np.ndarray:
    z = (x - x.max()) / temp
    e = np.exp(z)
    return e / e.sum()


def _quality_warning(f: dict) -> Optional[str]:
    if f["skin_fraction"] < 0.25:
        return ("This doesn't look like a clear close-up photo of skin, so the assessment "
                "may be unreliable. Try a well-lit, centered close-up of the affected area.")
    if f["mean_v"] < 0.12:
        return "The image looks very dark. Retake it in better lighting for a more reliable result."
    if f["glare"] > 0.35 or f["mean_v"] > 0.96:
        return "The image looks overexposed. Reduce glare/brightness and retake for a more reliable result."
    if f["edge_energy"] < 0.03:
        return "The image looks blurry or low-detail. A sharper, closer photo gives a more reliable result."
    return None


def _top3(probs: np.ndarray, labels: List[str]) -> List[dict]:
    order = np.argsort(probs)[::-1][:3]
    return [{"label": labels[i], "confidence": round(float(probs[i]) * 100, 2)} for i in order]


def _classify_heuristic(image_bytes: bytes) -> dict:
    f = _extract_features(image_bytes)
    probs = _softmax(_heuristic_scores(f))
    warning = _quality_warning(f)

    # On a poor-quality image, pull confidence toward uniform so we don't
    # report a confident answer we can't stand behind.
    if warning:
        uniform = np.ones_like(probs) / len(probs)
        probs = 0.5 * probs + 0.5 * uniform
        probs /= probs.sum()

    predictions = _top3(probs, CLASSES)
    top = predictions[0]
    return {
        "predicted_class": top["label"],
        "confidence": top["confidence"],
        "predictions": predictions,
        "recommendation": RECOMMENDATIONS.get(top["label"], "See a dermatologist for evaluation."),
        "quality_warning": warning,
        "is_placeholder_model": True,
    }


def _cnn_input(img: Image.Image) -> np.ndarray:
    """Same preprocessing as evaluation in scripts/train_image_model.py:
    resize shorter side -> center crop -> ImageNet normalisation, NCHW."""
    cfg = _cnn_cfg
    size, resize = cfg["input_size"], cfg["resize"]
    # Rounding mirrors torchvision.transforms.Resize(int) / CenterCrop exactly.
    w, h = img.size
    if w <= h:
        new_w, new_h = resize, int(resize * h / w)
    else:
        new_w, new_h = int(resize * w / h), resize
    img = img.resize((new_w, new_h), Image.BILINEAR)
    left, top = int(round((new_w - size) / 2.0)), int(round((new_h - size) / 2.0))
    img = img.crop((left, top, left + size, top + size))
    arr = (np.asarray(img, dtype=np.float32) / 255.0 - np.array(cfg["mean"], dtype=np.float32)) \
        / np.array(cfg["std"], dtype=np.float32)
    return arr.transpose(2, 0, 1)[None, ...]


def _classify_with_cnn(cnn, image_bytes: bytes) -> dict:
    x = _cnn_input(_open_image(image_bytes))
    # Preserve the two-view average while limiting peak inference memory.
    original = cnn.run(None, {"image": np.ascontiguousarray(x)})[0][0]
    mirrored = cnn.run(None, {"image": np.ascontiguousarray(x[..., ::-1])})[0][0]
    logits = (original + mirrored) / 2
    z = logits / _cnn_cfg.get("temperature", 1.0)
    probs = np.exp(z - z.max())
    probs /= probs.sum()

    predictions = _top3(probs, _cnn_cfg["classes"])
    top = predictions[0]
    warning = _quality_warning(_extract_features(image_bytes))
    if warning is None and top["confidence"] / 100 < LOW_CONFIDENCE:
        warning = ("The model isn't confident about this photo - several conditions look similar. "
                   "Treat the suggestions below as possibilities only, and consider a clearer close-up.")
    return {
        "predicted_class": top["label"],
        "confidence": top["confidence"],
        "predictions": predictions,
        "recommendation": RECOMMENDATIONS.get(top["label"], "See a dermatologist for professional evaluation."),
        "quality_warning": warning,
        "is_placeholder_model": False,
    }


def classify_image(image_bytes: bytes) -> dict:
    """Reject unsuitable inputs and fail closed when the trained CNN is unavailable."""
    warning = _quality_warning(_extract_features(image_bytes))
    if warning:
        raise ImageQualityError(warning)
    with _cnn_lock:
        cnn = _try_load_cnn()
        if cnn is None:
            raise ImageModelUnavailable("The trained skin model is unavailable.")
        try:
            result = _classify_with_cnn(cnn, image_bytes)
        except Exception as exc:
            log.exception("Skin CNN inference failed.")
            raise ImageModelUnavailable("The skin model could not complete the assessment.") from exc
    if result["confidence"] / 100 < LOW_CONFIDENCE:
        raise ImageQualityError("The model is too uncertain to provide a reliable result. A clinician can assess the image.")
    return result

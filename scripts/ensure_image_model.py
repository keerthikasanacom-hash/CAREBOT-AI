"""Materialize the pinned public Git LFS model if the deploy clone has a pointer."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

MODEL = Path(__file__).resolve().parent.parent / "models/image_model/skin_cnn.onnx"
EXPECTED = "da52cbe555a2ca0fbfce004d3933dec4fc6c047d40509a32346a95a69167867f"
SIZE = 111389668
URL = "https://media.githubusercontent.com/media/dharmendra3110/CareBot-AI/dcfaad3ed808c56aa7625de3974c5106827c2bfe/models/image_model/skin_cnn.onnx"


def valid(path):
    if not path.exists() or path.stat().st_size != SIZE:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == EXPECTED


if not valid(MODEL):
    temp = MODEL.with_suffix(".download")
    with urlopen(URL, timeout=120) as source, temp.open("wb") as target:
        remaining = SIZE
        while remaining:
            chunk = source.read(min(1024 * 1024, remaining))
            if not chunk:
                break
            target.write(chunk)
            remaining -= len(chunk)
        if source.read(1):
            raise RuntimeError("Model download exceeded expected size")
    if not valid(temp):
        raise RuntimeError("The downloaded model does not match the pinned artifact")
    temp.replace(MODEL)
print("Verified skin CNN artifact")

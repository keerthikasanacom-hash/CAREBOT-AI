"""Image-Based Disease Detection endpoint (Module 3)."""
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app import models
from app.core.security import get_current_user
from app.schemas.schemas import ImageDetectResponse
from app.services import image_service

router = APIRouter(tags=["Image Detection"])

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/jpg", "image/webp"}


@router.post("/image-detect", response_model=ImageDetectResponse)
async def image_detect(
    file: UploadFile = File(...),
    current_user: models.User = Depends(get_current_user),
):
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail="Please upload a JPEG, PNG, or WEBP image.")

    image_bytes = await file.read(10 * 1024 * 1024 + 1)
    if len(image_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image too large (max 10MB).")

    try:
        result = await run_in_threadpool(image_service.classify_image, image_bytes)
    except image_service.ImageQualityError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except image_service.ImageModelUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception:
        raise HTTPException(status_code=400, detail="Could not process this image file.")

    # The image is processed transiently; no original photo or image result
    # is stored. Historical uploads are not deleted by this change.

    is_placeholder = result.get("is_placeholder_model", True)
    note = (
        "Image classification is running on a transparent feature-based heuristic in this "
        "build — not a medically validated model. It highlights visual features (redness, "
        "texture, pigmentation) but cannot diagnose. Always see a dermatologist to confirm."
        if is_placeholder
        else "Prediction from a CNN trained on dermatologist-labeled smartphone photos (SCIN dataset). "
        "It recognises a limited set of common skin conditions and can be wrong — it is not a "
        "diagnosis. See a doctor or dermatologist to confirm, and seek care promptly for any "
        "spot that is changing, bleeding, or painful."
    )

    return ImageDetectResponse(
        predicted_class=result["predicted_class"],
        confidence=result["confidence"],
        predictions=result.get("predictions", []),
        recommendation=result["recommendation"],
        quality_warning=result.get("quality_warning"),
        is_placeholder_model=is_placeholder,
        note=note,
    )

"""Hospital Locator endpoints (Module 6) - real facilities from OpenStreetMap."""
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException

from app import models
from app.core.security import get_current_user
from app.schemas.schemas import HospitalSearchResponse
from app.services import hospital_service, ml_service
from app.services.hospital_service import HospitalLookupError

router = APIRouter(tags=["Hospital Locator"])


def _search(city, lat, lon, specialty=None, emergency=False) -> HospitalSearchResponse:
    try:
        lat0, lon0, label = hospital_service.resolve_location(city, lat, lon)
        hospitals = hospital_service.find_hospitals(lat0, lon0, specialty=specialty, emergency=emergency)
    except HospitalLookupError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))
    return HospitalSearchResponse(location=label, specialty=specialty, emergency=emergency, hospitals=hospitals)


@router.get("/hospitals", response_model=HospitalSearchResponse)
def get_hospitals(
    city: Optional[str] = None,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    current_user: models.User = Depends(get_current_user),
):
    """Real hospitals and clinics near a city/area or near coordinates
    (pass `lat` + `lon`, e.g. from the browser's location)."""
    return _search(city, lat, lon)


@router.get("/hospitals/for-disease", response_model=HospitalSearchResponse)
def get_hospitals_for_disease(
    disease: str,
    city: Optional[str] = None,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    emergency: bool = False,
    current_user: models.User = Depends(get_current_user),
):
    """Real hospitals ranked for the specialty a predicted condition needs
    (e.g. Acute Sinusitis -> ENT). High-severity conditions - or
    `emergency=true`, sent when the overall risk is High because a *runner-up*
    condition is an emergency - return hospitals with an emergency department first."""
    info = ml_service.get_disease_info(disease)
    specialty = info.get("specialty", "General Medicine")
    emergency = emergency or info.get("severity") == "High" or "Emergency" in specialty
    return _search(city, lat, lon, specialty=specialty, emergency=emergency)

"""Pydantic request/response schemas for all API endpoints."""
from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, EmailStr, Field


# ---------------------------------------------------------------------------
# Auth / Users
# ---------------------------------------------------------------------------
class UserCreate(BaseModel):
    full_name: str = Field(..., min_length=1, max_length=120)
    email: EmailStr
    password: str = Field(..., min_length=6)


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    id: int
    full_name: str
    email: EmailStr
    created_at: datetime

    class Config:
        from_attributes = True


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


# ---------------------------------------------------------------------------
# Disease Prediction
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    symptoms: List[str] = Field(..., min_length=1, max_length=277, description="List of symptom identifiers")
    age: Optional[int] = Field(None, ge=0, le=120, description="Age in years (optional, improves accuracy)")
    sex: Optional[Literal["male", "female"]] = Field(None, description="Biological sex (optional)")


class DiseasePrediction(BaseModel):
    disease: str
    confidence: float


class ConditionDetail(BaseModel):
    """Structured guidance for one predicted condition (datasets/disease_info.json)."""
    disease: str
    confidence: float
    description: str
    typical_course: Optional[str] = None
    # emergency = call now, urgent = see a doctor today,
    # soon = within a few days, self_care = usually manageable at home
    urgency: Literal["emergency", "urgent", "soon", "self_care"] = "soon"
    do_now: List[str] = []
    home_remedies: List[str] = []
    avoid: List[str] = []
    see_doctor_if: List[str] = []
    emergency_signs: List[str] = []
    specialty: str = "General Medicine"
    severity: str = "Medium"


class PredictResponse(BaseModel):
    predictions: List[DiseasePrediction]
    top_prediction: str
    risk_level: str
    description: str
    precautions: List[str]
    home_remedies: List[str] = []
    recommended_specialty: str = "General Medicine"
    # Full guidance for each of the top predictions, in the same order.
    condition_details: List[ConditionDetail] = []
    # Set when the reported symptoms are unusual for all top conditions
    # (the illness may be outside what CareBot knows).
    fit_warning: Optional[str] = None
    disclaimer: str = (
        "This is an AI-generated preliminary assessment, not a medical diagnosis. "
        "Please consult a licensed healthcare professional for accurate diagnosis and treatment."
    )


# ---------------------------------------------------------------------------
# Chatbot
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: Optional[str] = Field(None, min_length=1, max_length=64)


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    extracted_symptoms: List[str] = []       # symptoms confirmed so far
    ruled_out_symptoms: List[str] = []       # symptoms the user said they don't have
    follow_up_question: Optional[str] = None
    quick_replies: List[str] = []            # e.g. ["Yes", "No", "Not sure", "Show results now"]
    questions_asked: int = 0
    max_questions: int = 8
    prediction: Optional[PredictResponse] = None


# ---------------------------------------------------------------------------
# Image Detection
# ---------------------------------------------------------------------------
class ImagePrediction(BaseModel):
    label: str
    confidence: float


class ImageDetectResponse(BaseModel):
    predicted_class: str
    confidence: float
    predictions: List[ImagePrediction] = []
    recommendation: str
    quality_warning: Optional[str] = None
    is_placeholder_model: bool = True
    note: str = (
        "Image classification is running on a transparent feature-based heuristic in this "
        "build — not a medically validated model. Drop a trained CNN into models/image_model/ "
        "(see scripts/train_image_model.py) for real predictions."
    )


# ---------------------------------------------------------------------------
# History / Dashboard / Reports
# ---------------------------------------------------------------------------
class PredictionHistoryOut(BaseModel):
    id: int
    symptoms: List[str]
    top_prediction: str
    confidence: float
    all_predictions: List[DiseasePrediction]
    risk_level: str
    created_at: datetime

    class Config:
        from_attributes = True


class DashboardResponse(BaseModel):
    total_predictions: int
    disease_frequency: dict
    risk_breakdown: dict
    confidence_trend: List[dict]
    recent_predictions: List[PredictionHistoryOut]


class ReportOut(BaseModel):
    id: int
    title: str
    created_at: datetime

    class Config:
        from_attributes = True


class HospitalOut(BaseModel):
    """A real facility from OpenStreetMap. Optional fields are None when OSM
    has no data for them - never filled with placeholders."""
    name: str
    type: str  # "Hospital" or "Clinic"
    address: Optional[str] = None
    phone: Optional[str] = None
    website: Optional[str] = None
    emergency: Optional[bool] = None  # True = has an emergency department
    distance_km: float
    latitude: float
    longitude: float
    maps_link: str  # Google Maps directions to the exact coordinates
    osm_link: str
    department: Optional[str] = None  # set when it matches the needed specialty


class HospitalSearchResponse(BaseModel):
    location: str
    specialty: Optional[str] = None
    emergency: bool = False
    hospitals: List[HospitalOut]
    attribution: str = "Hospital data © OpenStreetMap contributors (ODbL)"

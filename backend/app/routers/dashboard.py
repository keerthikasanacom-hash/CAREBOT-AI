"""User dashboard analytics endpoint (Module 5)."""
import json
from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from app import models
from app.core.security import get_current_user
from app.database import get_db
from app.schemas.schemas import DashboardResponse, PredictionHistoryOut

router = APIRouter(tags=["Dashboard"])


@router.get("/dashboard", response_model=DashboardResponse)
def get_dashboard(
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user),
):
    history = db.query(models.PredictionHistory).filter(models.PredictionHistory.user_id == current_user.id)
    records = (
        history
        .order_by(models.PredictionHistory.created_at.desc())
        .limit(30)
        .all()
    )

    total = history.count()
    disease_frequency = dict(history.with_entities(models.PredictionHistory.top_prediction, func.count()).group_by(models.PredictionHistory.top_prediction).all())
    risk_breakdown = dict(history.with_entities(models.PredictionHistory.risk_level, func.count()).group_by(models.PredictionHistory.risk_level).all())
    confidence_trend = [
        {"date": r.created_at.isoformat(), "confidence": r.confidence, "disease": r.top_prediction}
        for r in reversed(records[:30])
    ]

    recent = []
    for r in records[:10]:
        recent.append(PredictionHistoryOut(
            id=r.id,
            symptoms=json.loads(r.symptoms),
            top_prediction=r.top_prediction,
            confidence=r.confidence,
            all_predictions=json.loads(r.all_predictions),
            risk_level=r.risk_level,
            created_at=r.created_at,
        ))

    return DashboardResponse(
        total_predictions=total,
        disease_frequency=dict(disease_frequency),
        risk_breakdown=dict(risk_breakdown),
        confidence_trend=confidence_trend,
        recent_predictions=recent,
    )

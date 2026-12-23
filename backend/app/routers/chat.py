"""AI Healthcare Chatbot endpoint (Module 2)."""
import json
import uuid

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app import models
from app.core.security import get_current_user
from app.database import get_db
from app.schemas.schemas import ChatRequest, ChatResponse, PredictResponse
from app.services import chatbot_service, inquiry_service

router = APIRouter(tags=["AI Chatbot"])


@router.post("/chat", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user),
):
    session_id = payload.session_id or str(uuid.uuid4())
    session = (
        db.query(models.ChatSession)
        .filter(models.ChatSession.user_id == current_user.id, models.ChatSession.session_id == session_id)
        .first()
    )
    if session is None:
        session = models.ChatSession(user_id=current_user.id, session_id=session_id, state="{}")
        db.add(session)

    result = chatbot_service.handle_message(payload.message, json.loads(session.state or "{}"))
    state = result["state"]

    db.add(models.ChatHistory(user_id=current_user.id, session_id=session_id, role="user",
                              message=payload.message))
    db.add(models.ChatHistory(user_id=current_user.id, session_id=session_id, role="assistant",
                              message=result["reply"]))

    prediction = result["prediction"]
    prediction_response = None
    if prediction:
        prediction_response = PredictResponse(
            predictions=prediction["predictions"],
            top_prediction=prediction["top_prediction"],
            risk_level=prediction["risk_level"],
            description=prediction["description"],
            precautions=prediction["precautions"],
            home_remedies=prediction.get("home_remedies", []),
            recommended_specialty=prediction.get("specialty", "General Medicine"),
            condition_details=prediction.get("condition_details", []),
            fit_warning=prediction.get("fit_warning"),
        )
        fields = dict(
            symptoms=json.dumps(state["positives"]),
            top_prediction=prediction["top_prediction"],
            confidence=prediction["predictions"][0]["confidence"],
            all_predictions=json.dumps(prediction["predictions"]),
            risk_level=prediction["risk_level"],
        )
        # One history entry per conversation: update it if the user adds
        # symptoms after the result, instead of adding duplicates.
        record = db.get(models.PredictionHistory, session.prediction_id) if session.prediction_id else None
        if record is not None and record.user_id == current_user.id:
            for k, v in fields.items():
                setattr(record, k, v)
        else:
            record = models.PredictionHistory(user_id=current_user.id, **fields)
            db.add(record)
            db.flush()
            session.prediction_id = record.id
    if not state.get("positives") and not state.get("negatives"):
        session.prediction_id = None  # conversation was reset

    session.state = json.dumps(state)
    db.commit()

    return ChatResponse(
        session_id=session_id,
        reply=result["reply"],
        extracted_symptoms=state.get("positives", []),
        ruled_out_symptoms=state.get("negatives", []),
        follow_up_question=result["follow_up_question"],
        quick_replies=result["quick_replies"],
        questions_asked=state.get("n_questions", 0),
        max_questions=inquiry_service.MAX_QUESTIONS,
        prediction=prediction_response,
    )

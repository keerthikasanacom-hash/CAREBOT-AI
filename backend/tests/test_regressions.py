"""Regression tests for assessment safety and authentication (synthetic data only)."""
import io
import unittest
from unittest.mock import patch

from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from fastapi import HTTPException
from app.database import Base
from app.routers.auth import register
from app.schemas.schemas import UserCreate
from app.core.config import resolve_secret_key
from app.services import chatbot_service, image_service, ml_service


class AssessmentTests(unittest.TestCase):
    def test_unknown_symptom_does_not_imply_low_risk(self):
        result = ml_service.assess_disease(["unrecognized_test_input"])
        self.assertEqual(result["risk_level"], "Unknown")
        self.assertEqual(result["predictions"], [])

    def test_red_flag_defers_prediction(self):
        result = ml_service.assess_disease(["pain_chest"])
        self.assertEqual(result["risk_level"], "High")
        self.assertEqual(result["predictions"], [])

    def test_model_still_predicts_for_nonflag_features(self):
        result = ml_service.assess_disease(["fever", "cough"])
        self.assertEqual(len(result["predictions"]), 3)

    def test_chatbot_correction(self):
        first = chatbot_service.handle_message("I have cough and fever")
        corrected = chatbot_service.handle_message("Actually I do not have cough", first["state"])
        self.assertNotIn("cough", corrected["state"]["positives"])
        self.assertIn("cough", corrected["state"]["negatives"])
        self.assertIn("fever", corrected["state"]["positives"])

    def test_chatbot_emergency_cannot_be_skipped(self):
        first = chatbot_service.handle_message("I have chest pain")
        self.assertTrue(first["state"]["emergency"])
        result = chatbot_service.handle_message("Show results now", first["state"])
        self.assertIsNone(result["prediction"])
        self.assertTrue(result["state"]["emergency"])

    def test_emergency_answer_to_follow_up(self):
        state = chatbot_service.new_state()
        state.update(positives=["cough"], pending="pain_chest")
        result = chatbot_service.handle_message("Yes", state)
        self.assertTrue(result["state"]["emergency"])
        self.assertIsNone(result["prediction"])

    def test_emergency_follow_up_is_contextual_and_new_check_works(self):
        first = chatbot_service.handle_message("I have chest pain")
        following = chatbot_service.handle_message("I have fever", first["state"])
        self.assertNotEqual(first["reply"], following["reply"])
        self.assertIn("fever", following["reply"].lower())
        self.assertIsNone(following["prediction"])
        self.assertTrue(following["state"]["emergency"])
        fresh = chatbot_service.handle_message("new check: fever", following["state"])
        self.assertFalse(fresh["state"]["emergency"])
        self.assertEqual(fresh["state"]["positives"], ["fever"])
        self.assertNotIn("pain_chest", fresh["state"]["positives"])

    def test_new_symptom_does_not_answer_unrelated_question(self):
        state = chatbot_service.new_state()
        state.update(positives=["cough"], pending="pain_chest")
        result = chatbot_service.handle_message("I have fever", state)
        self.assertIn("fever", result["state"]["positives"])
        self.assertNotIn("pain_chest", result["state"]["positives"])
        self.assertFalse(result["state"]["emergency"])

    def test_help_preserves_pending_question(self):
        state = chatbot_service.new_state()
        state.update(positives=["cough"], pending="pain_head")
        result = chatbot_service.handle_message("help", state)
        self.assertEqual(result["state"]["pending"], "pain_head")
        self.assertIn("symptom-checking assistant", result["reply"])

    def test_denied_emergency_phrase_not_flagged(self):
        self.assertFalse(chatbot_service.is_emergency("I do not have chest pain"))


class ImageTests(unittest.TestCase):
    def test_black_image_rejected_before_inference(self):
        buffer = io.BytesIO()
        Image.new("RGB", (224, 224), (0, 0, 0)).save(buffer, format="PNG")
        with patch.object(image_service, "_try_load_cnn") as load:
            with self.assertRaises(image_service.ImageQualityError):
                image_service.classify_image(buffer.getvalue())
            load.assert_not_called()

    def test_missing_model_does_not_use_heuristic(self):
        with patch.object(image_service, "_extract_features"), patch.object(image_service, "_quality_warning", return_value=None), patch.object(image_service, "_try_load_cnn", return_value=None), patch.object(image_service, "_classify_heuristic") as heuristic:
            with self.assertRaises(image_service.ImageModelUnavailable):
                image_service.classify_image(b"mock")
            heuristic.assert_not_called()

    def test_low_confidence_rejected(self):
        with patch.object(image_service, "_extract_features"), patch.object(image_service, "_quality_warning", return_value=None), patch.object(image_service, "_try_load_cnn", return_value=object()), patch.object(image_service, "_classify_with_cnn", return_value={"confidence": 20}):
            with self.assertRaises(image_service.ImageQualityError):
                image_service.classify_image(b"mock")


class SecurityTests(unittest.TestCase):
    def test_registration_accepts_valid_emails_from_different_domains(self):
        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        try:
            with Session(engine) as db:
                for domain in ("gmail.com", "outlook.com", "example.com"):
                    payload = UserCreate(full_name="Synthetic Test",
                                         email=f"carebot-regression@{domain}",
                                         password="test-password-only")
                    result = register(payload, db)
                    self.assertEqual(result.user.email, payload.email)
                with self.assertRaises(HTTPException) as duplicate:
                    register(payload, db)
                self.assertEqual(duplicate.exception.status_code, 400)
        finally:
            engine.dispose()

    def test_placeholder_rejected_in_production(self):
        for key in ("", "short", "dev-secret-key-change-me", "change-this-to-a-long-random-secret-in-production"):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                resolve_secret_key(key, "production")

    def test_temporary_keys_are_not_reused(self):
        with self.assertWarns(RuntimeWarning):
            first = resolve_secret_key("", "development")
        with self.assertWarns(RuntimeWarning):
            second = resolve_secret_key("", "development")
        self.assertNotEqual(first, second)


if __name__ == "__main__":
    unittest.main()

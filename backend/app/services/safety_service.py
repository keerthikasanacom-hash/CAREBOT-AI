"""Conservative demo screening, not a clinically validated triage algorithm."""

# Existing vocabulary equivalents of the chatbot's emergency keyword checks.
RED_FLAG_FEATURES = frozenset({
    "pain_chest", "chest_pain_at_rest", "shortness_of_breath",
    "loss_of_consciousness", "swelling_throat",
})

EMERGENCY_MESSAGE = (
    "These reported symptoms may require emergency care. "
    "Please contact your local emergency services or seek immediate medical assessment. "
    "Do not rely on CareBot to rule out an emergency."
)


def has_red_flag(features):
    return bool(RED_FLAG_FEATURES.intersection(features))

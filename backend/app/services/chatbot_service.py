"""
AI Healthcare Chatbot Module (Module 2).

Runs entirely offline (no external LLM):
  * extracts symptoms the user mentions - and ones they deny ("no fever") -
    with keyword/synonym matching over the DDXPlus feature set;
  * then asks short yes/no follow-up questions, each chosen to be the most
    informative given everything known so far (inquiry_service: expected
    information gain over the 61 conditions: DDXPlus + CareBot extension);
  * stops when one condition is clearly most likely, an emergency condition
    becomes likely, or after a few questions, and returns the top conditions
    with structured guidance.

Conversation state (symptoms confirmed/denied, questions asked, pending
question) is persisted per chat session by the router.
"""
import re
from typing import List, Optional, Tuple

from app.services import inquiry_service, ml_service

# Hand-authored everyday phrasings for the model's features (see
# models/symptoms_list.json), layered on top of automatic matching of each
# feature name with underscores read as spaces ("sore_throat" -> "sore throat").
# Phrases are normalized exactly like user text at import time, so apostrophes
# are fine to write naturally ("can't breathe").
SYNONYMS = {
    # General
    "fever": ["fever", "high temperature", "temperature", "running a fever", "feverish", "burning up"],
    "chills": ["chills", "shivering", "shivers", "feeling cold"],
    "fatigue": ["fatigue", "tired", "tiredness", "exhausted", "no energy", "low energy", "worn out"],
    "severe_fatigue": ["can't get out of bed", "extremely tired", "stuck in bed", "too tired to do anything"],
    "general_malaise": ["feel unwell", "feeling unwell", "feel off", "under the weather"],
    "muscle_pain": ["body ache", "body aches", "aches all over", "everything hurts", "muscle pain",
                    "muscle aches", "muscles hurt", "sore muscles"],
    "excessive_sweating": ["sweating a lot", "excessive sweating", "night sweats", "very sweaty", "sweating"],
    "decreased_appetite": ["loss of appetite", "no appetite", "not hungry", "don't feel like eating"],
    "unintentional_weight_loss": ["losing weight", "weight loss", "lost weight"],
    "weight_gain": ["gaining weight", "gained weight", "weight gain"],
    "pale_skin": ["pale", "pale skin", "look pale"],
    "swollen_lymph_nodes": ["swollen glands", "swollen lymph nodes", "lumps in my neck"],
    # Nose / throat / ears
    "runny_nose_or_congestion": ["runny nose", "blocked nose", "stuffy nose", "nasal congestion",
                                 "congestion", "congested", "sneezing", "nose is running"],
    "green_or_yellow_nasal_discharge": ["green mucus", "yellow mucus", "green snot", "yellow snot",
                                        "thick nasal discharge"],
    "loss_of_smell": ["loss of smell", "lost my sense of smell", "can't smell", "cannot smell"],
    "sore_throat": ["sore throat", "throat hurts", "throat pain", "scratchy throat"],
    "hoarse_voice": ["hoarse", "hoarse voice", "lost my voice", "raspy voice"],
    "difficulty_swallowing": ["difficulty swallowing", "hard to swallow", "trouble swallowing",
                              "can't swallow"],
    "itchy_nose_or_throat": ["itchy nose", "itchy throat"],
    "pain_ear": ["earache", "ear ache", "ear pain", "ear hurts"],
    # Chest / breathing
    "cough": ["cough", "coughing"],
    "coughing_fits": ["coughing fits", "coughing spells", "can't stop coughing", "violent cough"],
    "coloured_sputum": ["coughing up phlegm", "cough with mucus", "yellow phlegm", "green phlegm",
                        "colored sputum", "coloured sputum", "productive cough", "wet cough"],
    "coughing_blood": ["coughing up blood", "coughing blood", "blood when i cough"],
    "whooping_cough": ["whooping cough", "whoop"],
    "shortness_of_breath": ["shortness of breath", "short of breath", "can't breathe", "cannot breathe",
                            "trouble breathing", "difficulty breathing", "hard to breathe",
                            "breathless", "out of breath", "struggling to breathe"],
    "breathless_on_minimal_effort": ["out of breath walking", "breathless on stairs",
                                     "out of breath with little effort"],
    "waking_up_breathless": ["wake up breathless", "wake up gasping", "waking up short of breath"],
    "wheezing": ["wheezing", "wheeze", "wheezy"],
    "high_pitched_breathing": ["high pitched breathing", "stridor", "noisy breathing"],
    "pain_chest": ["chest pain", "chest hurts", "pain in my chest", "chest tightness", "tight chest",
                   "chest pressure", "chest feels tight", "chest discomfort"],
    "pain_worse_on_deep_breath": ["hurts to breathe", "pain when breathing", "hurts when i breathe",
                                  "pain when i breathe in", "pain on deep breath"],
    "palpitations": ["palpitations", "heart racing", "racing heart", "heart pounding", "fast heartbeat",
                     "heart is beating fast"],
    "irregular_heartbeat": ["irregular heartbeat", "heart skipping", "skipped beats", "heart flutter"],
    "symptoms_worse_lying_down": ["worse when lying down", "worse lying flat", "can't lie flat"],
    # Pain elsewhere
    "pain_head": ["headache", "head hurts", "head pain", "migraine", "my head hurts"],
    "pain_face_or_sinus": ["facial pain", "face hurts", "sinus pain", "sinus pressure"],
    "pain_abdomen": ["stomach ache", "stomach pain", "stomach hurts", "abdominal pain", "belly pain",
                     "belly hurts", "tummy ache", "tummy hurts", "stomach cramps"],
    "pain_back": ["back pain", "back hurts"],
    "pain_neck": ["neck pain", "neck hurts"],
    "pain_arm_or_shoulder": ["arm pain", "arm hurts", "shoulder pain"],
    "pain_leg_or_foot": ["leg pain", "leg hurts", "calf pain", "foot pain"],
    "pain_groin_or_pelvis": ["groin pain", "pelvic pain"],
    "pain_radiates_to_arm_or_shoulder": ["pain spreads to my arm", "pain going down my arm",
                                         "radiating to my arm", "pain in my left arm", "down my arm",
                                         "down my left arm", "into my arm", "into my left arm",
                                         "left arm pain", "spreads to my arm", "spreads to my left arm",
                                         "spreading to my arm", "spreading to my left arm", "goes to my arm",
                                         "goes to my left arm", "radiates to my arm", "radiates to my left arm",
                                         "to my shoulder"],
    "pain_radiates_to_mouth_or_jaw": ["pain spreads to my jaw", "radiating to my jaw", "jaw pain",
                                      "spreads to my jaw", "goes to my jaw", "radiates to my jaw"],
    "pain_radiates_to_back": ["pain goes through to my back", "radiating to my back", "spreads to my back",
                              "goes through to my back", "radiates to my back"],
    "severe_pain": ["severe pain", "excruciating", "unbearable pain", "worst pain"],
    "sudden_onset_pain": ["sudden pain", "came on suddenly", "started suddenly"],
    "stiff_neck": ["stiff neck", "can't turn my head"],
    # Digestive
    "nausea": ["nausea", "nauseous", "feel sick", "queasy"],
    "vomiting": ["vomiting", "throwing up", "threw up", "puking", "vomit"],
    "vomiting_blood": ["vomiting blood", "throwing up blood"],
    "diarrhea": ["diarrhea", "diarrhoea", "loose stools", "watery stool"],
    "bloating": ["bloating", "bloated"],
    "heartburn": ["heartburn", "acid reflux", "acid in my throat", "sour taste"],
    "black_stools": ["black stools", "black poop", "tarry stool"],
    "blood_in_stool": ["blood in my stool", "blood in stool", "bloody stool"],
    "pale_stools_dark_urine": ["dark urine", "pale stools"],
    # Neuro / general
    "dizziness": ["dizzy", "dizziness", "lightheaded", "light headed"],
    "feeling_faint": ["feel faint", "about to faint", "nearly fainted"],
    "loss_of_consciousness": ["fainted", "passed out", "blacked out", "lost consciousness"],
    "confusion": ["confused", "confusion", "disoriented"],
    "double_vision": ["double vision", "seeing double"],
    "drooping_eyelids": ["droopy eyelid", "drooping eyelid", "eyelids drooping"],
    "difficulty_speaking": ["slurred speech", "trouble speaking", "difficulty speaking"],
    "weakness_in_arms_or_legs": ["weak legs", "weak arms", "weakness in my legs", "weakness in my arms",
                                 "muscle weakness"],
    "numbness_or_tingling": ["numbness", "numb", "tingling", "pins and needles"],
    "muscle_spasms": ["muscle spasms", "spasms", "twitching"],
    "seizure": ["seizure", "convulsion", "had a fit"],
    # Skin / eyes / swelling
    "skin_rash_or_lesion": ["rash", "skin rash", "red spots", "hives", "blotches", "skin lesion"],
    "itchy_rash": ["itchy rash", "hives", "itchy skin"],
    "swelling": ["swelling", "swollen"],
    "swelling_legs_or_feet": ["swollen legs", "swollen ankles", "swollen feet", "legs are swollen"],
    "swelling_face": ["swollen face", "face is swollen", "face swelling"],
    "swelling_mouth_or_lips": ["swollen lips", "lips are swollen", "swollen tongue"],
    "swelling_throat": ["throat swelling", "throat is closing", "throat closing", "throat feels tight",
                        "tight throat", "throat is tight"],
    "red_eyes": ["red eyes", "pink eye", "bloodshot eyes"],
    "itchy_eyes": ["itchy eyes"],
    "watery_eyes": ["watery eyes", "teary eyes", "eyes watering"],
    "mouth_ulcers": ["mouth ulcers", "mouth sores", "ulcers in my mouth"],
    "unusual_bleeding_or_bruising": ["bruising easily", "unusual bruising", "unusual bleeding"],
    # Feelings
    "anxiety": ["anxious", "anxiety", "nervous", "panicky", "panicking"],
    "fear_of_dying": ["feel like i'm dying", "feel like i am dying", "sense of doom", "going to die"],
    "choking_sensation": ["choking", "suffocating"],
    "feeling_detached": ["feel detached", "feel unreal", "out of body"],
    # Common risk factors people mention in passing
    "smoker": ["i smoke", "smoker", "smoking"],
    "recent_travel_abroad": ["travelled abroad", "traveled abroad", "back from a trip abroad",
                             "came back from abroad"],
    "pregnant": ["pregnant"],
    "history_of_asthma": ["i have asthma", "asthmatic"],
    "high_blood_pressure": ["high blood pressure", "hypertension"],
    "allergen_exposure": ["ate something i'm allergic to", "eating something i'm allergic to",
                          "something i'm allergic to", "exposed to an allergen", "allergic reaction"],
    # --- CareBot extension conditions (dengue, malaria, typhoid, UTI, migraine, ...) ---
    "high_fever": ["high fever", "very high fever", "fever of 39", "fever of 40", "fever of 102", "fever of 103",
                   "fever of 104", "temperature of 39", "temperature of 40", "104 fever", "103 fever"],
    "fever_comes_and_goes": ["fever comes and goes", "fever on and off", "fever keeps coming back",
                             "fever every other day", "fever in cycles", "shivering then sweating"],
    "fever_over_a_week": ["fever for a week", "fever for over a week", "fever for more than a week",
                          "fever for 7 days", "fever for 8 days", "fever for 10 days", "fever for two weeks",
                          "fever for 2 weeks", "fever won't go away", "fever for many days"],
    "pain_behind_the_eyes": ["pain behind my eyes", "pain behind the eyes", "behind my eyes hurts",
                             "behind the eyes", "eyes hurt when i move them"],
    "joint_pain": ["joint pain", "joints hurt", "joints ache", "aching joints", "painful joints", "joint ache",
                   "knee pain", "knees hurt", "wrist pain", "ankle pain", "pain in my joints", "bone pain",
                   "bones hurt", "breakbone"],
    "joint_swelling": ["swollen joints", "joint swelling", "swollen knee", "swollen wrist", "swollen ankle",
                       "joints are swollen"],
    "bleeding_gums_or_nose": ["bleeding gums", "gums bleeding", "gums are bleeding", "nosebleed",
                              "nose bleed", "nose bleeding", "bleeding from my nose", "bleeding nose"],
    "constipation": ["constipated", "constipation", "can't poop", "haven't pooped", "no bowel movement"],
    "dehydration_signs": ["dehydrated", "dehydration", "very dry mouth", "not peeing much", "barely peeing",
                          "hardly urinating", "not urinating"],
    "yellow_skin_or_eyes": ["yellow eyes", "yellow skin", "jaundice", "jaundiced", "eyes are yellow",
                            "skin is yellow", "turned yellow", "yellowish"],
    "burning_urination": ["burning when i pee", "burning when i urinate", "burns when i pee",
                          "burns when i urinate", "painful urination", "pain when urinating", "pain when i pee",
                          "stings when i pee", "burning urine", "burning pee", "burning sensation when urinating",
                          "hurts to pee"],
    "frequent_urination": ["peeing a lot", "urinating a lot", "pee a lot", "frequent urination",
                           "need to pee often", "peeing often", "urinating often", "keep needing to pee",
                           "going to the toilet a lot", "peeing at night", "pee frequently"],
    "urgent_urination": ["urgent need to pee", "sudden urge to pee", "can't hold my pee", "urgency to urinate",
                         "urge to urinate", "urge to pee"],
    "cloudy_or_smelly_urine": ["cloudy urine", "smelly urine", "urine smells", "pee smells", "cloudy pee",
                               "foul smelling urine", "strong smelling urine"],
    "blood_in_urine": ["blood in my urine", "blood in urine", "blood in my pee", "red urine", "pink urine",
                       "bloody urine"],
    "excessive_thirst": ["very thirsty", "always thirsty", "thirsty all the time", "extreme thirst",
                         "excessive thirst", "constantly thirsty", "drinking a lot of water"],
    "blurred_vision": ["blurred vision", "blurry vision", "vision is blurry", "can't see clearly",
                       "vision blurry", "eyesight is blurry"],
    "slow_healing_wounds": ["cuts heal slowly", "wounds not healing", "sores not healing", "slow healing",
                            "wound won't heal", "cuts won't heal"],
    "headache_one_side": ["one side of my head", "one sided headache", "headache on one side",
                          "left side of my head", "right side of my head", "half of my head"],
    "sensitivity_to_light": ["light hurts my eyes", "sensitive to light", "sensitivity to light",
                             "bright light bothers me", "light bothers me", "can't stand light", "photophobia"],
    "sensitivity_to_sound": ["sensitive to sound", "sensitive to noise", "noise bothers me",
                             "sound bothers me", "can't stand noise", "sounds are too loud"],
    "visual_aura": ["aura", "flashing lights", "zigzag lines", "zig zag lines", "seeing spots",
                    "blind spot", "wavy lines"],
    "blister_rash": ["blisters", "blister rash", "itchy blisters", "fluid filled spots", "spots with fluid",
                     "chickenpox", "chicken pox", "water blisters"],
    "rash_spreads_from_face_down": ["rash started on my face", "rash spread from my face",
                                    "rash spreading down my body", "rash started behind my ears"],
    "white_spots_inside_cheeks": ["white spots in my mouth", "white spots inside my cheeks",
                                  "white spots on my cheeks inside"],
    "lives_in_malaria_dengue_area": ["dengue area", "malaria area", "there is dengue", "dengue outbreak",
                                     "dengue going around", "malaria going around", "live in india",
                                     "live in africa", "tropical country"],
    "recent_mosquito_bites": ["mosquito bites", "bitten by mosquitoes", "lots of mosquitoes",
                              "mosquito bite", "bitten by a mosquito"],
    "unsafe_water_or_street_food": ["street food", "unclean water", "dirty water",
                                    "untreated water", "contaminated water", "roadside food"],
    "possibly_spoiled_food": ["food poisoning", "bad food", "spoiled food", "undercooked", "stale food",
                              "ate something bad", "something i ate", "everyone who ate"],
    "contact_with_chickenpox_or_measles": ["contact with chickenpox", "someone with chickenpox",
                                           "someone with measles", "chickenpox at school", "measles at school"],
    "family_history_of_diabetes": ["diabetes runs in my family", "family history of diabetes",
                                   "mother has diabetes", "father has diabetes", "parents have diabetes"],
}

GREETINGS = ["hi", "hello", "hey", "good morning", "good evening", "good afternoon"]
THANKS = ["thanks", "thank you", "appreciate it", "cheers"]
EMERGENCY_KEYWORDS = [
    "chest pain", "chest hurts", "pain in my chest", "crushing chest", "can't breathe",
    "cannot breathe", "difficulty breathing", "severe bleeding", "suicidal", "kill myself",
    "unconscious", "passed out", "stroke", "heart attack", "not breathing", "throat is closing",
]


# Words that flip a nearby symptom to "not present" ("I don't have a fever").
# Apostrophes are stripped by _normalize, so contractions appear split
# (e.g. "don't" -> "don t"); we match the leading fragment ("don").
NEGATION_CUES = {
    "no", "not", "never", "without", "nor", "denies", "deny", "negative",
    "don", "doesn", "didn", "dont", "havent", "haven", "hasnt", "hasn",
    "isn", "arent", "aren", "wasn", "weren",
}
# Tokens that end a negation's reach, so "no cough but a headache" keeps the
# headache. Conjunctions reset the scope back to "present unless negated".
NEGATION_SCOPE_BREAKERS = {
    "but", "however", "except", "though", "although", "yet",
    # "or"/"nor" are deliberately NOT here: "no fever or cough" denies both.
    "and", "plus", "also", "still", "with", "just", "only",
}
# How many words before a symptom we scan for a negation cue.
NEGATION_WINDOW = 5
_NEGATION_FILLER = {"a", "an", "the", "any", "my", "t", "s", "ve", "m", "re", "d", "ll"}

# Punctuation that separates independent clauses, so "no fever, sore throat"
# doesn't let the negation bleed onto "sore throat".
_CLAUSE_SPLIT_RE = re.compile(r"[,.;:!?]")


def _normalize(text: str) -> str:
    """Lowercase, turn punctuation (including apostrophes) into spaces and
    collapse whitespace. Applied identically to user text and to every
    keyword phrase, so "can't breathe" matches "I can't breathe"."""
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", text.lower()).split())


def _phrase_re(phrase: str) -> "re.Pattern":
    """Whole-word pattern for an already-normalized phrase, so "rash" does
    not match inside "crash" and "hi" does not match inside "high"."""
    return re.compile(rf"\b{re.escape(phrase)}\b")


def _contains(normalized: str, phrase: str) -> bool:
    return _phrase_re(phrase).search(normalized) is not None


def _clauses(text: str) -> List[str]:
    """Break text into clause-sized, normalized chunks on punctuation so a
    negation in one clause can't reach a symptom in another."""
    return [_normalize(chunk) for chunk in _CLAUSE_SPLIT_RE.split(text.lower())]


def _is_negated(normalized: str, phrase: str) -> bool:
    """True only if *every* occurrence of `phrase` sits inside a negation
    scope. A single un-negated mention is enough to count the symptom as
    present (people often repeat or clarify)."""
    occurrences = 0
    negated = 0
    for match in _phrase_re(phrase).finditer(normalized):
        occurrences += 1
        # Filler tokens (articles, apostrophe fragments like the "t" in
        # "don t") don't count towards the window.
        preceding = [t for t in normalized[:match.start()].split() if t not in _NEGATION_FILLER]
        for tok in reversed(preceding[-NEGATION_WINDOW:]):
            if tok in NEGATION_SCOPE_BREAKERS:
                break
            if tok in NEGATION_CUES:
                negated += 1
                break
    return occurrences > 0 and negated == occurrences


# Keyword phrases normalized once, the same way user text is.
_SYNONYMS_NORM = {sid: [_normalize(p) for p in phrases] for sid, phrases in SYNONYMS.items()}




def extract_symptom_mentions(text: str) -> Tuple[List[str], List[str]]:
    """Keyword/synonym-based extraction (no external LLM needed).

    Returns (present, denied): "no fever but a bad cough" -> (["cough"], ["fever"]).
    A symptom mentioned both ways counts as present."""
    present, denied = set(), set()
    known_symptoms = ml_service.get_known_symptoms()

    for clause in _clauses(text):
        if not clause:
            continue
        candidates = [(sid, phrases) for sid, phrases in _SYNONYMS_NORM.items()]
        candidates += [(sid, [sid.replace("_", " ")]) for sid in known_symptoms]
        for symptom_id, phrases in candidates:
            for phrase in phrases:
                if _contains(clause, phrase):
                    (denied if _is_negated(clause, phrase) else present).add(symptom_id)
                    break
    return sorted(present), sorted(denied - present)


def extract_symptoms_from_text(text: str) -> List[str]:
    """Symptoms mentioned as present (negated mentions are skipped)."""
    return extract_symptom_mentions(text)[0]


def is_emergency(text: str) -> bool:
    """True if any emergency phrase appears un-negated ("no chest pain"
    should not trigger the emergency reply)."""
    for clause in _clauses(text):
        for kw in EMERGENCY_KEYWORDS:
            phrase = _normalize(kw)
            if _contains(clause, phrase) and not _is_negated(clause, phrase):
                return True
    return False


# ---------------------------------------------------------------------------
# Yes / no / not sure answers to the bot's questions
# ---------------------------------------------------------------------------
_FINISH = ["show results", "show me the results", "show results now", "just tell me", "that s all",
           "that is all", "no more questions", "finish", "results please", "skip the questions"]
_UNSURE = ["not sure", "unsure", "don t know", "dont know", "do not know", "idk", "maybe", "no idea",
           "can t say", "cannot say", "skip", "possibly"]
_YES = ["yes", "yeah", "yep", "yup", "ya", "y", "sure", "correct", "right", "definitely", "absolutely",
        "i do", "i have", "i am", "i did", "a little", "a bit", "sometimes", "kind of", "kinda", "true"]
_NO = ["no", "nope", "nah", "n", "not really", "never", "none", "i don t", "i do not", "i haven t",
       "i have not", "i m not", "i am not", "i didn t", "not at all", "false"]


def parse_answer(message: str) -> Optional[str]:
    """'yes' | 'no' | 'unsure' | 'finish' | None (not an answer)."""
    norm = _normalize(message)
    if not norm:
        return None

    def starts(phrases):
        return any(norm == p or norm.startswith(p + " ") for p in phrases)

    if any(_contains(norm, p) for p in _FINISH):
        return "finish"
    if starts(_UNSURE) or any(_contains(norm, p) for p in ("not sure", "don t know", "no idea")):
        return "unsure"
    if starts(_NO):
        return "no"
    if starts(_YES):
        return "yes"
    return None


# ---------------------------------------------------------------------------
# Conversation
# ---------------------------------------------------------------------------
QUICK_REPLIES_QUESTION = ["Yes", "No", "Not sure", "Show results now"]
QUICK_REPLIES_DONE = ["Start a new check"]

_URGENCY_SENTENCE = {
    "emergency": "This can be a medical emergency - please call your local emergency number now. "
                 "Don't wait to see if it passes, and don't drive yourself.",
    "urgent": "Please see a doctor today.",
    "soon": "It's worth booking a doctor's appointment within the next few days.",
    "self_care": "This is usually manageable at home - see the steps below, and watch for the warning signs.",
}


def new_state() -> dict:
    return {"positives": [], "negatives": [], "unsure": [], "asked": [], "pending": None,
            "n_questions": 0, "finished": False, "emergency": False}


def pretty_feature(f: str) -> str:
    """'pain_chest' -> 'chest pain', 'pain_radiates_to_back' -> 'pain spreading to back'."""
    if f == "pain_behind_the_eyes":
        return "pain behind the eyes"
    if f.startswith("pain_radiates_to_"):
        return "pain spreading to " + f[len("pain_radiates_to_"):].replace("_", " ")
    if f.startswith("pain_") and f[5:] in inquiry_service._REGION_TEXT:
        return f[5:].replace("_or_", " or ").replace("_", " ") + " pain"
    if f.startswith("pain_"):  # pain characteristics: pain_burning -> burning pain
        return f[5:].replace("_", " ") + " pain"
    return f.replace("_", " ")


def _pretty(features: List[str]) -> str:
    return ", ".join(pretty_feature(f) for f in features)


def _implies(feature: str, present: List[str]) -> bool:
    """Does what the user just described already answer `feature` with yes?"""
    if feature in present:
        return True
    if feature == "pain":
        return any(p.startswith("pain_") for p in present)
    if feature == "swelling":
        return any(p.startswith("swelling_") for p in present)
    if feature == "skin_rash_or_lesion":
        return any(p in ("itchy_rash", "swollen_rash", "peeling_skin", "large_skin_lesion", "blister_rash",
                         "rash_spreads_from_face_down") for p in present)
    if feature == "fever":
        return any(p in ("high_fever", "fever_comes_and_goes", "fever_over_a_week") for p in present)
    if feature == "pain_head":
        return "headache_one_side" in present
    if feature == "pain_eye":
        return "pain_behind_the_eyes" in present
    return False


def _final_prediction(post, positives: Optional[List[str]] = None) -> dict:
    """Shape the posterior like ml_service.predict_disease() output."""
    preds = inquiry_service.top_conditions(post, 3)
    top = preds[0]
    info = ml_service.get_disease_info(top["disease"])
    return {
        "predictions": preds,
        "top_prediction": top["disease"],
        "risk_level": ml_service._risk_level(preds),
        "description": info.get("description", ""),
        "precautions": info.get("precautions", []),
        "home_remedies": info.get("home_remedies", []),
        "specialty": info.get("specialty", "General Medicine"),
        "condition_details": [ml_service.condition_detail(p["disease"], p["confidence"]) for p in preds],
        "fit_warning": ml_service.fit_warning(positives or [], [p["disease"] for p in preds]),
    }


def _result(reply, state, question=None, quick_replies=None, prediction=None):
    return {"reply": reply, "state": state, "follow_up_question": question,
            "quick_replies": quick_replies or [], "prediction": prediction}


def handle_message(message: str, state: Optional[dict] = None) -> dict:
    """Advance one turn of the symptom-check conversation.

    `state` is the session's saved state (see new_state()); the returned dict
    contains the updated state to persist, the reply, an optional follow-up
    question with quick replies, and a final prediction when the check ends.
    """
    state = {**new_state(), **(state or {})}
    from app.services.safety_service import EMERGENCY_MESSAGE, has_red_flag
    normalized = _normalize(message)
    pending = state.get("pending")

    reset_commands = ("start a new check", "start over", "restart", "new check", "reset")
    if normalized in reset_commands:
        return _result("Sure, let's start fresh. What symptoms are you experiencing?", new_state())
    # An explicit new assessment may include its first symptoms in the same message.
    restart_with = re.match(r"^(?:start a new check|start over|new check|restart|reset)(?:\s*[:;,.-]\s*|\s+with\s+)(.+)$",
                            message.strip(), flags=re.IGNORECASE)
    if restart_with:
        return handle_message(restart_with.group(1), new_state())

    present, denied = extract_symptom_mentions(message)
    immediate_flag = is_emergency(message) or has_red_flag(present)

    if immediate_flag:
        state["positives"] = sorted(set(state["positives"]) | set(present))
        state["pending"] = None
        state["emergency"] = True
        state["finished"] = True
        return _result(EMERGENCY_MESSAGE + " This check has ended. For a separate concern, select Start a new check.",
                       state, quick_replies=QUICK_REPLIES_DONE)

    if state.get("emergency"):
        # Do not silently resume routine scoring after a possible emergency.
        # Respond to the new message instead of repeating the original warning verbatim.
        state["pending"] = None
        state["finished"] = True
        if denied:
            reply = f"Thanks for clarifying that you don't have {_pretty(denied)}. "
        elif present:
            reply = f"I see you've mentioned {_pretty(present)}. "
        elif any(_contains(normalized, t) for t in THANKS):
            reply = "You're welcome. "
        elif parse_answer(message) == "finish":
            reply = "I can't provide a routine prediction for this check. "
        else:
            reply = "The previous check ended because of a possible emergency. "
        reply += ("CareBot cannot rule out that concern; seek immediate medical assessment if those symptoms "
                  "were real. To discuss a different concern, select Start a new check.")
        return _result(reply, state, quick_replies=QUICK_REPLIES_DONE)

    if normalized in ("help", "what can you do", "how does this work", "who are you", "how to use"):
        reply = ("I'm a symptom-checking assistant, not a general-purpose chatbot. Describe your symptoms "
                 "in your own words and I'll ask targeted questions about them. ")
        if pending:
            q = inquiry_service.question_for(pending)
            return _result(reply + "\n\n" + q, state, question=q, quick_replies=QUICK_REPLIES_QUESTION)
        return _result(reply + "You can also select New check to start over.", state)

    if not pending and not present and not denied:
        if any(_contains(normalized, g) for g in GREETINGS) and len(normalized.split()) <= 4:
            return _result("Hi, I'm CareBot. Tell me what symptoms you're experiencing, and I'll ask a few "
                           "short questions to work out what might be going on.", state)
        if any(_contains(normalized, t) for t in THANKS):
            return _result("You're welcome! Take care, and check in again if anything changes.", state)

    answer = parse_answer(message)
    # "No, but my head hurts" to "Do you have pain anywhere?" is really a yes.
    if pending and answer != "finish":
        if _implies(pending, present):
            answer = "yes"
        elif pending in denied:
            answer = "no"
        elif (present or denied) and answer in ("yes", "no", "unsure"):
            # "I have fever" is not a yes to an unrelated pending question.
            # Explicit yes/no/not-sure followed by another symptom still counts.
            explicit = re.match(r"^(?:yes|yeah|yep|yup|no|nope|nah|not sure|unsure|maybe)(?:$|\s*[,;.!?]|\s+but\b)", message.strip(), re.IGNORECASE)
            if not explicit:
                answer = None
    ack = ""
    if pending and answer in ("yes", "no", "unsure"):
        bucket = {"yes": "positives", "no": "negatives", "unsure": "unsure"}[answer]
        for other in ("positives", "negatives", "unsure"):
            if other != bucket:
                state[other] = sorted(set(state[other]) - {pending})
        state[bucket] = sorted(set(state[bucket]) | {pending})
        state["asked"] = state["asked"] + [pending]
        state["n_questions"] += 1
        state["pending"] = None
        ack = {"yes": "Okay, noted.", "no": "Got it.", "unsure": "No problem."}[answer]

    # Extra symptoms volunteered in the same message ("no, but my head hurts").
    if present or denied:
        # A later explicit correction supersedes the earlier answer. Keep
        # confirmed, denied and uncertain findings mutually exclusive.
        state["positives"] = sorted((set(state["positives"]) - set(denied)) | set(present))
        state["negatives"] = sorted(
            f for f in (set(state["negatives"]) | set(denied)) - set(state["positives"])
            if not _implies(f, state["positives"]))
        state["unsure"] = sorted(set(state["unsure"]) - set(present) - set(denied))
        if state.get("pending") in set(present) | set(denied):
            state["asked"] = state["asked"] + [state["pending"]]
            state["n_questions"] += 1
            state["pending"] = None
        if not ack:
            ack = f"Thanks - I've noted {_pretty(present)}." if present else "Got it."
        state["finished"] = False

    if has_red_flag(state["positives"]):
        state["emergency"] = True
        state["pending"] = None
        state["finished"] = True
        return _result(EMERGENCY_MESSAGE + " This check has ended. For a separate concern, select Start a new check.",
                       state, quick_replies=QUICK_REPLIES_DONE)

    if state.get("pending") and answer is None and not present and not denied:
        q = inquiry_service.question_for(state["pending"])
        return _result(f"Sorry, I didn't catch that - please answer yes, no, or not sure.\n\n{q}",
                       state, question=q, quick_replies=QUICK_REPLIES_QUESTION)

    if not state["positives"]:
        if state["finished"]:
            return _result("Tell me about any new symptoms, or tap \"Start a new check\".", state,
                           quick_replies=QUICK_REPLIES_DONE)
        return _result(
            (ack + " " if ack else "") + "I need at least one symptom you DO have to get started. Could you "
            "describe what you're feeling? For example: \"I have a fever and a sore throat\" or \"my chest hurts\".",
            state)

    if state["finished"] and answer != "finish" and not (present or denied):
        return _result("Is there anything else you've noticed? Describe any new symptoms, or tap "
                       "\"Start a new check\".", state, quick_replies=QUICK_REPLIES_DONE)

    post = inquiry_service.posterior(state["positives"], state["negatives"])
    question = None if answer == "finish" else inquiry_service.best_question(
        post, state["positives"], state["negatives"], state["asked"])
    stop = "user" if answer == "finish" else inquiry_service.should_stop(post, state["n_questions"], question)

    if not stop:
        state["pending"] = question["feature"]
        n = state["n_questions"] + 1
        lead = (ack + " " if ack else "")
        reply = f"{lead}Question {n} of up to {inquiry_service.MAX_QUESTIONS}:\n\n{question['question']}"
        return _result(reply, state, question=question["question"], quick_replies=QUICK_REPLIES_QUESTION)

    # Finish: report the result.
    state["pending"] = None
    state["finished"] = True
    prediction = _final_prediction(post, state["positives"])
    preds = prediction["predictions"]
    top = preds[0]
    urgency = prediction["condition_details"][0]["urgency"]
    if any(d["urgency"] == "emergency" and d["confidence"] >= 25 for d in prediction["condition_details"]):
        urgency = "emergency"
    others = ", ".join(f"{p['disease']} ({p['confidence']}%)" for p in preds[1:])
    ruled_out = f" You said you don't have: {_pretty(state['negatives'])}." if state["negatives"] else ""
    reply = (
        f"{(ack + ' ') if ack else ''}Thanks - here's what I found.\n\n"
        f"You told me about: {_pretty(state['positives'])}."
        f"{ruled_out}\n\nThe most likely condition is **{top['disease']}** ({top['confidence']}%)."
        f"{f' Other possibilities: {others}.' if others else ''}\n\n"
        f"{_URGENCY_SENTENCE.get(urgency, _URGENCY_SENTENCE['soon'])}\n\n"
        "This isn't a diagnosis - please check with a doctor to confirm, and seek care sooner if your "
        "symptoms get worse."
    )
    return _result(reply, state, quick_replies=QUICK_REPLIES_DONE, prediction=prediction)

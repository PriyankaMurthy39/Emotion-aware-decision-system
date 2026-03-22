from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
from scipy.sparse import hstack

app = Flask(__name__)
CORS(app)

# ========================
# Load models
# ========================
emotion_model = pickle.load(open("emotion_model.pkl", "rb"))
intensity_model = pickle.load(open("intensity_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route("/")
def home():
    return "Emotion API running. Use POST /predict"


# ========================
# Hybrid Rule Correction
# ========================
def apply_hybrid_correction(text, emotion):
    text = text.lower()

    negative_words = [
        "anxious", "stressed", "overwhelmed",
        "panic", "worried", "pressure",
        "burned out", "burnt out", "exhausted"
    ]

    positive_words = [
        "happy", "great", "productive",
        "completed all", "finished everything",
        "finished all tasks", "satisfied"
    ]

    calm_words = ["calm", "relaxed", "peaceful"]
    restless_words = ["bored", "restless", "can't concentrate", "distracted"]

    # Priority: negative > positive > calm > restless
    if any(w in text for w in negative_words):
        return "anxious"
    if any(w in text for w in positive_words):
        return "happy"
    if any(w in text for w in calm_words):
        return "calm"
    if any(w in text for w in restless_words):
        return "restless"

    return emotion


# ========================
# Decision Engine
# ========================
def decide_action(state, intensity, stress, energy):
    """
    Rule priorities:
    1. High stress
    2. Very low energy
    3. Positive reflection
    4. Calm + energetic → deep work
    5. Restless → movement
    """

    # 1. Strong stress
    if stress >= 5:
        return "box_breathing", "now"

    # 2. Mild stress
    if stress == 4:
        return "grounding", "within 15 minutes"

    # 3. Extremely low energy
    if energy <= 1:
        return "rest", "now"

    # 4. Positive achievement
    if state == "happy":
        return "reflect_on_progress", "now"

    # 5. Calm and energetic → deep work
    if state == "calm" and energy >= 3:
        return "deep_work", "now"

    # 6. Restless → movement
    if state == "restless":
        return "movement", "within 15 minutes"

    # 7. Default fallback
    return "movement", "within 15 minutes"


# ========================
# Support Message Generator
# ========================
def generate_support_message(state, action):

    if action == "box_breathing":
        return "You seem highly stressed. Taking a moment to practice box breathing can help calm your nervous system."

    if action == "grounding":
        return "You appear slightly tense. A short grounding exercise may help you regain focus."

    if action == "rest":
        return "Your energy seems very low. Giving yourself proper rest right now would help you recover."

    if action == "reflect_on_progress":
        return "You’ve accomplished meaningful work. Reflecting on your progress can reinforce this positive momentum."

    if action == "deep_work":
        return "You seem calm and mentally ready. This is a great time to engage in deep, focused work."

    if action == "movement":
        return "A short movement break could help refresh your mind and improve concentration."

    return "Take a small supportive step to maintain emotional balance."


# ========================
# Prediction Route
# ========================
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    text = data["journal_text"]
    sleep = data.get("sleep_hours", 6)
    stress = data.get("stress_level", 3)
    energy = data.get("energy_level", 3)

    # ========================
    # Feature Vector Creation
    # ========================
    text_vec = vectorizer.transform([text])
    meta = [[sleep, stress, energy]]
    X = hstack([text_vec, meta])

    # ========================
    # ML Predictions
    # ========================
    emotion = emotion_model.predict(X)[0]
    intensity = int(round(intensity_model.predict(X)[0]))

    # Clamp intensity to valid range
    intensity = max(1, min(5, intensity))

    # ========================
    # Hybrid Rule Correction
    # ========================
    emotion = apply_hybrid_correction(text, emotion)

    # ========================
    # Decision Engine
    # ========================
    action, when = decide_action(emotion, intensity, stress, energy)

    # ========================
    # Support Message
    # ========================
    message = generate_support_message(emotion, action)

    # ========================
    # API Response
    # ========================
    return jsonify({
        "predicted_state": str(emotion),
        "predicted_intensity": intensity,
        "what_to_do": action,
        "when_to_do": when,
        "support_message": message
    })


# ========================
# Run server
# ========================
if __name__ == "__main__":
    app.run(debug=True)
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from scipy.sparse import hstack

META_COLS = ["sleep_hours", "stress_level", "energy_level"]

# ==============================
# Load Data
# ==============================
train = pd.read_excel("data/train.xlsx")
test = pd.read_excel("data/test.xlsx")

# ==============================
# Reflection Quality Filtering
# ==============================
quality_map = {"low": 1, "medium": 2, "high": 3}
train["reflection_quality"] = train["reflection_quality"].map(quality_map).fillna(2)

# Remove low quality reflections
train = train[train["reflection_quality"] >= 2]

# ==============================
# Data Cleaning
# ==============================
train["journal_text"] = train["journal_text"].fillna("")

train.fillna({
    "sleep_hours": train["sleep_hours"].mean(),
    "stress_level": train["stress_level"].mean(),
    "energy_level": train["energy_level"].mean()
}, inplace=True)

# ==============================
# Feature Preparation
# ==============================
vectorizer = TfidfVectorizer(max_features=500)
X_text_vec = vectorizer.fit_transform(train["journal_text"])

meta_features = train[META_COLS]
X = hstack([X_text_vec, meta_features])

y_emotion = train["emotional_state"]
y_intensity = train["intensity"]

# ==============================
# Train Emotion Model
# ==============================
X_train, X_val, y_train, y_val = train_test_split(
    X, y_emotion, test_size=0.2, random_state=42
)

emotion_model = LogisticRegression(max_iter=1000, random_state=42)
emotion_model.fit(X_train, y_train)

print("Emotion Accuracy:", emotion_model.score(X_val, y_val))

# ==============================
# Train Intensity Model (Regression)
# ==============================
X_train_i, X_val_i, y_train_i, y_val_i = train_test_split(
    X, y_intensity, test_size=0.2, random_state=42
)

intensity_model = RandomForestRegressor(n_estimators=100, random_state=42)
intensity_model.fit(X_train_i, y_train_i)

print("Intensity R2:", intensity_model.score(X_val_i, y_val_i))

# ==============================
# Hybrid Correction
# ==============================
def apply_hybrid_correction(text, emotion):
    text = text.lower()

    negative_words = ["anxious", "stressed", "overwhelmed", "burned out", "exhausted"]
    positive_words = ["happy", "productive", "completed all", "finished everything"]
    calm_words = ["calm", "relaxed"]
    restless_words = ["bored", "restless", "can't concentrate"]

    if any(w in text for w in negative_words):
        return "anxious"
    if any(w in text for w in positive_words):
        return "happy"
    if any(w in text for w in calm_words):
        return "calm"
    if any(w in text for w in restless_words):
        return "restless"

    return emotion

# ==============================
# Decision Engine
# ==============================
def decide_action(state, intensity, stress, energy, time_of_day):

    if energy <= 1:
        return "rest", "now"

    if stress >= 5:
        return "box_breathing", "now"

    if stress == 4:
        return "grounding", "within_15_min"

    if state == "happy":
        return "reflect_on_progress", "now"

    if state == "calm" and energy >= 3:
        return "deep_work", "now"

    if time_of_day == "night":
        return "sleep", "tonight"

    return "movement", "within_15_min"

# ==============================
# Support Message Generator
# ==============================
def generate_support_message(state, intensity, action):

    if action == "box_breathing":
        return "You seem quite stressed right now. A short box breathing exercise can help calm your mind."

    if action == "grounding":
        return "You appear slightly tense. Taking a moment to ground yourself can help you regain focus."

    if action == "rest":
        return "Your energy seems very low. Giving yourself proper rest right now would help you recover."

    if action == "reflect_on_progress":
        return "You’ve made meaningful progress today. Taking a moment to reflect on your achievements can reinforce this positive momentum."

    if action == "deep_work":
        return "You seem calm and mentally ready. This is a good time to engage in focused, deep work."

    if action == "movement":
        return "A short movement break could help refresh your mind and improve your concentration."

    if action == "sleep":
        return "It’s late and your body needs recovery. Getting proper sleep now will help you feel better tomorrow."

    return "Taking a small supportive step right now can help you stay emotionally balanced."

# ==============================
# Prepare Test Data
# ==============================
test["journal_text"] = test["journal_text"].fillna("")

test.fillna({
    "sleep_hours": train["sleep_hours"].mean(),
    "stress_level": train["stress_level"].mean(),
    "energy_level": train["energy_level"].mean()
}, inplace=True)

X_test_text = vectorizer.transform(test["journal_text"])
meta_test = test[META_COLS]
X_test = hstack([X_test_text, meta_test])

# ==============================
# Predictions
# ==============================
pred_emotions = emotion_model.predict(X_test)
pred_intensities = intensity_model.predict(X_test)
pred_intensities = pred_intensities.round().clip(1, 5).astype(int)

# Apply hybrid correction
pred_emotions = [
    apply_hybrid_correction(test["journal_text"].iloc[i], pred_emotions[i])
    for i in range(len(pred_emotions))
]

# ==============================
# Confidence & Uncertainty
# ==============================
probs = emotion_model.predict_proba(X_test)
confidences = probs.max(axis=1)
uncertain_flags = (confidences < 0.5).astype(int)

# ==============================
# Decision Engine Execution
# ==============================
actions, times, messages = [], [], []

for i in range(len(pred_emotions)):

    action, when = decide_action(
        pred_emotions[i],
        pred_intensities[i],
        test["stress_level"].iloc[i],
        test["energy_level"].iloc[i],
        test["time_of_day"].iloc[i]
    )

    msg = generate_support_message(
        pred_emotions[i],
        pred_intensities[i],
        action
    )

    actions.append(action)
    times.append(when)
    messages.append(msg)

# ==============================
# Save Output CSV
# ==============================
output = pd.DataFrame({
    "id": test["id"],
    "predicted_state": pred_emotions,
    "predicted_intensity": pred_intensities,
    "confidence": confidences,
    "uncertain_flag": uncertain_flags,
    "what_to_do": actions,
    "when_to_do": times,
    "support_message": messages
})

output.to_csv("predictions.csv", index=False)

print("✅ predictions.csv generated successfully!")

# ==============================
# Save Models
# ==============================
with open("emotion_model.pkl", "wb") as f:
    pickle.dump(emotion_model, f)

with open("intensity_model.pkl", "wb") as f:
    pickle.dump(intensity_model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("✅ Models saved successfully!")
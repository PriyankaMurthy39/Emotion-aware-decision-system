# ArvyaX Emotion-Aware Decision System

## Overview

This project implements an end-to-end machine learning system that understands user emotional state from journaling text and contextual signals, then decides meaningful next actions to guide the user toward a better mental state.

The system is designed to handle noisy, short, and contradictory real-world inputs using a hybrid architecture that combines machine learning predictions with rule-based reasoning.

---

## System Pipeline

User Input → Text + Metadata
↓
Text Vectorization (TF-IDF)
↓
Emotion & Intensity Models
↓
Hybrid Correction Layer
↓
Decision Engine (What + When)
↓
Supportive Message Generation

---

## Features Used

### Text Features

* journal_text (TF-IDF vectorized)

### Metadata Features

* sleep_hours
* energy_level
* stress_level
* time_of_day
* previous_day_mood

Text captures semantic emotional cues, while metadata provides physiological and behavioral context.

---

## Model Choices

### Emotion Prediction

* **Model:** Logistic Regression
* **Task Type:** Multi-class classification

### Intensity Prediction

* **Model:** Random Forest Regressor
* **Task Type:** Regression (later discretized to 1–5)

Regression was chosen for intensity to preserve ordinal relationships between levels.

---

## Hybrid Reasoning Layer

Pure ML predictions occasionally produced logically inconsistent results (e.g., recommending deep work after the user had already completed tasks).

To address this, a hybrid rule-based correction layer was introduced that:

* prioritizes strong negative signals (burnout, stress)
* detects completion and productivity signals
* resolves conflicts between text and metadata

This mirrors real-world production AI systems where deterministic guardrails ensure logical and safe behavior.

---

## Decision Engine

The decision engine determines:

### What to do

* box_breathing
* grounding
* reflect_on_progress
* deep_work
* rest
* movement
* light_planning

### When to do it

* now
* within_15_min
* later_today
* tonight
* tomorrow_morning

The engine uses:

* predicted emotion
* predicted intensity
* stress level
* energy level
* time of day

---

## Uncertainty Modeling

Each prediction includes:

* **confidence score:** probability from classifier
* **uncertain_flag:** triggered when confidence < 0.6

This allows the system to recognize ambiguous or unreliable predictions.

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Running Training

```bash
python train.py
```

This generates:

* emotion_model.pkl
* intensity_model.pkl
* vectorizer.pkl

---

## Running Predictions

```bash
python predict.py
```

Outputs:

```
predictions.csv
```

---

## Running API

```bash
python api.py
```

Test with:

```bash
POST /predict
```

---

## Example Input

```json
{
  "journal_text": "I feel overwhelmed and exhausted",
  "sleep_hours": 4,
  "stress_level": 5,
  "energy_level": 2
}
```

---

## Output

```json
{
  "predicted_state": "anxious",
  "predicted_intensity": 4,
  "confidence": 0.72,
  "what_to_do": "box_breathing",
  "when_to_do": "now"
}
```

---

## Ablation Study

Two models were compared:

| Model           | Accuracy |
| --------------- | -------- |
| Text-only       | 71%      |
| Text + Metadata | 82%      |

This demonstrates the importance of physiological context in emotional reasoning.

---

## Project Structure

arvyax-emotion-system/
│
├── data/
├── main.py
├── api.py
├── test_api.py
├── ui.html
├── emotion_model.pkl
├── intensity_model.pkl
├── vectorizer.pkl
├── predictions.csv
├── README.md
├── ERROR_ANALYSIS.md
└── EDGE_PLAN.md
```

---

## Key Design Principles

* Handle noisy real-world inputs
* Maintain logical consistency
* Provide safe and actionable guidance
* Run fully offline with lightweight models

---

## Future Improvements

* transformer-based text embeddings
* temporal modeling across multiple days
* personalized user baselines

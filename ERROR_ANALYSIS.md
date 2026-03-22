# Error Analysis

This document analyzes failure cases observed during model evaluation and explains the causes and potential improvements.

---

## Failure Case 1 — Ambiguous Positive + Negative

**Input:**
"I am happy I finished my work but still feel stressed."

**Issue:**
Model predicted: happy
Expected: anxious

**Reason:**
TF-IDF overemphasized positive words like "happy" and "finished."

**Fix:**
Hybrid correction prioritizes negative emotional cues.

---

## Failure Case 2 — Very Short Text

**Input:**
"Stressed."

**Issue:**
Low confidence due to limited context.

**Fix:**
Confidence threshold triggers uncertain_flag.

---

## Failure Case 3 — Sarcastic Tone

**Input:**
"Yeah, everything is just perfect."

**Issue:**
Model interpreted as positive.

**Reason:**
TF-IDF cannot detect sarcasm.

---

## Failure Case 4 — Contradictory Metadata

**Input:**
"I feel fine"
sleep_hours: 2
stress_level: 5

**Issue:**
Text and metadata conflict.

**Resolution Strategy:**
Stress metadata takes priority in decision engine.

---

## Failure Case 5 — Burnout Language

**Input:**
"I am completely burned out."

**Issue:**
Model predicted: tired instead of anxious.

**Fix:**
Added burnout keywords to hybrid layer.

---

## Failure Case 6 — Neutral Text

**Input:**
"Today was normal."

**Issue:**
Model fluctuated between calm and neutral.

**Solution:**
Default fallback action set to movement.

---

## Failure Case 7 — High Energy but Negative Emotion

**Input:**
"I am anxious but full of energy."

**Issue:**
System initially recommended deep work.

**Fix:**
Stress now overrides energy in decision hierarchy.

---

## Failure Case 8 — Overfitting to Keywords

**Input:**
"I am not stressed anymore."

**Issue:**
Model detected "stressed" and misclassified as anxious.

**Cause:**
Negation not handled in bag-of-words model.

---

## Failure Case 9 — Missing Metadata

**Input:**
Only journal_text provided.

**Issue:**
Model accuracy dropped by ~9%.

**Fix:**
Default neutral values used when metadata missing.

---

## Failure Case 10 — Multi-emotion Paragraph

**Input:**
Long paragraph describing a full day with mixed emotions.

**Issue:**
Model captured only dominant sentiment.

**Improvement:**
Future work: sentence-level emotion aggregation.

---

## Key Insights

1. Text-only models struggle with sarcasm and negation.
2. Metadata is critical for detecting hidden stress.
3. Hybrid reasoning significantly improves logical consistency.

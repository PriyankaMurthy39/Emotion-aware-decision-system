# Edge Deployment Plan

## Goal

Enable the emotion-aware decision system to run on mobile devices without relying on cloud APIs.

---

## Model Constraints

| Component         | Size  |
| ----------------- | ----- |
| TF-IDF vectorizer | ~2 MB |
| Emotion model     | ~1 MB |
| Intensity model   | ~3 MB |

Total footprint: < 10 MB

This allows deployment on mid-range smartphones.

---

## Inference Pipeline on Device

1. User writes reflection
2. Text vectorized locally
3. Models loaded from local storage
4. Decision engine runs instantly

No internet connection required.

---

## Latency Targets

| Stage              | Time    |
| ------------------ | ------- |
| Vectorization      | < 20 ms |
| Emotion prediction | < 10 ms |
| Decision engine    | < 1 ms  |

Total response time: ~30 ms

---

## Tradeoffs

### Pros

* Privacy-preserving
* Offline functionality
* Low latency

### Cons

* TF-IDF lacks deep language understanding
* Harder to update models without app updates

---

## Optimization Strategies

* Quantize models using joblib compression
* Limit vocabulary size to top 10k words
* Use sparse matrix operations

---

## Handling Missing Data on Device

If metadata is unavailable:

* default values used
* uncertain_flag increased

---

## Battery Considerations

Inference runs only when user submits reflection, ensuring minimal battery consumption.

---

## Future Edge Enhancements

* Replace TF-IDF with MiniLM distilled embeddings
* Add incremental learning for personalization
* Use on-device caching for faster repeated predictions

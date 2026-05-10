# =============================================================================
# PROJECT: Insurance Premium Prediction API
# FILE: model/predict.py — Model Loading & Inference Layer
# =============================================================================
# This file is the MACHINE LEARNING LAYER of the project.
# Its responsibilities are:
#   1. Load the trained ML model from disk at startup (module-level)
#   2. Expose the model and version to other modules (app.py uses both)
#   3. Define predict_output() — the single function that runs inference
#      and returns a rich prediction result (class, confidence, all probabilities)
#
# In the previous single-file version (ml_prediction_api.py):
#   - Model loading, inference, AND routes were all in one file.
#   Here, model loading + inference is isolated in this module.
#   app.py calls predict_output() — it never touches model.predict() directly.
#   This is the SERVICE LAYER pattern: routes delegate to services.
#
# Why does this separation matter?
#   ✓ You can test predict_output() with a mock model, no FastAPI needed
#   ✓ You can swap the model (different .pkl file) without touching app.py
#   ✓ You can add preprocessing, postprocessing, logging here — app.py stays clean
#   ✓ Another team member owns this file — clear ownership boundaries
# =============================================================================

import pickle
import pandas as pd


# =============================================================================
# MODEL LOADING — Module-level, runs once at import time
# =============================================================================
# When Python imports this module (triggered by `from model.predict import ...` in app.py),
# it executes ALL module-level code top-to-bottom, ONCE.
# This means model loading happens exactly once — when the server starts.
#
# Path: 'model/model.pkl'
#   This is a RELATIVE path from where uvicorn is run.
#   uvicorn must be started from the project root (insurance_api/).
#   Running from a different directory → FileNotFoundError.
#
#   Production improvement — use absolute paths or environment variables:
#   import os
#   MODEL_PATH = os.getenv('MODEL_PATH', os.path.join(os.path.dirname(__file__), 'model.pkl'))
#   with open(MODEL_PATH, 'rb') as f:
#       model = pickle.load(f)
#
#   os.path.dirname(__file__) → the directory containing THIS file (model/)
#   This makes the path work regardless of where uvicorn is invoked from.
# =============================================================================

with open('model/model.pkl', 'rb') as f:
    model = pickle.load(f)
# ↑ `model` is now a trained sklearn estimator — likely a Pipeline, RandomForest,
#   GradientBoosting, or similar classifier.
#   It has two methods we use:
#     model.predict(X)       → returns array of predicted class labels
#     model.predict_proba(X) → returns array of probabilities for EACH class
#     model.classes_         → attribute: array of class labels the model knows

MODEL_VERSION = '1.0.0.0'
# ↑ A hardcoded version string for this model.
#   Exported to app.py for the /health endpoint.
#   In a mature ML system, this would come from:
#     - An environment variable: os.getenv('MODEL_VERSION', '1.0.0.0')
#     - A metadata file bundled with the model: model_metadata.json
#     - A model registry (MLflow, W&B, SageMaker) that tracks versions automatically
#
#   Why does versioning matter?
#   When a new model is deployed and predictions change, version tracking lets you:
#     - Identify which model produced which predictions (audit trail)
#     - Roll back to a previous version if the new one degrades
#     - A/B test two versions simultaneously (canary deployment)

class_labels = model.classes_.tolist()
# ↑ model.classes_ is a numpy array of class names the model was trained on.
#   Example: array(['High', 'Low', 'Medium'], dtype=object)
#
#   .tolist() converts numpy array → plain Python list: ['High', 'Low', 'Medium']
#
#   Why compute this ONCE at module level?
#   model.classes_.tolist() is a cheap operation, but it's called on every request
#   inside predict_output(). Computing it once and caching as class_labels
#   is a micro-optimization and cleaner code.
#
#   Why do we need class_labels?
#   model.predict_proba() returns probabilities in the SAME ORDER as model.classes_.
#   We zip class_labels with probabilities to create a readable dict:
#   {'High': 0.84, 'Low': 0.01, 'Medium': 0.15}
#   Without class_labels, we'd have [0.84, 0.01, 0.15] — meaningless without context.


# =============================================================================
# FUNCTION: predict_output
# The single inference function — the heart of the ML layer
# =============================================================================
# What does it do?
#   Takes a dict of engineered features, runs the ML model, and returns:
#     - The predicted class label (e.g., "High")
#     - The model's confidence in that prediction (e.g., 0.8432)
#     - The full probability distribution across ALL classes
#
# Inputs:
#   user_input: dict — 6 engineered features assembled in app.py:
#     {'bmi': float, 'age_group': str, 'lifestyle_risk': str,
#      'city_tier': int, 'income_lpa': float, 'occupation': str}
#
# Output:
#   dict matching PredictionResponse schema:
#     {'predicted_category': str, 'confidence': float, 'class_probabilities': Dict[str, float]}
#
# Why does this function exist (vs. calling model.predict() directly in app.py)?
#   ✓ Encapsulation: all ML-specific code (DataFrame creation, predict_proba, zip) lives here
#   ✓ Testability: mock this function in unit tests without needing the real model
#   ✓ Reusability: a batch prediction script can import and call predict_output() too
#   ✓ Single change point: if model API changes, update only here — app.py untouched
#
# Common mistake:
#   Putting model.predict() directly in the route function → violates separation of concerns,
#   makes testing harder, and ties the route to pandas/sklearn implementation details.
# =============================================================================

def predict_output(user_input: dict):
    # ↑ Type hint `dict` is informational — Python doesn't enforce it at runtime.
    #   In production, you might use a TypedDict for stricter documentation:
    #   from typing import TypedDict
    #   class FeatureDict(TypedDict):
    #       bmi: float; age_group: str; lifestyle_risk: str; ...
    #   def predict_output(user_input: FeatureDict) -> dict:

    df = pd.DataFrame([user_input])
    # ↑ Wraps the single-sample dict in a list → creates a 1-row DataFrame.
    #   pd.DataFrame([{'bmi': 24.5, 'age_group': 'adult', ...}])
    #   Result: a DataFrame with 1 row and 6 named columns.
    #
    #   Column names come from the dict KEYS — they must exactly match
    #   what the model was trained on (same names, same order matters for some models).
    #
    #   Why DataFrame and not numpy array?
    #   sklearn Pipelines (especially with ColumnTransformer, OrdinalEncoder, etc.)
    #   need named columns to apply transformers to the right columns.
    #   Passing a numpy array → "Feature names unknown" warning or error.

    predicted_class = model.predict(df)[0]
    # ↑ model.predict(df) → returns a numpy array of predictions, one per row.
    #   Since df has 1 row → array(['High'], dtype=object)
    #   [0] extracts the single string: 'High'
    #
    #   predicted_class is a numpy string (numpy.str_), which IS JSON-serializable
    #   when used directly. But for safety in production, cast: str(predicted_class)

    probabilities = model.predict_proba(df)[0]
    # ↑ model.predict_proba(df) → returns a 2D array: shape (n_rows, n_classes)
    #   For our 1-row input: shape (1, 3) if there are 3 classes
    #   Example: array([[0.01, 0.15, 0.84]])
    #   [0] extracts the first (only) row: array([0.01, 0.15, 0.84])
    #
    #   These probabilities correspond to model.classes_ IN THE SAME ORDER:
    #   classes_:      ['High', 'Low', 'Medium']  (alphabetically sorted by sklearn)
    #   probabilities: [ 0.84,  0.01,  0.15   ]
    #
    #   The class with the HIGHEST probability is what model.predict() returns.
    #   predict() is essentially: classes_[argmax(predict_proba())]
    #
    #   Not all models support predict_proba():
    #   SVM (default), some regressors → no predict_proba → AttributeError
    #   RandomForest, GradientBoosting, LogisticRegression → have predict_proba ✓
    #   If using SVM: use predict_proba=True in SVC() or use decision_function() instead.

    confidence = max(probabilities)
    # ↑ The CONFIDENCE is the probability of the PREDICTED class.
    #   max(probabilities) → the highest probability in the array.
    #   Since predict() returns the class with the highest probability, max() gives its confidence.
    #
    #   Example: probabilities = [0.84, 0.01, 0.15]
    #   max = 0.84 → model is 84% confident this is 'High'
    #
    #   Confidence interpretation:
    #   > 0.80 → high confidence, reliable prediction
    #   0.50–0.80 → moderate confidence, consider showing uncertainty to user
    #   < 0.50 → low confidence, model is unsure (though max is always ≥ 1/n_classes)
    #
    #   Production use: surface confidence in the UI — "We're 84% confident your premium
    #   is High. Here's why..." or flag low-confidence predictions for human review.

    class_probs = dict(zip(class_labels, map(lambda p: round(p, 4), probabilities)))
    # ↑ Builds the full probability distribution dict. Let's break this down:
    #
    # class_labels = ['High', 'Low', 'Medium']       (module-level, computed once)
    # probabilities = [0.84, 0.01, 0.15]             (numpy array from predict_proba)
    #
    # map(lambda p: round(p, 4), probabilities)
    #   → applies round(p, 4) to each probability
    #   → [0.8400, 0.0100, 0.1500]  (4 decimal places for clean display)
    #   → map() returns a lazy iterator (doesn't compute until consumed)
    #
    # zip(class_labels, map(...))
    #   → pairs each label with its rounded probability:
    #   → [('High', 0.84), ('Low', 0.01), ('Medium', 0.15)]
    #
    # dict(zip(...))
    #   → converts pairs into a dict:
    #   → {'High': 0.84, 'Low': 0.01, 'Medium': 0.15}
    #
    # Alternative — equivalent list comprehension (arguably more readable):
    #   class_probs = {label: round(prob, 4) for label, prob in zip(class_labels, probabilities)}
    #
    # Why return all class probabilities?
    #   The client can show a breakdown: "High: 84%, Medium: 15%, Low: 1%"
    #   This is far more informative than just "High" — builds user trust in the prediction.
    #   In insurance UX: showing probability helps users understand borderline cases.

    return {
        "predicted_category": predicted_class,
        # ↑ The winning class. Matches keys in PredictionResponse.

        "confidence": round(confidence, 4),
        # ↑ Probability of the winning class, 4 decimal places.
        #   We already rounded probabilities above — rounding confidence again ensures
        #   max(rounded_probs) might differ slightly from round(max(raw_probs), 4).
        #   Safer to round the raw max directly as done here.

        "class_probabilities": class_probs
        # ↑ Full distribution. Dict[str, float] — matches PredictionResponse field type.
    }
    # ↑ This returned dict is what app.py receives from predict_output(user_df).
    #   Its keys MUST match the fields of PredictionResponse for response_model to work.
    #   Currently app.py wraps it: {'response': prediction} — see app.py annotations.


# =============================================================================
# LEARNING NOTE: predict() vs predict_proba() — when to use which
# =============================================================================
# model.predict(X)
#   → Returns the single most likely class per sample
#   → Fast, simple, loses probability information
#   → Use when: you only need the class label, no confidence needed
#
# model.predict_proba(X)
#   → Returns probability for EACH class per sample
#   → Slightly slower (same computation, more output)
#   → Use when: you need confidence scores, probability breakdowns, or thresholding
#
# Custom threshold example:
#   Instead of predicting 'High' at probability > 0.5 (sklearn default),
#   you might want to be conservative: only predict 'High' if probability > 0.7.
#   probs = model.predict_proba(df)[0]
#   if probs[class_labels.index('High')] > 0.7:
#       predicted = 'High'
#   else:
#       predicted = 'Low'  ← or 'Refer for manual review'
#   This kind of thresholding requires predict_proba — predict() alone can't do it.

# =============================================================================
# LEARNING NOTE: What could go wrong in predict_output()
# =============================================================================
# 1. Feature name mismatch:
#    Training: feature named 'income' | Inference: you pass 'income_lpa'
#    → UserWarning or wrong predictions (model uses wrong column)
#    Fix: keep training column names exactly as they appear in the dict.
#
# 2. Feature order dependency:
#    Some models (older sklearn) care about column order in the DataFrame.
#    Explicit column ordering: df = df[['bmi', 'age_group', 'lifestyle_risk', ...]]
#    This ensures consistent ordering regardless of dict iteration order.
#
# 3. Unseen category in categorical columns:
#    If 'occupation' = 'gig_worker' was never in training data → OrdinalEncoder error
#    Fix: handle unseen categories in the pipeline (handle_unknown='use_encoded_value')
#    Or: validate against allowed values in UserInput (Literal type does this!)
#
# 4. Model not supporting predict_proba:
#    SVM (SVC) by default doesn't have predict_proba.
#    Fix: SVC(probability=True) during training, or use a different model.
#
# 5. numpy type serialization:
#    predicted_class is numpy.str_, confidence is numpy.float64.
#    Most of the time JSON-serializable, but for safety:
#    "predicted_category": str(predicted_class)
#    "confidence": float(round(confidence, 4))
# =============================================================================
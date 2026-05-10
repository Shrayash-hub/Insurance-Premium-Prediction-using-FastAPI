# =============================================================================
# PROJECT: Insurance Premium Prediction API
# FILE: schema/prediction_response.py — API Response Schema
# =============================================================================
# This file defines the OUTPUT CONTRACT of the /predict endpoint.
#
# What is an output contract?
#   A formal guarantee about the shape of the API response.
#   Clients who read the /docs can always rely on getting:
#     - predicted_category: a string (the insurance tier)
#     - confidence: a float between 0 and 1
#     - class_probabilities: a dict mapping tier names to floats
#
# Without PredictionResponse:
#   The route returns whatever predict_output() returns — no guarantee.
#   If predict_output() adds a new key, changes a name, or returns wrong types,
#   the client breaks silently. No validation, no documentation, no safety net.
#
# With PredictionResponse (as response_model=):
#   ✓ FastAPI validates the response shape before sending to client
#   ✓ Swagger /docs shows the exact response structure with examples
#   ✓ Extra internal keys are automatically stripped (security benefit)
#   ✓ Type errors in the response are caught at the server (not at the client)
#
# This file is the mirror image of user_input.py:
#   user_input.py       → validates what comes IN  (request body schema)
#   prediction_response.py → validates what goes OUT (response body schema)
#
# Together they form the complete API CONTRACT — both sides are explicit and enforced.
# =============================================================================

from pydantic import BaseModel, Field
from typing import Dict


class PredictionResponse(BaseModel):

    # -------------------------------------------------------------------------
    # FIELD: predicted_category
    # The ML model's top predicted insurance premium tier
    # -------------------------------------------------------------------------
    # This is the PRIMARY OUTPUT — the single most important thing the client wants.
    # It comes from model.predict() via predict_output() in model/predict.py.
    # The value is one of the model's trained class labels (e.g., 'High', 'Medium', 'Low').
    #
    # Why str and not Literal['High', 'Medium', 'Low']?
    #   Using Literal would be more precise — it documents the exact possible values.
    #   But if a new model adds a 'Very High' category, Literal would break validation.
    #   str is more flexible — works with any class labels the model produces.
    #   Trade-off: flexibility vs. precision.
    #
    #   Production improvement — derive from model.classes_ dynamically:
    #   from model.predict import class_labels
    #   from typing import Literal
    #   # Build Literal at import time from actual model classes
    #   PremiumCategory = Literal[tuple(class_labels)]
    #   predicted_category: PremiumCategory = Field(...)
    #   This way, the valid values update automatically when the model is retrained.
    # -------------------------------------------------------------------------

    predicted_category: str = Field(
        ...,
        description="The predicted insurance premium category",
        example="High"
        # ↑ example= shows up in Swagger /docs as a sample value.
        #   When clients test the API in /docs, they see "High" as the expected response.
        #   This makes the API self-explanatory without needing external documentation.
    )


    # -------------------------------------------------------------------------
    # FIELD: confidence
    # The model's probability score for the predicted class
    # -------------------------------------------------------------------------
    # Confidence = max(predict_proba()) = probability of the winning class.
    # Range: 0.0 (completely uncertain) to 1.0 (completely certain).
    # In practice, for multi-class: minimum is 1/n_classes (e.g., 0.33 for 3 classes).
    #
    # Why is confidence valuable to the client?
    #   "High" alone tells the user their premium is high.
    #   "High (84% confidence)" tells them HOW SURE the model is.
    #   Low confidence → "we're uncertain, consider other factors"
    #   High confidence → "we're very confident, proceed with this estimate"
    #
    # In production insurance systems:
    #   confidence < 0.6 might trigger → "Refer to human underwriter"
    #   confidence >= 0.85 might trigger → "Auto-approve the premium estimate"
    #   The confidence score enables automated business rule thresholding.
    #
    # Note: no ge=0, le=1 constraints added here.
    #   For a response model, Pydantic validates the TYPE (float), not the range.
    #   If you want to enforce range: confidence: float = Field(..., ge=0.0, le=1.0)
    #   Useful to catch model bugs that produce confidence > 1.0 (shouldn't happen
    #   with proper sklearn models, but defensive validation is good practice).
    # -------------------------------------------------------------------------

    confidence: float = Field(
        ...,
        description="Model's confidence score for the predicted class (range: 0 to 1)",
        example=0.8432
        # ↑ example=0.8432 → shows in /docs. Choosing a realistic non-trivial example
        #   (not 1.0 or 0.5) gives clients a better feel for what to expect.
    )


    # -------------------------------------------------------------------------
    # FIELD: class_probabilities
    # Full probability distribution across ALL classes
    # -------------------------------------------------------------------------
    # Dict[str, float] maps each class label to its probability.
    # Example: {"Low": 0.01, "Medium": 0.15, "High": 0.84}
    # All values sum to ~1.0 (floating point may cause tiny deviation: 0.9999...).
    #
    # Why return ALL class probabilities (not just the winning one)?
    #   Transparency: the user can see HOW close the decision was.
    #     High: 0.51, Medium: 0.49 → borderline case → treat with caution
    #     High: 0.95, Medium: 0.04 → clear-cut case → high confidence
    #   Flexibility: the client app can decide its own threshold.
    #     Maybe the UI shows "Probably High" when High > 0.6, not just when it's the winner.
    #   Auditability: in regulated industries (insurance, finance, healthcare),
    #     you often need to log and explain every prediction. Full probabilities enable this.
    #   Fairness analysis: regulators may require showing the full distribution
    #     to detect bias (e.g., one demographic always getting high probabilities).
    #
    # Type: Dict[str, float]
    #   Keys are class label strings (from model.classes_): "Low", "Medium", "High"
    #   Values are floats (probabilities, rounded to 4 decimal places in predict.py)
    #
    # Connected to predict.py:
    #   class_probs = dict(zip(class_labels, map(lambda p: round(p,4), probabilities)))
    #   That dict IS what lands here as class_probabilities.
    # -------------------------------------------------------------------------

    class_probabilities: Dict[str, float] = Field(
        ...,
        description="Probability distribution across all possible classes",
        example={"Low": 0.01, "Medium": 0.15, "High": 0.84}
        # ↑ The example values sum to 1.0 — a good example is realistic.
        #   Dict examples in Swagger show as expandable JSON objects in /docs.
    )


# =============================================================================
# LEARNING NOTE: response_model= and how PredictionResponse is used
# =============================================================================
# In app.py:
#   @app.post('/predict', response_model=PredictionResponse)
#
# This tells FastAPI: "before sending the response, validate it against PredictionResponse"
#
# What FastAPI does with response_model:
#   1. Takes whatever the route function returns (dict or Pydantic object)
#   2. Passes it through PredictionResponse(**returned_data) — validates types
#   3. Calls .model_dump() → serializes to JSON-safe dict
#   4. Sends as HTTP response with Content-Type: application/json
#
# What it does to /docs:
#   The Swagger UI shows PredictionResponse as the "200 Successful Response" schema.
#   Clients can see the exact shape, field descriptions, and example values — all from
#   the Field(description=..., example=...) annotations in this file.
#   No additional documentation needed.
#
# The bypass issue (from app.py annotations):
#   response_model is bypassed when the route returns JSONResponse directly.
#   Currently app.py does: return JSONResponse(status_code=200, content={...})
#   This skips PredictionResponse validation.
#   The /docs shows PredictionResponse, but the actual response may differ.
#   Fix: return the prediction dict directly, not wrapped in JSONResponse.
#
# =============================================================================
# LEARNING NOTE: Input schema vs Output schema — why two separate models?
# =============================================================================
# UserInput (request schema):
#   - Has MANY fields (7 raw + 4 computed)
#   - Is complex: validation rules, computed_fields, field_validators
#   - The client SENDS this
#
# PredictionResponse (response schema):
#   - Has FEW fields (3)
#   - Is simple: just type + description + example
#   - The client RECEIVES this
#
# Why not reuse UserInput for the response?
#   The response has COMPLETELY different fields than the request.
#   Reusing would either expose raw input fields (not useful)
#   or require awkward filtering.
#   Separate schemas → clean, explicit, independent.
#
# Real-world pattern:
#   Schemas are often organized as:
#   UserInputCreate   → for POST (creation)
#   UserInputUpdate   → for PUT/PATCH (update, all fields Optional)
#   UserInputResponse → for GET (what the API returns, may differ from create/update)
#   This is the "schema-per-operation" pattern used in large FastAPI projects.
#
# =============================================================================
# LEARNING NOTE: Documentation value of this file
# =============================================================================
# A new developer joining this project can understand the entire API output
# just by reading this file. No need to read app.py or predict.py.
# That's the value of response schemas:
#   - Self-documenting (Field descriptions explain every field)
#   - Self-validating (Pydantic enforces the shape at runtime)
#   - Auto-documented (appears in /docs automatically)
#
# Think of PredictionResponse as a CONTRACT with the API client.
# If you change this file (rename a field, change a type), clients break.
# Treat changes to response schemas like breaking API changes → version your API.
# =============================================================================
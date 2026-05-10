# =============================================================================
# PROJECT: Insurance Premium Prediction API
# FILE: app.py — Application Entry Point
# =============================================================================
# This is the ROOT FILE of the project — the file uvicorn runs.
# Command: uvicorn app:app --reload
#          ↑        ↑
#          filename  the FastAPI() instance inside this file
#
# This file's ONLY responsibilities:
#   1. Create the FastAPI app instance
#   2. Register routes (GET /, GET /health, POST /predict)
#   3. Wire together schema validation (UserInput, PredictionResponse)
#      and model inference (predict_output)
#
# Everything else lives in separate modules:
#   schema/user_input.py        → request body validation + feature engineering
#   schema/prediction_response.py → response body schema
#   model/predict.py            → ML model loading + inference logic
#   config/city_tier.py         → city tier classification data (not shown here)
#
# This is the CLEAN ARCHITECTURE pattern:
#   app.py knows about everything but does very little itself.
#   It's the "orchestrator" — thin routes, all logic delegated to modules.
#   Compare to the previous file (ml_prediction_api.py) where EVERYTHING was in one file.
#   This structure scales to real production projects.
# =============================================================================

from fastapi import FastAPI
from fastapi.responses import JSONResponse

# --- Project-internal imports ---
from schema.user_input import UserInput
# ↑ Imports the Pydantic model for request validation + feature engineering.
#   Lives in schema/user_input.py → the 'schema' folder is a Python package.
#   For this import to work, schema/ must contain an __init__.py file.
#   Python treats any folder with __init__.py as an importable package.

from schema.prediction_response import PredictionResponse
# ↑ Imports the Pydantic model that defines the API's RESPONSE shape.
#   Used as response_model= in the /predict route.
#   This is the "output contract" — what the client can always expect back.

from model.predict import predict_output, model, MODEL_VERSION
# ↑ Three things imported from model/predict.py:
#
#   predict_output  → the inference function: takes a dict, returns prediction dict
#   model           → the loaded sklearn model object (needed for /health check)
#   MODEL_VERSION   → a string like '1.0.0.0' (needed for /health check)
#
# Why import `model` and `MODEL_VERSION` into app.py at all?
#   They're used in the /health endpoint to confirm the model loaded correctly
#   and to report which version is running. This is standard ops/monitoring practice.


app = FastAPI()
# ↑ The single FastAPI application instance.
#   All routes below are attached to this `app`.
#   uvicorn receives this `app` object and starts serving HTTP requests.
#
# Production improvement — add metadata to the FastAPI instance:
#   app = FastAPI(
#       title="Insurance Premium Prediction API",
#       description="Predicts insurance premium category from user demographics",
#       version="1.0.0",
#       docs_url="/docs",      ← Swagger UI (default: /docs)
#       redoc_url="/redoc",    ← ReDoc (default: /redoc)
#   )
# This metadata appears in the /docs Swagger UI header — useful for clients.


# =============================================================================
# ROUTE 1: GET / — Root / Home
# =============================================================================
# The "welcome" endpoint. Minimal purpose: confirms the API is reachable.
# Used as a quick sanity check: "Is the server up?"
# Typically the first URL you hit after deploying to verify it's running.
# =============================================================================

@app.get('/')
def home():
    return {'message': 'Insurance premium prediction API'}


# =============================================================================
# ROUTE 2: GET /health — Health Check Endpoint
# =============================================================================
# What is a health check endpoint?
#   A standard endpoint that returns the operational status of the service.
#   Load balancers, Kubernetes, Docker, and monitoring tools (Datadog, Prometheus)
#   call /health periodically to decide:
#     - Is this instance healthy? → keep sending traffic
#     - Is it unhealthy? → restart it / stop sending traffic
#
# What does this health check return?
#   status       → 'OK' (or 'ERROR' if something is wrong)
#   model_version → which trained model version is loaded (e.g. '1.0.0.0')
#   model_loaded  → True/False — confirms the pickle file loaded successfully
#
# Why is model_loaded important?
#   If model.pkl failed to load (file missing, corrupted, wrong Python version),
#   `model` would be None or an exception would have occurred at startup.
#   Returning model_loaded: false signals to ops: "the server is up but the model isn't ready."
#   This distinction matters: the server process is alive, but /predict would fail.
#
# Pattern: model is not None
#   This is a safe boolean check. If model loaded → truthy → True.
#   If loading failed and model is None → False.
#   If loading raised an exception, this route would also fail — handle with try/except
#   around the model load in predict.py for truly robust health checks.
#
# Interview note:
#   "/health vs /ready (readiness vs liveness probes in Kubernetes)"
#   /health (liveness)  → is the process alive?
#   /ready  (readiness) → is it ready to serve traffic? (model loaded, DB connected)
#   This endpoint combines both. In production you'd often split them.
# =============================================================================

@app.get('/health')
def health_check():
    return {
        'status': 'OK',
        'model_version': MODEL_VERSION,
        # ↑ Reports which model version is running.
        #   Critical in production: if you deploy a new model and /predict behavior changes,
        #   /health tells you exactly which version is responsible.
        #   Enables model rollback debugging: "the error started with version 1.0.0.1"
        'model_loaded': model is not None
        # ↑ Simple guard: is the model actually in memory?
        #   True  → model.pkl loaded successfully at startup → /predict will work
        #   False → something went wrong at load time → /predict will fail
    }


# =============================================================================
# ROUTE 3: POST /predict — Main Prediction Endpoint
# =============================================================================
# HTTP Method: POST (sending user data to get a prediction back)
# Request body: UserInput (validated + feature-engineered by Pydantic)
# Response: PredictionResponse (validated output shape via response_model=)
#
# Full request-response flow:
#   1. Client sends POST /predict with JSON body (age, weight, city, etc.)
#   2. FastAPI parses JSON → validates as UserInput
#      → computed_fields auto-run: bmi, lifestyle_risk, age_group, city_tier
#   3. Route function builds a dict of engineered features
#   4. predict_output(user_df) → calls model.predict() + model.predict_proba()
#   5. Returns prediction category, confidence score, and all class probabilities
#   6. FastAPI validates the response against PredictionResponse schema
#   7. Client receives a structured, documented JSON response
#
# Key upgrade from the previous single-file version:
#   - predict_output() is now in a separate module (model/predict.py)
#   - response_model=PredictionResponse validates the output shape
#   - The route is thin — it just assembles input and delegates to predict_output
# =============================================================================

@app.post('/predict', response_model=PredictionResponse)
# ↑ response_model=PredictionResponse does THREE things:
#
#   1. VALIDATION: FastAPI validates the returned data matches PredictionResponse schema.
#      If predict_output() returns unexpected keys or wrong types → FastAPI raises an error.
#      This is "output contract enforcement" — clients can always rely on the response shape.
#
#   2. DOCUMENTATION: /docs shows PredictionResponse as the documented response schema.
#      Clients see exactly what fields to expect (predicted_category, confidence, class_probabilities).
#
#   3. FILTERING: Extra fields in the response dict are silently dropped.
#      Only fields defined in PredictionResponse are returned to the client.
#      This prevents accidentally leaking internal data.
#
# Note — there's a subtle conflict in this route:
#   response_model=PredictionResponse is set, but the route returns JSONResponse directly.
#   When you return a JSONResponse, FastAPI BYPASSES response_model validation entirely.
#   So PredictionResponse validation/filtering doesn't actually run here.
#   To use response_model properly, return a dict or Pydantic object, not JSONResponse:
#
#   CORRECT:
#     return prediction   ← dict, FastAPI validates against PredictionResponse + sends JSON
#
#   BYPASSES response_model:
#     return JSONResponse(status_code=200, content=prediction)  ← what this code does
#
#   Production fix: only use JSONResponse for the error case (500), return dict for success.

def predict_premium(data: UserInput):
    # ↑ `data` is a fully validated and feature-engineered UserInput instance.
    #   All 4 computed_fields are already computed:
    #   data.bmi, data.age_group, data.lifestyle_risk, data.city_tier

    user_df = {
        'bmi': data.bmi,
        'age_group': data.age_group,
        'lifestyle_risk': data.lifestyle_risk,
        'city_tier': data.city_tier,
        'income_lpa': data.income_lpa,
        'occupation': data.occupation
    }
    # ↑ Assembles the 6 model features into a dict.
    #   This dict is passed to predict_output() in model/predict.py.
    #   predict_output() wraps it in pd.DataFrame([user_df]) internally.
    #
    # Note: this is a plain dict, not a DataFrame.
    #   The conversion to DataFrame happens inside predict_output() (see model/predict.py).
    #   This is good separation — the route doesn't need to know pandas exists.
    #
    # Improvement — data.model_dump() shortcut:
    #   Instead of manually picking fields, you could:
    #   user_df = data.model_dump(include={'bmi','age_group','lifestyle_risk','city_tier','income_lpa','occupation'})
    #   This is equivalent but uses Pydantic's serialization — less error-prone if fields change.

    try:
        prediction = predict_output(user_df)
        # ↑ Calls the inference function from model/predict.py.
        #   Returns a dict like:
        #   {
        #     "predicted_category": "High",
        #     "confidence": 0.8432,
        #     "class_probabilities": {"Low": 0.01, "Medium": 0.15, "High": 0.84}
        #   }

        return JSONResponse(status_code=200, content={'response': prediction})
        # ↑ Wraps prediction in a 'response' key.
        #   Issue: PredictionResponse expects keys at the TOP LEVEL
        #   (predicted_category, confidence, class_probabilities), not nested under 'response'.
        #   Because JSONResponse bypasses response_model, this works without validation error,
        #   but the client receives {'response': {...}} instead of the PredictionResponse shape.
        #
        #   Production fix — return the prediction dict directly:
        #   return prediction
        #   FastAPI will apply response_model=PredictionResponse validation, serialize to JSON,
        #   and send with 200 OK automatically.

    except Exception as e:
        return JSONResponse(status_code=500, content={'error': str(e)})
        # ↑ Catches inference errors. See model/predict.py annotations for what can fail.
        #   Production: log the full traceback, return a generic user-facing message.


# =============================================================================
# LEARNING NOTE: Project Structure — Why This Layout?
# =============================================================================
# This project follows a MODULAR ARCHITECTURE:
#
#   insurance_api/
#   ├── app.py                      ← entry point, routes only
#   ├── model/
#   │   ├── __init__.py
#   │   ├── predict.py              ← model loading + inference logic
#   │   └── model.pkl               ← the trained ML model file
#   ├── schema/
#   │   ├── __init__.py
#   │   ├── user_input.py           ← request validation + feature engineering
#   │   └── prediction_response.py  ← response schema
#   └── config/
#       ├── __init__.py
#       └── city_tier.py            ← city tier lists (data config)
#
# Why separate into packages?
#   ✓ Single Responsibility: each file has one job
#   ✓ Testability: test predict.py independently of app.py
#   ✓ Reusability: UserInput can be imported by other apps/scripts
#   ✓ Readability: a new developer immediately understands what each folder contains
#   ✓ Scalability: add new models in model/, new schemas in schema/ without touching app.py
#
# Compare to ml_prediction_api.py (previous file):
#   Everything in one file → simple but doesn't scale.
#   This structure → production-ready, team-friendly.
#
# The __init__.py files:
#   Each subfolder needs __init__.py for Python to treat it as a package.
#   Can be empty files. Without them: ModuleNotFoundError on import.
#
# =============================================================================
# LEARNING NOTE: What response_model= ACTUALLY does (and the bypass issue)
# =============================================================================
# response_model=PredictionResponse is powerful when used correctly:
#
#   WORKS (response_model validates):
#     return prediction_dict         ← plain dict
#     return prediction_pydantic_obj ← Pydantic object
#
#   BYPASSES response_model:
#     return JSONResponse(...)       ← FastAPI skips validation entirely
#     return Response(...)           ← same bypass
#
# The current code uses JSONResponse → response_model is bypassed.
# The /docs will SHOW PredictionResponse as the documented response,
# but the actual runtime behavior doesn't enforce it.
# This is a common gotcha in FastAPI — the docs lie when JSONResponse is used.
#
# Correct pattern for this route:
#   @app.post('/predict', response_model=PredictionResponse)
#   def predict_premium(data: UserInput):
#       user_df = {...}
#       try:
#           prediction = predict_output(user_df)
#           return prediction           ← let FastAPI serialize via response_model
#       except Exception as e:
#           raise HTTPException(status_code=500, detail=str(e))
# =============================================================================
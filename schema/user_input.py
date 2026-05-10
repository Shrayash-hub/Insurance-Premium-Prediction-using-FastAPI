# =============================================================================
# PROJECT: Insurance Premium Prediction API
# FILE: schema/user_input.py — Request Validation + Feature Engineering
# =============================================================================
# This file is the most important schema in the project.
# It serves TWO roles simultaneously:
#
#   Role 1 — REQUEST VALIDATOR:
#     Ensures all incoming data is correct before it reaches the model.
#     Bad types, out-of-range values, invalid occupations → caught here → 422 response.
#     The ML model NEVER sees invalid data.
#
#   Role 2 — FEATURE ENGINEER:
#     Transforms raw user input → model-ready features using @computed_fields.
#     bmi, age_group, lifestyle_risk, city_tier are computed here — not in app.py.
#
# Improvement over the previous single-file version (ml_prediction_api.py):
#   1. city is now NORMALIZED before validation (field_validator: strip + title case)
#      → "mumbai", "MUMBAI", "  Mumbai  " all become "Mumbai" automatically
#   2. city tier lists are imported from config/city_tier.py
#      → tier data is separated from business logic (cleaner architecture)
#   3. This file is independently testable — import UserInput, create an instance, done
#
# =============================================================================

from pydantic import BaseModel, EmailStr, AnyUrl, Field, computed_field, field_validator
# ↑ EmailStr and AnyUrl are imported but NOT used in this file.
#   This is harmless — unused imports don't cause errors, just minor clutter.
#   Production practice: run a linter (flake8, ruff) to catch and remove unused imports.
#   Clean imports = clear signal of what the file actually uses.

from typing import Annotated, Literal

from config.city_tier import tier_1_cities, tier_2_cities
# ↑ KEY ARCHITECTURAL DECISION: city tier data lives in config/city_tier.py
#   NOT hardcoded in this file (as it was in ml_prediction_api.py).
#
# Why separate config from schema?
#   ✓ Single source of truth: update tier lists in one place, all files benefit
#   ✓ Separation of concerns: UserInput handles validation logic, config handles data
#   ✓ Testability: import city_tier.py directly to test tier lists independently
#   ✓ Non-technical teammates can update city_tier.py without touching validation logic
#
# For this import to work:
#   config/ must be a Python package (needs config/__init__.py)
#   The project must be run from the root directory (insurance_api/)
#   uvicorn must be started from insurance_api/ → correct working directory


class UserInput(BaseModel):
    # ↑ This class is used in app.py as:
    #   def predict_premium(data: UserInput):
    #   FastAPI parses the request JSON, passes it through UserInput validation,
    #   and only calls predict_premium if everything is valid.

    # =========================================================================
    # RAW INPUT FIELDS — What the client sends
    # =========================================================================

    age: Annotated[int, Field(..., gt=0, lt=120, description='Age should be in int type')]
    # ↑ Strictly integer. gt=0 lt=120 = realistic human age range.
    #   Transformed → age_group (young/adult/middle_aged/senior) in computed_field.

    weight: Annotated[float, Field(..., gt=0, description='Weight of the user')]
    # ↑ In kilograms. Combined with height → bmi.

    height: Annotated[float, Field(..., gt=0, lt=2.5, description='Height of the user')]
    # ↑ In METERS. lt=2.5 prevents absurd inputs (170 instead of 1.70).
    #   The most common user mistake: sending height in cm.
    #   Production improvement: add a warning in the description:
    #   description='Height in METERS (e.g., 1.75 for 175cm). NOT in centimeters.'

    income_lpa: Annotated[float, Field(..., gt=0, description='Annual salary of the user in Lpa')]
    # ↑ LPA = Lakhs Per Annum. Passed directly to the model as a feature.
    #   No transformation needed — income is already a numeric feature.

    smoker: Annotated[bool, Field(..., description='Is user a smoker')]
    # ↑ Boolean smoking status — used in lifestyle_risk computed_field.
    #   Pydantic accepts: true/false (JSON), True/False (Python), "true"/"false" (string coercion).

    city: Annotated[str, Field(..., description='City of the user')]
    # ↑ Raw city name string.
    #   IMPORTANT: validated and normalized by the @field_validator below BEFORE
    #   it reaches computed_field city_tier.
    #   So by the time city_tier runs, city is already clean (title-cased, stripped).

    occupation: Annotated[
        Literal['retired', 'freelancer', 'student', 'government_job',
                'business_owner', 'unemployed', 'private_job'],
        Field(..., description='Occupation of the user')
    ]
    # ↑ Literal restricts to exactly these 7 strings — the ones the model was trained on.
    #   Case-sensitive: 'Private_Job' ✗, 'private_job' ✓
    #   Any unlisted value → automatic 422 with clear error message from Pydantic.
    #   This is the cleanest way to prevent "unseen category" errors in the ML pipeline.


    # =========================================================================
    # FIELD VALIDATOR: normalize_city
    # IMPROVEMENT over ml_prediction_api.py — added in this version
    # =========================================================================
    # Problem in the previous version:
    #   city is used for dict lookup: `if self.city in tier_1_cities`
    #   tier_1_cities = ["Mumbai", "Delhi", ...] → title-cased strings
    #   If user sends "mumbai" → "mumbai" NOT in tier_1_cities → city_tier = 3 (wrong!)
    #   This silently produces wrong predictions without any error.
    #
    # Solution — normalize BEFORE the lookup:
    #   "mumbai" → strip() → "mumbai" → .title() → "Mumbai" → matches tier_1_cities ✓
    #   "DELHI " → strip() → "DELHI"  → .title() → "Delhi"  → matches tier_1_cities ✓
    #   " Pune"  → strip() → "Pune"   → .title() → "Pune"   → matches tier_1_cities ✓
    #
    # Execution order matters:
    #   field_validator runs BEFORE computed_fields.
    #   So city is normalized → THEN city_tier reads the normalized city.
    #   This is the correct order. Pydantic guarantees this.
    #
    # .strip() → removes leading/trailing whitespace
    # .title() → capitalizes first letter of each word: "new delhi" → "New Delhi"
    #            Also handles: "MUMBAI" → "Mumbai", "mumbai" → "Mumbai"
    # =========================================================================

    @field_validator('city')
    @classmethod
    def normalize_city(cls, v: str) -> str:
        # ↑ `v` = the raw city string from the client input.
        #   Type annotation `v: str` is informational — Pydantic has already confirmed
        #   it's a string (type check ran before this validator).
        v = v.strip().title()
        # ↑ Chain: strip whitespace first, then title-case.
        #   Order matters: "  new delhi  ".strip() → "new delhi" → .title() → "New Delhi"
        #   If we title()-first: "  new delhi  ".title() → "  New Delhi  " → .strip() → "New Delhi"
        #   Both orders give the same result here, but strip-first is more conventional.
        return v
        # ↑ Returning the normalized value. This becomes the stored value for `city`.
        #   When city_tier later does `if self.city in tier_1_cities` → uses "Mumbai" not "mumbai".


    # =========================================================================
    # COMPUTED FIELD 1: bmi
    # Body Mass Index — derived from weight and height
    # =========================================================================
    # Same formula as ml_prediction_api.py. See that file for full explanation.
    # Note: no round() here — raw float passed to the model.
    # bmi is also used by lifestyle_risk below — Pydantic computes in declaration order.
    # =========================================================================

    @computed_field
    @property
    def bmi(self) -> float:
        return self.weight / (self.height ** 2)


    # =========================================================================
    # COMPUTED FIELD 2: lifestyle_risk
    # Categorical risk level from smoking + obesity status
    # =========================================================================
    # Uses self.bmi (computed above) — demonstrates computed_field chaining.
    # "high" / "medium" / "low" — these strings must match training data exactly.
    # =========================================================================

    @computed_field
    @property
    def lifestyle_risk(self) -> str:
        if self.smoker and self.bmi > 30:
            return "high"
        elif self.smoker or self.bmi > 27:
            return "medium"
        else:
            return "low"


    # =========================================================================
    # COMPUTED FIELD 3: age_group
    # Age bucketing: continuous int → categorical string
    # =========================================================================
    # young / adult / middle_aged / senior — must match training categories exactly.
    # =========================================================================

    @computed_field
    @property
    def age_group(self) -> str:
        if self.age < 25:
            return "young"
        elif self.age < 45:
            return "adult"
        elif self.age < 60:
            return "middle_aged"
        return "senior"


    # =========================================================================
    # COMPUTED FIELD 4: city_tier
    # City string → tier integer via lookup in config/city_tier.py
    # =========================================================================
    # Uses the imported tier lists. Works correctly because:
    #   normalize_city (field_validator) runs FIRST → city is already clean
    #   city_tier (computed_field) runs AFTER → sees "Mumbai" not "mumbai"
    #
    # Fallback: any unknown city → tier 3 (never crashes on unknown input).
    # =========================================================================

    @computed_field
    @property
    def city_tier(self) -> int:
        if self.city in tier_1_cities:
            return 1
        elif self.city in tier_2_cities:
            return 2
        else:
            return 3
        # ↑ tier_1_cities and tier_2_cities are imported from config/city_tier.py.
        #   The `in` operator works on both lists and sets.
        #   If city_tier.py defines them as sets (recommended for performance),
        #   lookup is O(1). As lists, it's O(n).


# =============================================================================
# LEARNING NOTE: Full Validation + Engineering Execution Order
# =============================================================================
# When FastAPI calls UserInput(**request_body) for a POST /predict request:
#
#   Step 1: Type validation for each raw field
#     age → int? ✓   weight → float? ✓   occupation → in Literal? ✓
#
#   Step 2: Field constraints
#     age: gt=0, lt=120 ✓   height: gt=0, lt=2.5 ✓
#
#   Step 3: field_validator (mode='after', default)
#     normalize_city: "mumbai".strip().title() → "Mumbai"
#
#   Step 4: computed_fields (in declaration order)
#     bmi            = weight / height²             → e.g., 24.49
#     lifestyle_risk = based on smoker + bmi        → e.g., "low"
#     age_group      = based on age                 → e.g., "adult"
#     city_tier      = "Mumbai" in tier_1_cities    → 1
#
#   Step 5: route function receives fully prepared `data: UserInput` object
#     data.bmi, data.age_group, data.city_tier, etc. all ready to use.
#
# If ANY step raises ValidationError → FastAPI returns 422 automatically.
# The route function is never called with invalid data.
#
# =============================================================================
# LEARNING NOTE: This file vs. the previous ml_prediction_api.py version
# =============================================================================
# ml_prediction_api.py (single file):
#   - City tier lists hardcoded in the same file
#   - No city normalization → "mumbai" silently becomes tier 3
#   - Model loading, routes, schema, feature engineering all in one file
#
# user_input.py (this file, modular project):
#   + City normalization via field_validator → "mumbai" correctly becomes tier 1
#   + Tier lists imported from config/ → single source of truth
#   + This file is independently testable (no FastAPI dependency needed to test it)
#   + Unused imports (EmailStr, AnyUrl) → minor cleanup opportunity
#
# Testing this file standalone (no server needed):
#   from schema.user_input import UserInput
#   user = UserInput(age=32, weight=75, height=1.75, income_lpa=12.5,
#                    smoker=False, city='mumbai', occupation='private_job')
#   print(user.city)         # → "Mumbai"    (normalized by field_validator)
#   print(user.bmi)          # → 24.49...
#   print(user.city_tier)    # → 1           (Mumbai is tier 1)
#   print(user.age_group)    # → "adult"
#   print(user.lifestyle_risk) # → "low"
# =============================================================================

# ==========================================
# 1. IMPORT DEPENDENCIES
# ==========================================

import joblib

# FastAPI: web framework for building HTTP APIs
from fastapi import FastAPI

# BaseModel: defines structured data schemas
# Field: defines validation constraints
from pydantic import BaseModel, Field


# ==========================================
# 2. INITIALIZE APPLICATION
# ==========================================

# Create the FastAPI application instance.
# This object manages routes and application behavior.
app = FastAPI()


# ==========================================
# 3. LOAD TRAINED ML MODEL
# ==========================================

# Read the serialized ML pipeline from disk.
# The resulting Python object stays in this
# process's memory for reuse across requests.
pipeline = joblib.load("model.joblib")


# ==========================================
# 4. DEFINE INPUT SCHEMA
# ==========================================

class FlowerRequest(BaseModel):

    # Each field must be a positive,
    # finite floating-point number.

    sepal_length: float = Field(
        gt=0,
        allow_inf_nan=False
    )

    sepal_width: float = Field(
        gt=0,
        allow_inf_nan=False
    )

    petal_length: float = Field(
        gt=0,
        allow_inf_nan=False
    )

    petal_width: float = Field(
        gt=0,
        allow_inf_nan=False
    )


# ==========================================
# 5. DEFINE OUTPUT SCHEMA
# ==========================================

class PredictionResponse(BaseModel):

    # The API must return a species string.
    species: str


# ==========================================
# 6. DEFINE HTTP ENDPOINT
# ==========================================

@app.post(
    "/predict",
    response_model=PredictionResponse
)

def predict(flower: FlowerRequest):

    # ======================================
    # 7. EXTRACT MODEL FEATURES
    # ======================================

    # Extract the four validated measurements.
    # Preserve the exact feature order used
    # when training the model.

    row = [
        flower.sepal_length,
        flower.sepal_width,
        flower.petal_length,
        flower.petal_width,
    ]

    # ======================================
    # 8. RUN MODEL INFERENCE
    # ======================================

    # [row] creates a 2D input:
    # one sample containing four features.
    #
    # predict() returns predictions for all
    # submitted samples.
    #
    # [0] extracts the first prediction.

    species = pipeline.predict([row])[0]

    # ======================================
    # 9. RETURN API RESPONSE
    # ======================================

    # Convert the prediction to a string.
    # Return a Python dictionary.
    # FastAPI validates and serializes it
    # into an HTTP JSON response.

    return {"species": str(species)}

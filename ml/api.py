from fastapi import FastAPI
import joblib 
from pydantic import BaseModel, Field # Contract, Input Validation

app = FastAPI() # create Main Object has all configurations

# NO TRAINING!, Cost!!!!!
pipeline = joblib.load("model.joblib")



# Clients will send tons if requests to use our model


# 1. Validating DATA, protect model get midealing/incorrect data (Contracts)


# Contract Request, impose structure and value constraints 
class FlowerRequest(BaseModel):  
    sepal_length: float = Field(gt=0, allow_inf_nan=False)
    sepal_width:  float = Field(gt=0, allow_inf_nan=False)
    petal_length: float = Field(gt=0, allow_inf_nan=False)
    petal_width:  float = Field(gt=0, allow_inf_nan=False)


# Contract Response, Response Model Response Schema
class FlowerResponse(BaseModel):
    species: str


# 2. Expose Model to the World, (POST /predict): endpoint

@app.post('/predict', response_model=FlowerResponse) # Routing, HTTP Method, Response Model.  Endpoint POST /predict
def predict(flower: FlowerRequest):
    row = [
        flower.sepal_length,
        flower.sepal_width,
        flower.petal_length,
        flower.petal_width
    ]

    species = pipeline.predict([row])[0] # 'setosa'

    return {"species": species}





# How to make our computer act as a server ? uvicorn


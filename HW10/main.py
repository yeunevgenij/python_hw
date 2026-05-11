import joblib
import uvicorn

import pandas as pd
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import os
from src.utils import prepare_data, train_model, read_model

model_path = 'model_fitted.pkl'

if not os.path.exists(model_path):
        train_data = prepare_data()
        train_data.to_csv('data.csv')
        train_model(train_data)

model = read_model('model_fitted.pkl')

app = FastAPI()

with open("model_fitted.pkl", 'rb') as file:
    model = joblib.load(file)


class ModelRequestData(BaseModel):
    total_square: float
    floor: int


class Result(BaseModel):
    result: float


@app.get("/health")
def health():
    return JSONResponse(content={"message": "It's alive!"}, status_code=200)

@app.get("/predict_get",  response_model=Result)
def predict_get(
    total_square: float,
    floor: int
):
    input_data = {
        "total_square": total_square,
        "floor": floor
    }
    input_df = pd.DataFrame(input_data, index=[0])
    result = model.predict(input_df)[0]
    return {"result": result}

@app.post("/predict_post", response_model=Result)
def preprocess_data(data: ModelRequestData):
    input_data = data.model_dump()
    input_df = pd.DataFrame(input_data, index=[0])
    result = model.predict(input_df)[0]
    return Result(result=result)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
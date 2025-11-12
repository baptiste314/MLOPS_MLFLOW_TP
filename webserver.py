import numpy as np
import pandas as pd
import mlflow
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.preprocessing import OneHotEncoder
import os
import random



class PredictRequest(BaseModel):
    player_positions : str
    overall : int
    potential : int
    age : int

class UpdateRequest(BaseModel):
    version : int


app = FastAPI()

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI"))

CANARY_PROBA = 0.9

model = mlflow.sklearn.load_model(f"models:/tracking-fc26/latest")
next_model = mlflow.sklearn.load_model(f"models:/tracking-fc26/latest")

encoder = OneHotEncoder(handle_unknown="ignore")
encoder.fit(np.array(['CAM','CM','CDM','RB','LB','ST','RM','LM','RW','LW','CB','GK']).reshape(-1, 1))


@app.post("/predict/")
def predict(request : PredictRequest):
    dumped = request.model_dump()
    
    input_df = pd.DataFrame(data=[dumped.values()], columns=dumped.keys())

    encoded_pos = encoder.transform(input_df[["player_positions"]]).toarray()
    encoded_pos_df = pd.DataFrame(encoded_pos, columns=encoder.get_feature_names_out(["player_positions"]))

    final_df = pd.merge(input_df.drop(["player_positions"], axis=1), encoded_pos_df, left_index=True, right_index=True)

    if random.random() < CANARY_PROBA:
        return {"prediction" : float(np.expm1(model.predict(final_df)))}
    else:
        return {"prediction" : float(np.expm1(next_model.predict(final_df)))}

@app.post("/update-model/")
def update(request : UpdateRequest):
    global next_model
    next_model = mlflow.sklearn.load_model(f"models:/tracking-fc26/{request.version}")


@app.post("/accept-next-model/")
def accept_next_model():
    global model, next_model
    model = next_model
    return {"status": "success"}
import kagglehub
from kagglehub import KaggleDatasetAdapter
import os

file_path = "FC26_20250921.csv"

df = kagglehub.load_dataset(
  KaggleDatasetAdapter.PANDAS,
  "rovnez/fc-26-fifa-26-player-data",
  file_path,
)


from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np
from sklearn.preprocessing import OneHotEncoder
import pandas as pd

encoder = OneHotEncoder(handle_unknown="ignore")

y = np.log1p(df["value_eur"])

X = df[["player_positions", "overall", "potential", "age"]]

players_positions = df["player_positions"].str.split(",").str[0].str.strip()
print(players_positions.unique())
players_positions_encoded = encoder.fit_transform(players_positions.values.reshape(-1, 1)).toarray()

players_positions_encoded_df = pd.DataFrame(players_positions_encoded, columns=encoder.get_feature_names_out(["player_positions"]))

X = X.drop(["player_positions"], axis=1)
X = X.merge(players_positions_encoded_df, left_index=True, right_index=True)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


params = {
    "n_estimators": 200,
    "max_depth": 25,
    "min_samples_leaf": 5,   
    "random_state": 42      
}



import mlflow
from mlflow.models import infer_signature

mlflow.set_tracking_uri(uri="http://localhost:8080")

mlflow.set_experiment("MLflow FC26")

with mlflow.start_run():
    mlflow.log_params(params)


    rf = RandomForestRegressor(**params)
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(np.expm1(y_test), np.expm1(y_pred))
    mae = mean_absolute_error(np.expm1(y_test), np.expm1(y_pred))


    metrics = {
        "r2" : r2,
        "mae" : mae,
        "mse" : mse
    }
    mlflow.log_metrics(metrics)

    signature = infer_signature(X_train, rf.predict(X_train))

    model_info = mlflow.sklearn.log_model(
        sk_model=rf,
        name="fc26_model",
        signature=signature,
        input_example=X_train,
        registered_model_name="tracking-fc26",
    )

    mlflow.set_logged_model_tags(
        model_info.model_id, {"Training Info": "Basic RF model for FC26 data"}
    )
import pandas as pd
import yaml
import joblib
import os

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def train():
    config = load_config()
    path = config["data"]["split_data_path"]

    X_train = pd.read_csv(f"{path}/X_train.csv")
    y_train = pd.read_csv(f"{path}/y_train.csv").squeeze()

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    pipeline.fit(X_train, y_train)

    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, config["model"]["model_path"])

    print("✅ Model trained & saved")

if __name__ == "__main__":
    train()
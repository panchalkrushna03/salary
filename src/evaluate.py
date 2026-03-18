import pandas as pd
import yaml
import joblib
from sklearn.metrics import r2_score, mean_absolute_error

def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def evaluate():
    config = load_config()
    path = config["data"]["split_data_path"]

    X_test = pd.read_csv(f"{path}/X_test.csv")
    y_test = pd.read_csv(f"{path}/y_test.csv").squeeze()

    model = joblib.load(config["model"]["model_path"])

    preds = model.predict(X_test)

    print("R2:", r2_score(y_test, preds))
    print("MAE:", mean_absolute_error(y_test, preds))

if __name__ == "__main__":
    evaluate()
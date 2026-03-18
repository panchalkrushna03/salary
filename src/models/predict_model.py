import joblib
import pandas as pd
import yaml

def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def predict(input_data):
    config = load_config()

    model = joblib.load(config["model"]["model_path"])

    # ⚠️ INPUT MUST MATCH ENCODED FORMAT
    df = pd.DataFrame([input_data])

    return model.predict(df)

# ❗ You cannot pass raw categorical input here now
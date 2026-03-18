from fastapi import FastAPI
import joblib
import pandas as pd
import yaml

# Initialize app
app = FastAPI(title="Salary Prediction API")

# Load config
def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

config = load_config()

# Load model
model = joblib.load(config["model"]["model_path"])


# Home route
@app.get("/")
def home():
    return {"message": "Salary Prediction API is running 🚀"}


# Prediction route
@app.post("/predict")
def predict(data: dict):
    """
    Input must be encoded features (same as training columns)
    """

    try:
        df = pd.DataFrame([data])

        prediction = model.predict(df)

        return {
            "prediction": float(prediction[0])
        }

    except Exception as e:
        return {
            "error": str(e)
        }
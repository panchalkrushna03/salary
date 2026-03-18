import pandas as pd
import yaml
import os
from sklearn.model_selection import train_test_split

def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def split_data():
    config = load_config()

    df = pd.read_csv(config["data"]["processed_data_path"])
    target = config["salary"]

    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config["test_size"],
        random_state=config["random_state"]
    )

    os.makedirs(config["data"]["split_data_path"], exist_ok=True)

    X_train.to_csv("data/split/X_train.csv", index=False)
    X_test.to_csv("data/split/X_test.csv", index=False)
    y_train.to_csv("data/split/y_train.csv", index=False)
    y_test.to_csv("data/split/y_test.csv", index=False)

    print("✅ Split saved")

if __name__ == "__main__":
    split_data()
import pandas as pd
import yaml
import os
from sklearn.preprocessing import OneHotEncoder

def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def preprocess():
    config = load_config()

    df = pd.read_csv(config["data"]["raw_data_path"])

    target = config["target_column"]

    # Split X and y
    X = df.drop(columns=[target])
    y = df[target]

    # Categorical columns
    cat_cols = [
        "job_title", "education_level", "industry",
        "company_size", "location", "remote_work"
    ]

    # Numerical columns
    num_cols = [
        "experience_years", "skills_count", "certifications"
    ]

    # OneHotEncoding
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    X_cat = encoder.fit_transform(X[cat_cols])
    X_cat_df = pd.DataFrame(X_cat, columns=encoder.get_feature_names_out(cat_cols))

    # Combine numerical + encoded categorical
    X_final = pd.concat(
        [X[num_cols].reset_index(drop=True), X_cat_df],
        axis=1
    )

    # Add target back
    final_df = pd.concat([X_final, y.reset_index(drop=True)], axis=1)

    os.makedirs("data/processed", exist_ok=True)
    final_df.to_csv(config["data"]["processed_data_path"], index=False)

    print("✅ Encoding + preprocessing done")

if __name__ == "__main__":
    preprocess()
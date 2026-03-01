# src/models/train.py
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier
import joblib
import numpy as np
from src.utils import set_seed

def train(data_path, out_path, random_state=42):
    set_seed(random_state)
    df = pd.read_csv(data_path)
    if 'label' not in df.columns:
        raise ValueError("Processed CSV must contain 'label' column")

    # Drop non-feature columns
    cols_to_drop = ['input_type', 'file_path']
    feature_cols = [col for col in df.columns if col not in cols_to_drop + ['label']]

    X = df[feature_cols]
    y = df['label']

    # Handle missing values (NaN from different feature types)
    X = X.fillna(0)  # Fill NaN with 0 for features not applicable to input type

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    model = XGBClassifier(eval_metric="logloss", use_label_encoder=False, random_state=random_state)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    print("Classification report:\n", classification_report(y_test, preds))
    try:
        print("ROC AUC:", roc_auc_score(y_test, probs))
    except Exception:
        pass

    # Save both model and feature list so app can require the same columns
    bundle = {"model": model, "features": X.columns.tolist()}
    joblib.dump(bundle, out_path)
    print(f"Saved model bundle to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="processed CSV path")
    parser.add_argument("--out", required=True, help="output model path (.joblib)")
    args = parser.parse_args()
    train(args.data, args.out)

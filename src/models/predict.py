# src/models/predict.py
import argparse
import pandas as pd
import joblib

def predict(model_path, input_csv, out_csv=None):
    bundle = joblib.load(model_path)
    model = bundle['model']
    features = bundle['features']

    data = pd.read_csv(input_csv)
    missing = [f for f in features if f not in data.columns]
    if missing:
        raise ValueError(f"Input CSV missing required features: {missing}")

    X = data[features]
    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1]

    data['pred'] = preds
    data['prob_asd'] = probs
    print(data[['pred', 'prob_asd']].head())
    if out_csv:
        data.to_csv(out_csv, index=False)
        print(f"Saved predictions to {out_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=False)
    args = parser.parse_args()
    predict(args.model, args.input, args.out)

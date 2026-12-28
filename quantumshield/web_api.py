"""Run: uvicorn web_api:app. Adds read-only UI endpoints to serve_api."""
import csv
import numpy as np
from data_and_baselines import *
from serve_api import app

@app.get("/results")
def results():
    with open("results.csv") as f:
        return list(csv.DictReader(f))

@app.get("/examples")
def examples():
    X, y, source = load_fraud_dataset(data_path=DEFAULT_DATA_PATH, random_state=RANDOM_STATE)
    _, Xt, _, yt, _ = prepare_stratified_splits(X, y, test_size=0.2, random_state=RANDOM_STATE)
    Xt, yt = np.asarray(Xt), np.asarray(yt)
    p = app.state.bundle.stage1_clf.predict_proba(Xt)[:, 1]
    fraud = np.where(yt == 1)[0][np.argmax(p[yt == 1])]
    gray = abs(p - 0.5)
    gray[fraud] = np.inf
    picks = {"Legitimate": np.argmin(p), "Suspicious": np.argmin(gray), "Fraudulent": fraud}
    return {"source": str(source), "items": {k: Xt[i].tolist() for k, i in picks.items()}}

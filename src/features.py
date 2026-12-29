import pandas as pd
from sklearn.preprocessing import StandardScaler

TARGET = "Class"
RAW_FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

def load_dataset(path: str):
    df = pd.read_csv(path)
    required = set(RAW_FEATURES + [TARGET])
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    df = df[RAW_FEATURES + [TARGET]].dropna()
    X = df[RAW_FEATURES].astype("float32")
    y = df[TARGET].astype("int64")
    if set(y.unique()) - {0, 1}:
        raise ValueError("Class must contain only 0 (legitimate) and 1 (fraud).")
    return X, y

def fit_scaler(X_train: pd.DataFrame):
    scaler = StandardScaler()
    scaler.fit(X_train[["Time", "Amount"]])
    return scaler

def transform_features(X: pd.DataFrame, scaler: StandardScaler):
    result = X.copy()
    result[["Time", "Amount"]] = scaler.transform(result[["Time", "Amount"]])
    return result.astype("float32")

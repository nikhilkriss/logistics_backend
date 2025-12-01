import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score
import os

DATA_PATH = "data.csv"
MODEL_PATH = "models/xgboost_model.pkl"
ENCODER_PATH = "models/repair_label_encoder.pkl"


# -------------------------------------------------------
# 1. LOAD DATA
# -------------------------------------------------------
def load_data(path):
    df = pd.read_csv(path)

    # Standardize column names if needed
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    return df


# -------------------------------------------------------
# 2. CLEAN DATA + REMOVE RARE LABELS
# -------------------------------------------------------
def clean_data(df):
    # Remove repair types that appear < 2 times
    counts = df["repair_type"].value_counts()
    valid_types = counts[counts >= 2].index

    df = df[df["repair_type"].isin(valid_types)]
    df = df.reset_index(drop=True)

    print(f"Remaining repair types: {list(df['repair_type'].unique())}")
    return df


# -------------------------------------------------------
# 3. PREPROCESSING
# -------------------------------------------------------
def preprocess(df):
    label_encoder = LabelEncoder()
    df["repair_type_encoded"] = label_encoder.fit_transform(df["repair_type"])

    X = df.drop(["repair_type", "repair_type_encoded"], axis=1)
    y = df["repair_type_encoded"]

    # Ensure no non-numeric columns remain
    for col in X.columns:
        if X[col].dtype == "object":
            X[col] = X[col].astype("category").cat.codes

    return X, y, label_encoder


# -------------------------------------------------------
# 4. TRAIN MODEL
# -------------------------------------------------------
def train_model(X_train, y_train):
    model = XGBClassifier(
        objective="multi:softmax",
        num_class=len(y_train.unique()),
        eval_metric="mlogloss",
        learning_rate=0.1,
        max_depth=6,
        n_estimators=200,
        subsample=0.8,
        colsample_bytree=0.8,
    )

    model.fit(X_train, y_train)
    return model


# -------------------------------------------------------
# 5. EVALUATE MODEL
# -------------------------------------------------------
def evaluate(model, X_test, y_test, label_encoder):
    y_pred = model.predict(X_test)

    print("\n=== MODEL ACCURACY ===")
    print(accuracy_score(y_test, y_pred))

    print("\n=== CLASSIFICATION REPORT ===")
    


# -------------------------------------------------------
# 6. SAVE MODEL + ENCODER
# -------------------------------------------------------
def save(model, encoder):
    os.makedirs("models", exist_ok=True)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(encoder, ENCODER_PATH)

    print(f"\nModel saved to {MODEL_PATH}")
    print(f"Label encoder saved to {ENCODER_PATH}")
    


# -------------------------------------------------------
# MAIN PIPELINE
# -------------------------------------------------------
if __name__ == "__main__":
    print("Loading dataset...")
    df = load_data(DATA_PATH)

    print("Cleaning dataset...")
    df = clean_data(df)

    print("Preprocessing data...")
    X, y, label_encoder = preprocess(df)

    print("Splitting training/test sets (stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Training XGBoost model...")
    model = train_model(X_train, y_train)

    print("Evaluating model...")
    evaluate(model, X_test, y_test, label_encoder)

    print("Saving model + encoder...")
    save(model, label_encoder)

    print("\nTraining complete.")

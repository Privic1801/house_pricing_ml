import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib

# ---------- Paths and constants ----------
DATA_DIR = Path("data")
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
MODEL_PATH = Path("model.joblib")
SUBMISSION_PATH = Path("submission.csv")

TARGET_COL = "SalePrice"


def load_data():
    """Load train and test CSV files and split X, y."""
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    # Target
    y = train_df[TARGET_COL]
    X = train_df.drop(columns=[TARGET_COL])

    # Drop Id from features (we don't use it for training)
    if "Id" in X.columns:
        X = X.drop(columns=["Id"])
    test_ids = test_df["Id"]
    X_test = test_df.drop(columns=["Id"])

    return X, y, X_test, test_ids


def build_preprocessor(X: pd.DataFrame):
    """Create preprocessing for numeric & categorical columns."""
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return preprocessor, numeric_features, categorical_features


def build_model(preprocessor):
    """Create the full model pipeline."""
    model = RandomForestRegressor(
        n_estimators=400,
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    return pipeline


def train_and_evaluate():
    print("📂 Loading data...")
    X, y, X_test, test_ids = load_data()

    print("🧱 Building preprocessor...")
    preprocessor, num_cols, cat_cols = build_preprocessor(X)

    print("🧠 Building model...")
    pipeline = build_model(preprocessor)

    print("✂️ Splitting train/validation...")
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("🏃 Training model...")
    pipeline.fit(X_train, y_train)

    print("🔍 Evaluating model (log-RMSE)...")
    preds_valid = pipeline.predict(X_valid)

    # Kaggle metric: RMSE between log1p(predictions) and log1p(actual)
    mse = mean_squared_error(
        np.log1p(y_valid),
        np.log1p(preds_valid)
    )
    log_rmse = np.sqrt(mse)
    print(f"✅ Validation log-RMSE: {log_rmse:.4f}")


    print("🔁 Training on FULL training data...")
    pipeline.fit(X, y)

    # Save model artifact
    artifact = {
        "model": pipeline,
        "feature_columns": X.columns.tolist(),
        "target_col": TARGET_COL,
        "log_rmse": float(log_rmse),
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"💾 Model saved to: {MODEL_PATH.resolve()}")

    # Create submission file for Kaggle-style evaluation
    print("📄 Generating submission.csv...")
    X_test_aligned = X_test.reindex(columns=artifact["feature_columns"])
    test_preds = pipeline.predict(X_test_aligned)

    submission = pd.DataFrame(
        {"Id": test_ids, "SalePrice": test_preds}
    )
    submission.to_csv(SUBMISSION_PATH, index=False)
    print(f"📄 Submission file saved to: {SUBMISSION_PATH.resolve()}")


if __name__ == "__main__":
    train_and_evaluate()

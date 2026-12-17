"""
train_model.py
--------------
Beginner-friendly training script for the House Price Prediction System.

What this script does step by step:
1. Loads the Housing.csv dataset and cleans it (drops Id, checks missing values & duplicates).
2. Separates features (X) and target (Price -> y).
3. Builds a scikit-learn preprocessing pipeline (median imputation + scaling for numbers,
   most-frequent imputation + one-hot encoding for categories).
4. Splits data into 80% training and 20% testing sets.
5. Trains two regression models: Linear Regression and Random Forest Regressor.
6. Evaluates both models using R2 Score, MAE, and RMSE on the test set.
7. Selects the better-performing model based on test R2 / RMSE.
8. Saves the winning pipeline and evaluation metadata to model.pkl using Joblib.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Paths relative to this file so the script works from any working directory
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Housing.csv"
MODEL_PATH = BASE_DIR / "model.pkl"

NUMERIC_FEATURES = ["Area", "Bedrooms", "Bathrooms", "Floors", "YearBuilt"]
CATEGORICAL_FEATURES = ["Location", "Condition", "Garage"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "Price"


def load_and_clean_data(csv_path: Path) -> tuple[pd.DataFrame, dict]:
    """Load the dataset, inspect quality, and return a cleaned DataFrame + summary."""
    raw_df = pd.read_csv(csv_path)

    # Record initial inspection facts before cleaning
    initial_rows, initial_cols = raw_df.shape
    missing_before = raw_df.isnull().sum().to_dict()
    duplicates_before = int(raw_df.duplicated().sum())

    # Remove exact duplicate rows if any exist
    cleaned_df = raw_df.drop_duplicates().copy()

    # Drop the 'Id' column because it is only a row identifier, not a house property
    if "Id" in cleaned_df.columns:
        cleaned_df = cleaned_df.drop(columns=["Id"])

    # Drop rows where the target 'Price' itself is missing (cannot train on unknown target)
    cleaned_df = cleaned_df.dropna(subset=[TARGET_COLUMN])

    cleaning_summary = {
        "initial_rows": initial_rows,
        "initial_cols": initial_cols,
        "final_rows": len(cleaned_df),
        "final_cols": cleaned_df.shape[1],
        "missing_before": missing_before,
        "duplicates_removed": duplicates_before,
        "dropped_columns": ["Id"] if "Id" in raw_df.columns else [],
    }
    return cleaned_df, cleaning_summary


def build_preprocessor() -> ColumnTransformer:
    """Create a ColumnTransformer that handles both numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    return preprocessor


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """Calculate R2 Score, MAE, and RMSE."""
    r2 = float(r2_score(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "r2": r2,
        "mae": mae,
        "rmse": rmse,
    }


def extract_feature_importance(pipeline: Pipeline, model_name: str) -> pd.DataFrame:
    """Extract interpretable feature weights or importances from a fitted pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]
    feature_names = preprocessor.get_feature_names_out()
    clean_names = [name.replace("num__", "").replace("cat__", "") for name in feature_names]

    if model_name == "Linear Regression":
        values = np.abs(regressor.coef_)
        raw_values = regressor.coef_
        importance_df = pd.DataFrame(
            {
                "Feature": clean_names,
                "Importance": values,
                "RawCoefficient": raw_values,
            }
        )
    else:
        values = regressor.feature_importances_
        importance_df = pd.DataFrame(
            {
                "Feature": clean_names,
                "Importance": values,
            }
        )

    return importance_df.sort_values(by="Importance", ascending=False).reset_index(drop=True)


def train_and_save_model() -> dict:
    """Run the full ML training workflow and save the best model bundle to disk."""
    print("Step 1: Loading and cleaning dataset...")
    df, cleaning_summary = load_and_clean_data(DATA_PATH)
    print(f"Dataset shape after cleaning: {df.shape}")

    X = df[ALL_FEATURES]
    y = df[TARGET_COLUMN]

    print("Step 2: Splitting dataset into training (80%) and testing (20%) sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    print(f"Training rows: {len(X_train)}, Testing rows: {len(X_test)}")

    # Define the two required models, each wrapped in a Pipeline with identical preprocessing
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        ),
    }

    trained_pipelines = {}
    metrics_by_model = {}
    predictions_by_model = {}
    feature_importances = {}

    print("Step 3: Training and evaluating models...")
    for model_name, estimator in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)

        train_preds = pipeline.predict(X_train)
        test_preds = pipeline.predict(X_test)

        train_metrics = evaluate_predictions(y_train, train_preds)
        test_metrics = evaluate_predictions(y_test, test_preds)

        trained_pipelines[model_name] = pipeline
        metrics_by_model[model_name] = {
            "train": train_metrics,
            "test": test_metrics,
        }
        predictions_by_model[model_name] = test_preds.tolist()
        feature_importances[model_name] = extract_feature_importance(
            pipeline, model_name
        ).to_dict(orient="records")

        print(
            f"  {model_name} -> "
            f"Test R2: {test_metrics['r2']:.4f}, "
            f"Test MAE: {test_metrics['mae']:,.2f}, "
            f"Test RMSE: {test_metrics['rmse']:,.2f}"
        )

    # Select the better model based on highest Test R2 Score (equivalently lowest Test RMSE)
    best_model_name = max(
        metrics_by_model.keys(),
        key=lambda name: metrics_by_model[name]["test"]["r2"],
    )
    best_pipeline = trained_pipelines[best_model_name]
    print(f"\nSelected Best Model: {best_model_name}")

    # Store input metadata so the Streamlit UI always matches the dataset bounds
    categorical_options = {
        col: sorted(df[col].dropna().unique().tolist())
        for col in CATEGORICAL_FEATURES
    }
    numeric_ranges = {
        col: {
            "min": int(df[col].min()),
            "max": int(df[col].max()),
            "median": int(df[col].median()),
        }
        for col in NUMERIC_FEATURES
    }

    model_bundle = {
        "model": best_pipeline,
        "all_models": trained_pipelines,
        "best_model_name": best_model_name,
        "metrics": metrics_by_model,
        "feature_columns": ALL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target_column": TARGET_COLUMN,
        "categorical_options": categorical_options,
        "numeric_ranges": numeric_ranges,
        "cleaning_summary": cleaning_summary,
        "split_info": {
            "train_size": len(X_train),
            "test_size": len(X_test),
            "test_ratio": 0.20,
            "random_state": 42,
        },
        "y_test": y_test.tolist(),
        "test_predictions": predictions_by_model,
        "feature_importances": feature_importances,
    }

    joblib.dump(model_bundle, MODEL_PATH)
    print(f"Saved trained model bundle to: {MODEL_PATH}")
    return model_bundle


if __name__ == "__main__":
    train_and_save_model()

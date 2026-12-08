import os
import warnings
from contextlib import asynccontextmanager
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn.compose._column_transformer as _ct
from fastapi import FastAPI, HTTPException
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.preprocessing import OrdinalEncoder
from app.schemas import (
    BatchFraudRequest,
    BatchFraudResponse,
    FraudApplicationRequest,
    FraudPredictionResponse,
    RiskFactor,
)

# Compatibility shim for unpickling ColumnTransformer saved in scikit-learn 1.6.x
# when running on scikit-learn >= 1.7 (where _RemainderColsList was removed).
if not hasattr(_ct, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass

    _ct._RemainderColsList = _RemainderColsList

MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/fraud_model.joblib"))
model_state: dict = {}


def _rebuild_compatible_preprocessor(
    old_preprocessor: ColumnTransformer, transformed_names: list[str]
) -> ColumnTransformer:
    """Rebuilds the preprocessor in the active scikit-learn version using the exact
    category order learned during Kaggle training."""
    old_encoder = old_preprocessor.named_transformers_["cat"]
    categories = [np.asarray(cats) for cats in old_encoder.categories_]
    n_cat = len(categories)
    cat_cols = transformed_names[:n_cat]
    num_cols = transformed_names[n_cat:]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(
                    categories=categories,
                    handle_unknown="use_encoded_value",
                    unknown_value=np.nan,
                    encoded_missing_value=np.nan,
                ),
                cat_cols,
            ),
            ("num", "passthrough", num_cols),
        ],
        remainder="drop",
    )

    dummy_row = {col: [cats[0]] for col, cats in zip(cat_cols, categories)}
    for col in num_cols:
        dummy_row[col] = [0.0]
    preprocessor.fit(pd.DataFrame(dummy_row))
    return preprocessor


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model artifact not found at {MODEL_PATH.resolve()}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        artifact = joblib.load(MODEL_PATH)

    raw_pipeline = artifact["pipeline"]
    transformed_names = artifact["transformed_feature_names"]

    model_state["preprocessor"] = _rebuild_compatible_preprocessor(
        raw_pipeline.named_steps["preprocessor"], transformed_names
    )
    model_state["classifier"] = raw_pipeline.named_steps["classifier"]
    model_state["feature_columns"] = artifact["feature_columns"]
    model_state["transformed_feature_names"] = transformed_names
    model_state["optimal_threshold"] = artifact["optimal_threshold"]
    model_state["metrics"] = artifact.get("metrics", {})
    model_state["version"] = artifact.get("model_version", "1.0.0")
    yield
    model_state.clear()


app = FastAPI(
    title="Bank Account Fraud Detection API",
    description="Real-time imbalanced fraud scoring with LightGBM and per-request TreeSHAP explanations.",
    version="1.0.0",
    lifespan=lifespan,
)


def _assign_risk_tier(prob: float, threshold: float) -> str:
    if prob >= threshold:
        return "HIGH"
    if prob >= threshold * 0.5:
        return "MEDIUM"
    return "LOW"


def _score_applications(records: list[dict]) -> list[FraudPredictionResponse]:
    preprocessor = model_state["preprocessor"]
    classifier = model_state["classifier"]
    feature_cols = model_state["feature_columns"]
    transformed_names = model_state["transformed_feature_names"]
    threshold = model_state["optimal_threshold"]

    df = pd.DataFrame(records)[feature_cols]
    X_enc = preprocessor.transform(df)
    probs = classifier.predict_proba(X_enc)[:, 1]

    # Native LightGBM TreeSHAP contributions (last column is the expected value/bias)
    shap_contribs = classifier.predict(X_enc, pred_contrib=True)[:, :-1]

    responses: list[FraudPredictionResponse] = []
    for i, prob in enumerate(probs):
        prob_float = round(float(prob), 6)
        row_shap = shap_contribs[i]

        top_idx = np.argsort(np.abs(row_shap))[::-1][:3]
        top_factors = [
            RiskFactor(
                feature=transformed_names[idx],
                shap_contribution=round(float(row_shap[idx]), 5),
                direction="INCREASES_RISK" if row_shap[idx] > 0 else "DECREASES_RISK",
            )
            for idx in top_idx
        ]

        responses.append(
            FraudPredictionResponse(
                is_fraud=bool(prob_float >= threshold),
                fraud_probability=prob_float,
                risk_tier=_assign_risk_tier(prob_float, threshold),
                threshold_used=threshold,
                top_risk_factors=top_factors,
            )
        )

    return responses


@app.get("/health")
def health_check():
    if "classifier" not in model_state:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "status": "healthy",
        "model_version": model_state["version"],
        "optimal_threshold": model_state["optimal_threshold"],
        "validation_metrics": model_state["metrics"],
    }


@app.post("/predict", response_model=FraudPredictionResponse)
def predict_single(payload: FraudApplicationRequest):
    results = _score_applications([payload.model_dump()])
    return results[0]


@app.post("/predict/batch", response_model=BatchFraudResponse)
def predict_batch(payload: BatchFraudRequest):
    records = [item.model_dump() for item in payload.applications]
    results = _score_applications(records)
    flagged = sum(1 for r in results if r.is_fraud)
    return BatchFraudResponse(
        count=len(results),
        flagged_count=flagged,
        predictions=results,
    )
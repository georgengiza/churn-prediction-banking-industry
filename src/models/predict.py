import joblib
import pandas as pd
import numpy as np
from pathlib import Path


def load_model(model_name: str = "random_forest"):
    """Load a trained model and preprocessor."""
    model_path = f"models/{model_name}.pkl"
    preprocessor_path = "models/preprocessor.pkl"
    
    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    
    return model, preprocessor


def predict_churn(data: dict, model_name: str = "random_forest") -> dict:
    """
    Predict churn probability for a single customer.
    
    Args:
        data: Dictionary with customer features
        model_name: Name of the model to use
    
    Returns:
        Dictionary with churn probability and prediction
    """
    # Load model and preprocessor
    model, preprocessor = load_model(model_name)
    
    # Convert to DataFrame
    df = pd.DataFrame([data])
    
    # Transform features
    X_processed = preprocessor.transform(df)
    
    # Predict probability
    churn_prob = model.predict_proba(X_processed)[0][1]
    prediction = model.predict(X_processed)[0]
    
    return {
        "churn_probability": round(float(churn_prob), 4),
        "churn_prediction": int(prediction),
        "model_used": model_name
    }


def predict_batch(df: pd.DataFrame, model_name: str = "random_forest") -> pd.DataFrame:
    """Predict churn for a batch of customers."""
    model, preprocessor = load_model(model_name)
    
    X_processed = preprocessor.transform(df)
    
    probs = model.predict_proba(X_processed)[:, 1]
    preds = model.predict(X_processed)
    
    df_result = df.copy()
    df_result['churn_probability'] = probs
    df_result['churn_prediction'] = preds
    
    return df_result

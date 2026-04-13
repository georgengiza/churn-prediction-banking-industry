import pandas as pd
import numpy as np
import yaml
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from src.data.load_data import load_raw_data, save_processed_data
from src.data.clean_data import clean_data
from src.features.build_features import engineer_features, identify_column_types, create_preprocessor
from src.evaluation.evaluate import evaluate_model, save_results


def load_config():
    """Load configuration from YAML file."""
    config_path = Path("config/config.yaml")
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def train_models(config: dict):
    """Train and save models."""
    # Load and clean data
    print("Loading data...")
    df = load_raw_data(config['data']['raw_path'])
    
    print("Cleaning data...")
    df = clean_data(df)
    
    print("Engineering features...")
    df = engineer_features(df)
    
    # Save processed data
    save_processed_data(df, config['data']['processed_path'])
    
    # Prepare features
    target_col = config['data']['target_column']
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    # Identify column types
    cat_cols, num_cols = identify_column_types(df, target_col)
    
    # Create preprocessor
    preprocessor = create_preprocessor(cat_cols, num_cols)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config['data']['test_size'],
        random_state=config['data']['random_state'],
        stratify=y
    )
    
    # Fit preprocessor and transform data
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Save preprocessor
    Path("models").mkdir(exist_ok=True)
    joblib.dump(preprocessor, "models/preprocessor.pkl")
    
    # Train Logistic Regression
    print("\nTraining Logistic Regression...")
    lr_params = config['models']['logistic_regression']
    lr_model = LogisticRegression(**lr_params)
    lr_model.fit(X_train_processed, y_train)
    
    # Evaluate Logistic Regression
    lr_results = evaluate_model(lr_model, X_test_processed, y_test, "Logistic Regression")
    
    # Save Logistic Regression
    joblib.dump(lr_model, "models/logistic_regression.pkl")
    
    # Train Random Forest
    print("\nTraining Random Forest...")
    rf_params = config['models']['random_forest']
    rf_model = RandomForestClassifier(**rf_params)
    rf_model.fit(X_train_processed, y_train)
    
    # Evaluate Random Forest
    rf_results = evaluate_model(rf_model, X_test_processed, y_test, "Random Forest")
    
    # Save Random Forest
    joblib.dump(rf_model, "models/random_forest.pkl")
    
    # Save results
    results = {
        'logistic_regression': lr_results,
        'random_forest': rf_results
    }
    save_results(results, "models/evaluation_results.json")
    
    print("\nTraining complete! Models saved to models/")
    return results


if __name__ == "__main__":
    config = load_config()
    results = train_models(config)

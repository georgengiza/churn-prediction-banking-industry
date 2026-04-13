import pandas as pd
import numpy as np


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the Telco churn dataset.
    
    Steps:
    - Remove customerID (not predictive)
    - Convert TotalCharges to numeric
    - Handle missing values
    - Convert target to binary
    """
    df = df.copy()
    
    # Remove customer ID
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)
    
    # Convert TotalCharges to numeric (handle empty strings)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # Handle missing values in TotalCharges (typically new customers with 0 tenure)
    df['TotalCharges'] = df['TotalCharges'].fillna(0)
    
    # Convert binary categorical to 0/1
    binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map({'Yes': 1, 'No': 0})
    
    # Convert target variable
    if 'Churn' in df.columns:
        df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    
    return df

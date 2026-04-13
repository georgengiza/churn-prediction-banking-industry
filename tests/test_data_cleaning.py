import pytest
import pandas as pd
import numpy as np
from src.data.clean_data import clean_data


def test_remove_customer_id():
    """Test that customerID is removed."""
    df = pd.DataFrame({
        'customerID': ['123', '456'],
        'Churn': ['Yes', 'No'],
        'tenure': [1, 2]
    })
    result = clean_data(df)
    assert 'customerID' not in result.columns


def test_convert_total_charges():
    """Test that TotalCharges is converted to numeric."""
    df = pd.DataFrame({
        'TotalCharges': ['100.5', '200.0', ' '],
        'Churn': ['Yes', 'No', 'Yes'],
        'tenure': [1, 2, 0]
    })
    result = clean_data(df)
    assert result['TotalCharges'].dtype == float
    assert result['TotalCharges'].iloc[2] == 0  # Empty string becomes 0


def test_binary_encoding():
    """Test binary categorical encoding."""
    df = pd.DataFrame({
        'Partner': ['Yes', 'No'],
        'Dependents': ['No', 'Yes'],
        'Churn': ['Yes', 'No'],
        'tenure': [1, 2]
    })
    result = clean_data(df)
    assert result['Partner'].tolist() == [1, 0]
    assert result['Dependents'].tolist() == [0, 1]

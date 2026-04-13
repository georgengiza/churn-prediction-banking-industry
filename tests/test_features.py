import pytest
import pandas as pd
import numpy as np
from src.features.build_features import engineer_features, identify_column_types


def test_engineer_features():
    """Test feature engineering."""
    df = pd.DataFrame({
        'tenure': [12, 24, 6],
        'MonthlyCharges': [50.0, 70.0, 30.0],
        'TotalCharges': [600.0, 1680.0, 180.0],
        'StreamingTV': ['Yes', 'No', 'Yes'],
        'StreamingMovies': ['No', 'Yes', 'Yes'],
        'OnlineSecurity': ['Yes', 'No', 'No'],
        'OnlineBackup': ['No', 'Yes', 'No'],
        'Churn': ['No', 'Yes', 'No']
    })
    
    result = engineer_features(df)
    
    # Check AvgMonthlyCharge
    assert 'AvgMonthlyCharge' in result.columns
    assert result['AvgMonthlyCharge'].iloc[0] == 50.0  # 600/12
    
    # Check TenureGroup
    assert 'TenureGroup' in result.columns
    
    # Check HasStreaming
    assert 'HasStreaming' in result.columns
    assert result['HasStreaming'].iloc[0] == 1  # Yes + No = 1
    assert result['HasStreaming'].iloc[1] == 1  # No + Yes = 1
    
    # Check HasOnlineServices
    assert 'HasOnlineServices' in result.columns


def test_identify_column_types():
    """Test column type identification."""
    df = pd.DataFrame({
        'num1': [1, 2, 3],
        'num2': [1.0, 2.0, 3.0],
        'cat1': ['a', 'b', 'c'],
        'cat2': ['x', 'y', 'z'],
        'Churn': [0, 1, 0]
    })
    
    cat_cols, num_cols = identify_column_types(df, target_col='Churn')
    
    assert set(cat_cols) == {'cat1', 'cat2'}
    assert set(num_cols) == {'num1', 'num2'}
    assert 'Churn' not in cat_cols
    assert 'Churn' not in num_cols

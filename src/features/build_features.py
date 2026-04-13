import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


def identify_column_types(df: pd.DataFrame, target_col: str = 'Churn'):
    """Identify categorical and numerical columns."""
    exclude_cols = [target_col]
    
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    categorical_cols = [c for c in categorical_cols if c not in exclude_cols]
    
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numerical_cols = [c for c in numerical_cols if c not in exclude_cols]
    
    return categorical_cols, numerical_cols


def create_preprocessor(categorical_cols: list, numerical_cols: list):
    """Create sklearn preprocessor pipeline."""
    categorical_transformer = OneHotEncoder(drop='first', sparse_output=False)
    numerical_transformer = StandardScaler()
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ]
    )
    
    return preprocessor


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create new engineered features."""
    df = df.copy()
    
    # Average monthly charge (TotalCharges / tenure)
    df['AvgMonthlyCharge'] = np.where(
        df['tenure'] > 0,
        df['TotalCharges'] / df['tenure'],
        df['MonthlyCharges']
    )
    
    # Tenure grouping
    df['TenureGroup'] = pd.cut(
        df['tenure'],
        bins=[0, 12, 24, 48, 72],
        labels=['0-1yr', '1-2yr', '2-4yr', '4yr+']
    )
    
    # Has any streaming service
    streaming_cols = ['StreamingTV', 'StreamingMovies']
    if all(col in df.columns for col in streaming_cols):
        df['HasStreaming'] = ((df['StreamingTV'] == 'Yes') | 
                              (df['StreamingMovies'] == 'Yes')).astype(int)
    
    # Has any online security/backup
    security_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport']
    available_security = [c for c in security_cols if c in df.columns]
    if available_security:
        df['HasOnlineServices'] = df[available_security].apply(
            lambda x: sum(x == 'Yes'), axis=1
        )
    
    return df

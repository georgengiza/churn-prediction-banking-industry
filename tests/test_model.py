import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch, MagicMock
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

from src.features.build_features import engineer_features, identify_column_types, create_preprocessor
from src.evaluation.evaluate import evaluate_model


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_raw_df():
    """Minimal raw-style DataFrame matching the Telco schema."""
    return pd.DataFrame({
        'tenure': [1, 12, 24, 48, 60],
        'MonthlyCharges': [29.85, 56.95, 53.85, 42.30, 70.70],
        'TotalCharges': [29.85, 683.40, 1290.40, 2030.40, 4242.0],
        'StreamingTV': ['No', 'Yes', 'No', 'Yes', 'No'],
        'StreamingMovies': ['No', 'No', 'Yes', 'No', 'Yes'],
        'OnlineSecurity': ['No', 'Yes', 'No', 'Yes', 'No'],
        'OnlineBackup': ['Yes', 'No', 'No', 'Yes', 'No'],
        'DeviceProtection': ['No', 'No', 'No', 'No', 'Yes'],
        'TechSupport': ['No', 'No', 'No', 'Yes', 'No'],
        'gender': ['Female', 'Male', 'Male', 'Female', 'Male'],
        'InternetService': ['DSL', 'Fiber optic', 'DSL', 'No', 'Fiber optic'],
        'Contract': ['Month-to-month', 'One year', 'Month-to-month', 'Two year', 'One year'],
        'PaymentMethod': ['Electronic check', 'Mailed check', 'Bank transfer (automatic)',
                          'Credit card (automatic)', 'Electronic check'],
        'MultipleLines': ['No phone service', 'No', 'Yes', 'No', 'Yes'],
        'Churn': [0, 0, 1, 0, 1],
    })


@pytest.fixture
def engineered_df(sample_raw_df):
    return engineer_features(sample_raw_df)


@pytest.fixture
def preprocessor_and_data(engineered_df):
    """Fit a preprocessor on the engineered dataframe and return transformed arrays."""
    cat_cols, num_cols = identify_column_types(engineered_df, target_col='Churn')
    preprocessor = create_preprocessor(cat_cols, num_cols)
    X = engineered_df.drop('Churn', axis=1)
    y = engineered_df['Churn']
    X_processed = preprocessor.fit_transform(X)
    return preprocessor, X_processed, y


# ---------------------------------------------------------------------------
# Feature engineering tests
# ---------------------------------------------------------------------------

class TestEngineerFeatures:
    def test_avg_monthly_charge_created(self, engineered_df):
        assert 'AvgMonthlyCharge' in engineered_df.columns

    def test_avg_monthly_charge_value(self, sample_raw_df, engineered_df):
        """AvgMonthlyCharge = TotalCharges / tenure when tenure > 0."""
        for idx, row in engineered_df.iterrows():
            t = sample_raw_df.loc[idx, 'tenure']
            tc = sample_raw_df.loc[idx, 'TotalCharges']
            mc = sample_raw_df.loc[idx, 'MonthlyCharges']
            expected = tc / t if t > 0 else mc
            assert abs(row['AvgMonthlyCharge'] - expected) < 1e-6

    def test_tenure_group_created(self, engineered_df):
        assert 'TenureGroup' in engineered_df.columns

    def test_tenure_group_no_nulls_for_valid_tenure(self, engineered_df):
        assert engineered_df['TenureGroup'].notna().all()

    def test_has_streaming_created(self, engineered_df):
        assert 'HasStreaming' in engineered_df.columns

    def test_has_streaming_values(self, sample_raw_df, engineered_df):
        for idx, row in engineered_df.iterrows():
            tv = sample_raw_df.loc[idx, 'StreamingTV']
            mv = sample_raw_df.loc[idx, 'StreamingMovies']
            expected = int(tv == 'Yes' or mv == 'Yes')
            assert row['HasStreaming'] == expected

    def test_has_online_services_created(self, engineered_df):
        assert 'HasOnlineServices' in engineered_df.columns

    def test_has_online_services_range(self, engineered_df):
        assert engineered_df['HasOnlineServices'].between(0, 4).all()

    def test_original_columns_preserved(self, sample_raw_df, engineered_df):
        for col in sample_raw_df.columns:
            assert col in engineered_df.columns


# ---------------------------------------------------------------------------
# Preprocessor tests
# ---------------------------------------------------------------------------

class TestPreprocessor:
    def test_output_is_numpy_array(self, preprocessor_and_data):
        _, X_processed, _ = preprocessor_and_data
        assert isinstance(X_processed, np.ndarray)

    def test_output_row_count_matches_input(self, engineered_df, preprocessor_and_data):
        _, X_processed, _ = preprocessor_and_data
        assert X_processed.shape[0] == len(engineered_df)

    def test_output_has_no_nans(self, preprocessor_and_data):
        _, X_processed, _ = preprocessor_and_data
        assert not np.isnan(X_processed).any()

    def test_transform_unseen_data_same_shape(self, engineered_df, preprocessor_and_data):
        preprocessor, X_processed, _ = preprocessor_and_data
        X = engineered_df.drop('Churn', axis=1)
        X_new = preprocessor.transform(X.iloc[:2])
        assert X_new.shape[1] == X_processed.shape[1]


# ---------------------------------------------------------------------------
# Model training & prediction tests (using mocked model I/O)
# ---------------------------------------------------------------------------

class TestRandomForestPredictions:
    def test_predict_proba_shape(self, preprocessor_and_data):
        _, X_processed, y = preprocessor_and_data
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_processed, y)
        proba = model.predict_proba(X_processed)
        assert proba.shape == (len(y), 2)

    def test_predict_proba_sums_to_one(self, preprocessor_and_data):
        _, X_processed, y = preprocessor_and_data
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_processed, y)
        proba = model.predict_proba(X_processed)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    def test_predict_labels_are_binary(self, preprocessor_and_data):
        _, X_processed, y = preprocessor_and_data
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_processed, y)
        preds = model.predict(X_processed)
        assert set(preds).issubset({0, 1})


class TestLogisticRegressionPredictions:
    def test_predict_proba_shape(self, preprocessor_and_data):
        _, X_processed, y = preprocessor_and_data
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(X_processed, y)
        proba = model.predict_proba(X_processed)
        assert proba.shape == (len(y), 2)

    def test_predict_labels_are_binary(self, preprocessor_and_data):
        _, X_processed, y = preprocessor_and_data
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(X_processed, y)
        preds = model.predict(X_processed)
        assert set(preds).issubset({0, 1})


# ---------------------------------------------------------------------------
# Evaluation tests
# ---------------------------------------------------------------------------

class TestEvaluateModel:
    def test_returns_required_keys(self, preprocessor_and_data):
        _, X_processed, y = preprocessor_and_data
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_processed, y)
        results = evaluate_model(model, X_processed, y, "Random Forest")
        for key in ('accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'model_name'):
            assert key in results

    def test_metrics_in_valid_range(self, preprocessor_and_data):
        _, X_processed, y = preprocessor_and_data
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_processed, y)
        results = evaluate_model(model, X_processed, y, "Random Forest")
        for key in ('accuracy', 'precision', 'recall', 'f1', 'roc_auc'):
            assert 0.0 <= results[key] <= 1.0, f"{key} out of range: {results[key]}"

    def test_model_name_stored(self, preprocessor_and_data):
        _, X_processed, y = preprocessor_and_data
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_processed, y)
        results = evaluate_model(model, X_processed, y, "Random Forest")
        assert results['model_name'] == "Random Forest"


# ---------------------------------------------------------------------------
# predict_churn integration test (mocked joblib.load)
# ---------------------------------------------------------------------------

class TestPredictChurn:
    def _build_mock_model_and_preprocessor(self, preprocessor_and_data):
        preprocessor, X_processed, y = preprocessor_and_data
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_processed, y)
        return model, preprocessor

    def test_predict_churn_returns_expected_keys(self, preprocessor_and_data, engineered_df):
        model, preprocessor = self._build_mock_model_and_preprocessor(preprocessor_and_data)

        sample = engineered_df.drop('Churn', axis=1).iloc[0].to_dict()

        with patch('src.models.predict.joblib.load', side_effect=[model, preprocessor]):
            from src.models.predict import predict_churn
            result = predict_churn(sample, model_name='random_forest')

        assert 'churn_probability' in result
        assert 'churn_prediction' in result
        assert 'model_used' in result

    def test_predict_churn_probability_in_range(self, preprocessor_and_data, engineered_df):
        model, preprocessor = self._build_mock_model_and_preprocessor(preprocessor_and_data)

        sample = engineered_df.drop('Churn', axis=1).iloc[0].to_dict()

        with patch('src.models.predict.joblib.load', side_effect=[model, preprocessor]):
            from src.models.predict import predict_churn
            result = predict_churn(sample, model_name='random_forest')

        assert 0.0 <= result['churn_probability'] <= 1.0

    def test_predict_churn_prediction_is_binary(self, preprocessor_and_data, engineered_df):
        model, preprocessor = self._build_mock_model_and_preprocessor(preprocessor_and_data)

        sample = engineered_df.drop('Churn', axis=1).iloc[0].to_dict()

        with patch('src.models.predict.joblib.load', side_effect=[model, preprocessor]):
            from src.models.predict import predict_churn
            result = predict_churn(sample, model_name='random_forest')

        assert result['churn_prediction'] in (0, 1)

    def test_predict_churn_model_name_echoed(self, preprocessor_and_data, engineered_df):
        model, preprocessor = self._build_mock_model_and_preprocessor(preprocessor_and_data)

        sample = engineered_df.drop('Churn', axis=1).iloc[0].to_dict()

        with patch('src.models.predict.joblib.load', side_effect=[model, preprocessor]):
            from src.models.predict import predict_churn
            result = predict_churn(sample, model_name='random_forest')

        assert result['model_used'] == 'random_forest'

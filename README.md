# Customer Churn Prediction

A machine learning project to predict customer churn for banking/telecom using the Telco Customer Churn dataset.

## Project Structure

```
churn-prediction/
├── api/                    # FastAPI application
├── config/                 # Configuration files
├── data/                   # Data files
│   ├── raw/               # Raw data from Kaggle
│   └── processed/         # Cleaned and processed data
├── models/                # Saved model artifacts
├── notebooks/             # Jupyter notebooks for exploration
├── src/                   # Source code
│   ├── data/             # Data loading and cleaning
│   ├── features/         # Feature engineering
│   ├── models/           # Model training
│   └── evaluation/       # Model evaluation
├── tests/                 # Unit tests
└── requirements.txt       # Python dependencies
```

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Download the Telco Customer Churn dataset from Kaggle and place it in `data/raw/`

3. Run the training pipeline:
```bash
python -m src.models.train
```

4. Start the API server:
```bash
uvicorn api.main:app --reload
```

## API Usage

Send a POST request to `/predict` with customer data to get churn probability.

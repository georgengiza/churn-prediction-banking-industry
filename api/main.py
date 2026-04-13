from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.predict import predict_churn

app = FastAPI(
    title="Customer Churn Prediction API",
    description="API for predicting customer churn probability",
    version="1.0.0"
)


class CustomerData(BaseModel):
    """Customer features for churn prediction."""
    gender: str = Field(..., description="Male or Female")
    SeniorCitizen: int = Field(..., ge=0, le=1, description="0 or 1")
    Partner: int = Field(..., ge=0, le=1, description="0 or 1")
    Dependents: int = Field(..., ge=0, le=1, description="0 or 1")
    tenure: int = Field(..., ge=0, description="Months with company")
    PhoneService: int = Field(..., ge=0, le=1, description="0 or 1")
    MultipleLines: str = Field(..., description="Yes, No, or No phone service")
    InternetService: str = Field(..., description="DSL, Fiber optic, or No")
    OnlineSecurity: str = Field(..., description="Yes, No, or No internet service")
    OnlineBackup: str = Field(..., description="Yes, No, or No internet service")
    DeviceProtection: str = Field(..., description="Yes, No, or No internet service")
    TechSupport: str = Field(..., description="Yes, No, or No internet service")
    StreamingTV: str = Field(..., description="Yes, No, or No internet service")
    StreamingMovies: str = Field(..., description="Yes, No, or No internet service")
    Contract: str = Field(..., description="Month-to-month, One year, or Two year")
    PaperlessBilling: int = Field(..., ge=0, le=1, description="0 or 1")
    PaymentMethod: str = Field(..., description="Payment method")
    MonthlyCharges: float = Field(..., ge=0, description="Monthly charges")
    TotalCharges: float = Field(..., ge=0, description="Total charges")
    TenureGroup: str = Field(default=None, description="Optional: 0-1yr, 1-2yr, 2-4yr, or 4yr+")
    AvgMonthlyCharge: float = Field(default=None, description="Optional: Average monthly charge")
    HasStreaming: int = Field(default=None, ge=0, le=1, description="Optional: 0 or 1")
    HasOnlineServices: int = Field(default=None, ge=0, description="Optional: 0-4")


class PredictionResponse(BaseModel):
    """Churn prediction response."""
    churn_probability: float
    churn_prediction: int
    model_used: str
    risk_level: str


def get_risk_level(probability: float) -> str:
    """Determine risk level based on probability."""
    if probability < 0.3:
        return "Low"
    elif probability < 0.6:
        return "Medium"
    else:
        return "High"


@app.get("/")
def root():
    """API health check."""
    return {
        "message": "Customer Churn Prediction API",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(data: CustomerData, model: Literal["logistic_regression", "random_forest"] = "random_forest"):
    """
    Predict customer churn probability.
    
    - **data**: Customer features
    - **model**: Model to use (logistic_regression or random_forest)
    
    Returns churn probability and risk level.
    """
    try:
        # Convert to dict and remove None values
        data_dict = {k: v for k, v in data.dict().items() if v is not None}
        
        # Get prediction
        result = predict_churn(data_dict, model_name=model)
        
        # Add risk level
        result['risk_level'] = get_risk_level(result['churn_probability'])
        
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}

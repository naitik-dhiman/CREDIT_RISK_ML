from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Literal
import pandas as pd
import joblib
from contextlib import asynccontextmanager
from pathlib import Path
import logging
import sklearn

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Project directory
BASE_DIR = Path(__file__).resolve().parent
SUPPORTED_SKLEARN_VERSION = "1.6.1"


# Load model when server starts
@asynccontextmanager
async def lifespan(app: FastAPI):

    try:
        logger.info("Loading ML model...")

        if sklearn.__version__ != SUPPORTED_SKLEARN_VERSION:
            raise RuntimeError(
                "This model requires scikit-learn "
                f"{SUPPORTED_SKLEARN_VERSION}, but {sklearn.__version__} "
                "is installed."
            )

        app.state.model = joblib.load(
            BASE_DIR / "credit_risk_model.pkl"
        )

        app.state.threshold = float(
            joblib.load(BASE_DIR / "best_threshold.pkl")
        )

        logger.info("Model loaded successfully!")
        logger.info("Threshold: %s", app.state.threshold)

        yield

    except Exception:
        logger.exception("Error during model loading")
        raise

    finally:
        logger.info("Shutting down application")


app = FastAPI(lifespan=lifespan)


# Return any unhandled error as JSON so the cause is visible in Swagger.
# (For local debugging; hide the details before deploying publicly.)
@app.exception_handler(Exception)
async def unhandled_error(request: Request, exc: Exception):
    logger.error("Unhandled error", exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={"detail": f"{type(exc).__name__}: {exc}"}
    )


# Pydantic model
class LoanApplication(BaseModel):

    person_age: int = Field(ge=18, le=100, examples=[30])
    person_income: float = Field(gt=0, examples=[60000])
    person_home_ownership: Literal["RENT", "OWN", "MORTGAGE", "OTHER"]
    person_emp_length: float = Field(ge=0, le=60, examples=[5])
    loan_intent: Literal[
        "PERSONAL", "EDUCATION", "MEDICAL", "VENTURE",
        "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"
    ]
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"]
    loan_amnt: float = Field(gt=0, examples=[10000])
    loan_int_rate: float = Field(gt=0, le=100, examples=[11.5])
    loan_percent_income: float = Field(ge=0, le=1, examples=[0.17])
    cb_person_default_on_file: Literal["Y", "N"]
    cb_person_cred_hist_length: int = Field(ge=0, examples=[6])


@app.get("/")
def greet():
    return {"message": "Credit Risk Assessment API is running", "version": "2"}


@app.post("/predict")
def predict(data: LoanApplication, request: Request):

    try:

        logger.info("Prediction request received")

        # Get loaded model and threshold
        model = request.app.state.model
        threshold = request.app.state.threshold

        # Convert Pydantic object into DataFrame
        input_df = pd.DataFrame([data.model_dump()])

        logger.info("Input DataFrame created")
        logger.info("Input columns: %s", list(input_df.columns))

        # Check expected model features, if available
        expected_columns = getattr(model, "feature_names_in_", None)

        if expected_columns is not None:

            missing_columns = set(expected_columns) - set(input_df.columns)

            if missing_columns:
                raise ValueError(
                    f"Missing model features: {missing_columns}"
                )

            input_df = input_df[list(expected_columns)]

        # Predict probability of default (class 1)
        probabilities = model.predict_proba(input_df)

        classes = list(model.classes_)
        default_index = classes.index(1)

        probability = float(probabilities[0, default_index])

        # Apply optimized threshold
        prediction = int(probability >= threshold)

        logger.info("Prediction completed successfully")

        return {
            "default_probability": probability,
            "default_prediction": prediction,
            "threshold": threshold,
            "Result": "High Risk" if prediction == 1 else "Low Risk"
        }

    except Exception as e:
        logger.exception("Error occurred during prediction")
        raise HTTPException(
            status_code=500,
            detail=f"Model prediction failed: {type(e).__name__}: {e}"
        )
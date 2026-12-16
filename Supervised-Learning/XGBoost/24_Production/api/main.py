from contextlib import asynccontextmanager
import pandas as pd
from fastapi import FastAPI, HTTPException
from xgboost.core import XGBoostError
from .schemas import Request
from src.config import MODELS
from src.predict import load, score
from src.utils import event


def create_app(folder=MODELS):
    @asynccontextmanager
    async def lifespan(app):
        app.state.bundle = load(folder)
        yield

    app = FastAPI(title="Churn scoring", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"version": app.state.bundle[1]["version"]}

    @app.post("/predict")
    def predict(request: Request):
        frame = pd.DataFrame([row.model_dump() for row in request.rows])
        try:
            result = score(frame, app.state.bundle)
        except (ValueError, XGBoostError) as exc:
            event("prediction_failure", error=type(exc).__name__)
            raise HTTPException(500, "Model prediction failed") from exc
        return {k: result[k] for k in ("version", "probabilities", "labels")}

    return app


app = create_app()

from contextlib import asynccontextmanager
from fastapi import FastAPI

from churn import Batch, MODEL, Predictor


def create_app(folder=MODEL):
    @asynccontextmanager
    async def lifespan(app):
        app.state.predictor = Predictor(folder)
        yield

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"model": "cat-churn-v1", "rounds": app.state.predictor.meta["rounds"]}

    @app.post("/predict")
    def predict(rows: Batch):
        return {"probabilities": app.state.predictor.predict(rows)}

    return app


app = create_app()

from contextlib import asynccontextmanager
from fastapi import FastAPI

from predict import Batch, Service
from segments import MODEL


def create_app(path=MODEL):
    @asynccontextmanager
    async def lifespan(app):
        app.state.service = Service(path)
        yield

    app = FastAPI(title="Mall segmentation", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"version": app.state.service.bundle["version"]}

    @app.post("/predict")
    def predict(rows: Batch):
        return app.state.service.score(rows)

    return app


app = create_app()

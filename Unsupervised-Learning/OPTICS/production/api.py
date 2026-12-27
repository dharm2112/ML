from contextlib import asynccontextmanager
from fastapi import FastAPI

from predict import Batch, Service
from segments import MODEL


def create_app(path=MODEL):
    @asynccontextmanager
    async def lifespan(app):
        app.state.service = Service(path)
        yield

    app = FastAPI(title="OPTICS batch clustering", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"version": app.state.service.bundle["version"]}

    @app.post("/cluster")
    def cluster(rows: Batch):
        return app.state.service.score(rows)

    return app


app = create_app()

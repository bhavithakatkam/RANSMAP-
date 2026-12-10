"""
RanSMAP Web Application Backend - FastAPI Server
Entry point serving both the API endpoints and the Vanilla HTML/CSS/JS frontend.
"""
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.access import local_access_middleware
from backend.config import CORS_ORIGINS, FRONTEND_DIR
from backend.database import init_db
from backend.model_registry import ensure_registry
from backend.routes.ai_explanation import router as ai_explanation_router
from backend.routes.dataset_info import router as dataset_router
from backend.routes.datasets import router as dataset_submission_router
from backend.routes.detection import router as detection_router
from backend.routes.evaluation import router as evaluation_router
from backend.routes.history import router as history_router

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    ensure_registry()
    try:
        from backend.predictor import get_predictor

        get_predictor()
        logger.info("CNN-LSTM predictor preloaded into memory")
    except Exception:
        logger.exception("Could not preload predictor")
    try:
        from backend.retraining import recover_jobs

        recover_jobs()
    except Exception:
        logger.exception("Could not recover interrupted retraining jobs")
    yield


app = FastAPI(
    title="RanSMAP Ransomware Detection System",
    description="Live behavioral ransomware detector based on Hirano & Kobayashi (Computers & Security 150, 2025).",
    version="3.0.0",
    lifespan=lifespan,
)

# Direct-access middleware also applies browser security headers.
app.middleware("http")(local_access_middleware)

# CORS is restricted to configured local development origins by default.
_allow_all = "*" in CORS_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if _allow_all else CORS_ORIGINS,
    allow_credentials=not _allow_all,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Requested-With"],
)


@app.get("/api/health", tags=["System"])
def health():
    return {
        "status": "ok",
        "service": "RanSMAP",
        "version": app.version,
    }


# Mount API routers
app.include_router(detection_router)
app.include_router(history_router)
app.include_router(ai_explanation_router)
app.include_router(evaluation_router)
app.include_router(dataset_router)
app.include_router(dataset_submission_router)

try:
    from backend.routes.admin import router as admin_router

    app.include_router(admin_router)
except ImportError:
    logger.warning("Admin routes are not available yet")

try:
    from backend.routes.reports import router as reports_router

    app.include_router(reports_router)
except ImportError:
    logger.warning("Report routes are not available yet")

try:
    from backend.routes.analytics import router as analytics_router

    app.include_router(analytics_router)
except ImportError:
    logger.warning("Analytics routes are not available yet")

# Mount frontend static files
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=False)

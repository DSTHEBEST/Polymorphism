# app/main.py
"""
FastAPI Gateway for ML Serving Platform.
Provides REST API endpoints for model predictions.
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional
import time
import logging

from queuetests.redis_queue import RedisQueue

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="ML Serving Platform",
    description="Distributed ML inference platform supporting multiple models",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Redis queue
queue = RedisQueue()

# Valid model names
VALID_MODELS = ["finbert", "mobilenet", "ner", "bart"]


# Request/Response Models
class PredictionRequest(BaseModel):
    model: str = Field(..., description="Model name (finbert, mobilenet, ner, bart)")
    input_data: Dict[str, Any] = Field(..., description="Model-specific input data")

    class Config:
        json_schema_extra = {
            "example": {
                "model": "finbert",
                "input_data": {"text": "Stocks are rising today"}
            }
        }


class PredictionResponse(BaseModel):
    task_id: str
    status: str
    message: Optional[str] = None


class ResultResponse(BaseModel):
    task_id: str
    status: str
    result: Optional[Dict[str, Any]] = None
    message: Optional[str] = None


class StatsResponse(BaseModel):
    queue_depths: Dict[str, int]
    tasks_queued: Dict[str, int]
    tasks_completed: Dict[str, int]
    timestamp: float


# API Endpoints
@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "name": "ML Serving Platform",
        "version": "1.0.0",
        "models": VALID_MODELS,
        "endpoints": {
            "predict": "POST /predict",
            "result": "GET /result/{task_id}",
            "stats": "GET /stats",
            "health": "GET /health"
        }
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Submit a prediction request.

    Returns a task_id that can be used to retrieve results.
    """
    # Validate model name
    if request.model not in VALID_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid model '{request.model}'. Valid models: {VALID_MODELS}"
        )

    # Validate input data
    if not request.input_data:
        raise HTTPException(
            status_code=400,
            detail="input_data cannot be empty"
        )

    try:
        # Enqueue task
        task_id = queue.enqueue(request.model, request.input_data)

        logger.info(f"📥 Prediction request received: {task_id[:8]} (model: {request.model})")

        return PredictionResponse(
            task_id=task_id,
            status="queued",
            message=f"Task submitted to {request.model} queue. Use task_id to retrieve results."
        )

    except Exception as e:
        logger.error(f"Error enqueueing task: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/result/{task_id}", response_model=ResultResponse)
async def get_result(task_id: str):
    """
    Retrieve prediction result by task_id.

    Returns result if completed, or status if still processing.
    """
    try:
        result = queue.get_result(task_id)

        if not result:
            return ResultResponse(
                task_id=task_id,
                status="not_found",
                message="Task not found. It may have expired or never existed."
            )

        return ResultResponse(
            task_id=task_id,
            status=result.get("status", "unknown"),
            result=result.get("result"),
            message=result.get("message")
        )

    except Exception as e:
        logger.error(f"Error retrieving result: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    """Get platform statistics"""
    try:
        stats = queue.get_global_stats()
        stats["timestamp"] = time.time()
        return StatsResponse(**stats)

    except Exception as e:
        logger.error(f"Error getting stats: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    """Health check endpoint"""
    try:
        # Test Redis connection
        queue.redis.ping()
        return {
            "status": "healthy",
            "redis": "connected",
            "timestamp": time.time()
        }
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"Service unhealthy: {str(e)}"
        )


@app.get("/models")
async def list_models():
    """List available models and their descriptions"""
    return {
        "models": {
            "finbert": {
                "name": "FinBERT",
                "task": "Financial Sentiment Analysis",
                "input": {"text": "string"},
                "output": {"sentiment": "positive/negative/neutral", "confidence": "float"}
            },
            "mobilenet": {
                "name": "MobileNetV2",
                "task": "Image Classification",
                "input": {"image_url": "string"},
                "output": {"top_prediction": "string", "confidence": "float", "top_5_predictions": "array"}
            },
            "ner": {
                "name": "BERT-NER",
                "task": "Named Entity Recognition",
                "input": {"text": "string"},
                "output": {"entities": "array", "entity_count": "int"}
            },
            "bart": {
                "name": "BART",
                "task": "Text Summarization",
                "input": {"text": "string"},
                "output": {"summary": "string", "compression_ratio": "float"}
            }
        }
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
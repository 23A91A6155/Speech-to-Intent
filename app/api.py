"""FastAPI application for the Speech-to-Intent voice assistant."""

import os
import uuid
import logging
import tempfile

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

from app.pipeline import get_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Speech-to-Intent Voice Assistant",
    description="Local end-to-end voice assistant pipeline with sub-2s latency.",
    version="1.0.0",
)

# Initialize pipeline at startup
_pipeline = None


@app.on_event("startup")
async def startup_event():
    """Initialize pipeline on startup."""
    global _pipeline
    logger.info("Starting pipeline initialization...")
    _pipeline = get_pipeline()
    logger.info("Pipeline ready.")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/process-intent")
async def process_intent(audio: UploadFile = File(None)):
    """Process audio file for intent recognition.
    
    Accepts a WAV file via multipart/form-data and returns
    the transcribed text, detected intent, confidence score,
    response audio in base64, and latency measurements.
    """
    # Validate: file provided
    if audio is None:
        raise HTTPException(
            status_code=400,
            detail="No audio file provided. Please upload a .wav file.",
        )

    # Validate: .wav extension
    filename = audio.filename or ""
    if not filename.lower().endswith(".wav"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file format: '{filename}'. Only .wav files are accepted.",
        )

    # Save uploaded file
    tmp_dir = tempfile.gettempdir()
    tmp_filename = f"{uuid.uuid4().hex}.wav"
    tmp_path = os.path.join(tmp_dir, tmp_filename)

    try:
        content = await audio.read()
        with open(tmp_path, "wb") as f:
            f.write(content)

        # Process through pipeline
        result = _pipeline.process(tmp_path)

        return JSONResponse(content=result)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Pipeline processing error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Internal processing error: {str(e)}",
        )
    finally:
        # Cleanup temp file
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

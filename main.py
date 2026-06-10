"""Main entrypoint for the Speech-to-Intent voice assistant."""

import os
import uvicorn

from app.api import app

if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    
    uvicorn.run(
        "app.api:app",
        host=host,
        port=port,
        log_level="info",
        workers=1,
    )

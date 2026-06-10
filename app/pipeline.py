"""Pipeline orchestrator for the voice assistant."""

import time
import logging

from app.asr import get_asr_engine
from app.intent import get_classifier, IntentClassifier
from app.tts import get_tts_engine

logger = logging.getLogger(__name__)


class Pipeline:
    """Orchestrates the full voice assistant pipeline."""

    def __init__(self):
        logger.info("Initializing pipeline components...")
        self.asr = get_asr_engine()
        self.intent_classifier = get_classifier()
        self.tts = get_tts_engine()
        logger.info("Pipeline initialized successfully.")

    def process(self, wav_path: str) -> dict:
        """Process a WAV file through the full pipeline.
        
        Args:
            wav_path: Path to the input WAV file.
            
        Returns:
            Dict with transcribed_text, intent, confidence,
            response_audio_b64, and latencies_ms.
        """
        total_start = time.perf_counter()

        # Step 1: ASR
        transcribed_text, asr_latency = self.asr.transcribe(wav_path)

        # Step 2: Intent Classification
        intent, confidence, intent_latency = self.intent_classifier.classify(transcribed_text)

        # Step 3: Generate response text
        response_text = IntentClassifier.get_response_text(intent)

        # Step 4: TTS
        response_audio_b64, tts_latency = self.tts.synthesize(response_text)

        # Total latency
        total_latency = round((time.perf_counter() - total_start) * 1000, 2)

        result = {
            "transcribed_text": transcribed_text,
            "intent": intent,
            "confidence": confidence,
            "response_audio_b64": response_audio_b64,
            "latencies_ms": {
                "asr": asr_latency,
                "intent": intent_latency,
                "tts": tts_latency,
                "total": total_latency,
            },
        }

        logger.info(
            f"Pipeline complete: intent={intent}, "
            f"asr={asr_latency}ms, intent={intent_latency}ms, "
            f"tts={tts_latency}ms, total={total_latency}ms"
        )

        return result


_pipeline_instance = None


def get_pipeline() -> Pipeline:
    """Get singleton Pipeline instance."""
    global _pipeline_instance
    if _pipeline_instance is None:
        _pipeline_instance = Pipeline()
    return _pipeline_instance

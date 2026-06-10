"""Automatic Speech Recognition module using faster-whisper."""

import os
import time
import logging
from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)

_asr_instance = None


class ASREngine:
    """ASR engine using faster-whisper."""

    def __init__(self, model_size: str = None, compute_type: str = None):
        self.model_size = model_size or os.getenv("ASR_MODEL", "tiny.en")
        self.compute_type = compute_type or os.getenv("ASR_COMPUTE_TYPE", "int8")
        
        logger.info(f"Loading faster-whisper model: {self.model_size} (compute_type={self.compute_type})")
        self.model = WhisperModel(
            self.model_size,
            device="cpu",
            compute_type=self.compute_type,
            cpu_threads=os.cpu_count() or 4,
        )
        logger.info("ASR model loaded successfully.")

    def transcribe(self, wav_path: str) -> tuple[str, float]:
        """Transcribe a WAV file.
        
        Args:
            wav_path: Path to WAV file.
            
        Returns:
            Tuple of (transcribed_text, latency_ms).
        """
        start = time.perf_counter()
        
        segments, info = self.model.transcribe(
            wav_path,
            beam_size=1,
            best_of=1,
            temperature=0.0,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=250),
            language="en",
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        
        text = " ".join(segment.text.strip() for segment in segments).strip()
        
        latency_ms = (time.perf_counter() - start) * 1000
        logger.info(f"ASR result: '{text}' ({latency_ms:.1f}ms)")
        
        return text, round(latency_ms, 2)


def get_asr_engine() -> ASREngine:
    """Get singleton ASREngine instance."""
    global _asr_instance
    if _asr_instance is None:
        _asr_instance = ASREngine()
    return _asr_instance

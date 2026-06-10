"""Wake word detection module using openWakeWord."""

import os
import logging
import numpy as np

logger = logging.getLogger(__name__)

_detector_instance = None


class WakeWordDetector:
    """Wake word detector using openWakeWord."""

    def __init__(self, model_name: str = None):
        self.model_name = model_name or os.getenv("WAKE_WORD_MODEL", "hey_jarvis")
        self.model = None
        try:
            import openwakeword
            from openwakeword.model import Model
            openwakeword.utils.download_models()
            self.model = Model(wakeword_models=[self.model_name])
            logger.info(f"Wake word model loaded: {self.model_name}")
        except Exception as e:
            logger.warning(f"Failed to load wake word model: {e}. Wake word detection disabled.")

    def detect(self, audio_data: np.ndarray, sample_rate: int = 16000) -> dict:
        """Detect wake word in audio data.
        
        Args:
            audio_data: Audio samples as numpy array (int16 or float32).
            sample_rate: Sample rate of audio (default 16000).
            
        Returns:
            dict with 'detected' (bool), 'confidence' (float), 'model' (str).
        """
        if self.model is None:
            return {"detected": False, "confidence": 0.0, "model": self.model_name}

        try:
            if audio_data.dtype == np.float32:
                audio_data = (audio_data * 32767).astype(np.int16)

            prediction = self.model.predict(audio_data)
            max_confidence = 0.0
            for key, scores in prediction.items():
                if isinstance(scores, (float, int)):
                    max_confidence = max(max_confidence, float(scores))
                elif isinstance(scores, dict):
                    for score in scores.values():
                        max_confidence = max(max_confidence, float(score))

            detected = max_confidence > 0.5
            return {
                "detected": detected,
                "confidence": round(max_confidence, 4),
                "model": self.model_name,
            }
        except Exception as e:
            logger.error(f"Wake word detection error: {e}")
            return {"detected": False, "confidence": 0.0, "model": self.model_name}


def get_detector() -> WakeWordDetector:
    """Get singleton WakeWordDetector instance."""
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = WakeWordDetector()
    return _detector_instance

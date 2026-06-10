"""Text-to-Speech module using Piper TTS (in-process Python API)."""

import os
import io
import time
import wave
import base64
import logging
import struct
import math

logger = logging.getLogger(__name__)

_tts_instance = None


class TTSEngine:
    """TTS engine using Piper TTS Python API for minimal latency."""

    # Common model download directories
    MODEL_DIRS = [
        "/app/models/piper",
        os.path.expanduser("~/.local/share/piper-voices"),
        "./models/piper",
    ]

    def __init__(self, voice: str = None):
        self.voice = voice or os.getenv("PIPER_VOICE", "en_US-lessac-low")
        self._piper_voice = None
        self._model_path = self._find_model_path()
        self._load_voice()

    def _find_model_path(self) -> str | None:
        """Find the pre-downloaded ONNX model file."""
        for model_dir in self.MODEL_DIRS:
            onnx_path = os.path.join(model_dir, f"{self.voice}.onnx")
            if os.path.isfile(onnx_path):
                logger.info(f"Found Piper model at: {onnx_path}")
                return onnx_path
        return None

    def _load_voice(self):
        """Load Piper voice model into memory for fast in-process synthesis."""
        if not self._model_path:
            logger.warning("No Piper ONNX model found. Using fallback WAV generator.")
            return

        try:
            from piper import PiperVoice
            self._piper_voice = PiperVoice.load(
                self._model_path,
                config_path=self._model_path + ".json",
                use_cuda=False,
            )
            logger.info(f"Piper TTS loaded in-process. Voice: {self.voice}")
        except Exception as e:
            logger.warning(f"Failed to load Piper voice in-process: {e}")
            self._piper_voice = None

    def synthesize(self, text: str) -> tuple[str, float]:
        """Synthesize text to speech.
        
        Args:
            text: Text to synthesize.
            
        Returns:
            Tuple of (base64_encoded_wav, latency_ms).
        """
        start = time.perf_counter()

        if self._piper_voice is not None:
            wav_bytes = self._synthesize_piper(text)
        else:
            wav_bytes = self._synthesize_fallback(text)

        audio_b64 = base64.b64encode(wav_bytes).decode("utf-8")
        
        latency_ms = (time.perf_counter() - start) * 1000
        logger.info(f"TTS synthesis complete ({latency_ms:.1f}ms, {len(wav_bytes)} bytes)")
        
        return audio_b64, round(latency_ms, 2)

    def _synthesize_piper(self, text: str) -> bytes:
        """Synthesize using Piper TTS Python API (in-process, no subprocess)."""
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wf:
            self._piper_voice.synthesize(text, wf, length_scale=1.0)
        return buffer.getvalue()

    def _synthesize_fallback(self, text: str) -> bytes:
        """Generate a simple WAV file as fallback when Piper is not available."""
        sample_rate = 22050
        duration = max(0.5, len(text) * 0.06)
        num_samples = int(sample_rate * duration)
        
        samples = []
        for i in range(num_samples):
            t = i / sample_rate
            freq = 220 + 100 * math.sin(2 * math.pi * 2 * t)
            amplitude = 0.3 * math.sin(2 * math.pi * freq * t)
            amplitude *= max(0, 1 - t / duration)
            samples.append(max(-32768, min(32767, int(amplitude * 32767))))
        
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
        
        return buffer.getvalue()

    def save_wav(self, wav_b64: str, output_path: str) -> str:
        """Save base64-encoded WAV to file."""
        wav_bytes = base64.b64decode(wav_b64)
        with open(output_path, "wb") as f:
            f.write(wav_bytes)
        return output_path


def get_tts_engine() -> TTSEngine:
    """Get singleton TTSEngine instance."""
    global _tts_instance
    if _tts_instance is None:
        _tts_instance = TTSEngine()
    return _tts_instance

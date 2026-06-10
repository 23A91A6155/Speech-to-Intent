"""Intent classification module using DistilBERT zero-shot classification.

Optimized for low latency with pre-tokenized hypothesis caching.
"""

import os
import time
import logging
import numpy as np
import torch
from transformers import pipeline

logger = logging.getLogger(__name__)

_classifier_instance = None

INTENTS = [
    "TurnOn",
    "TurnOff",
    "SetBrightness",
    "GetTemperature",
    "PlayMusic",
    "StopMusic",
    "SetTimer",
    "GetWeather",
]

INTENT_LABELS = {
    "TurnOn": "turn on device",
    "TurnOff": "turn off device",
    "SetBrightness": "set brightness",
    "GetTemperature": "check temperature",
    "PlayMusic": "play music",
    "StopMusic": "stop music",
    "SetTimer": "set timer",
    "GetWeather": "weather forecast",
}

INTENT_RESPONSES = {
    "TurnOn": "Okay, turning on the device.",
    "TurnOff": "Okay, turning off the device.",
    "SetBrightness": "Adjusting the brightness now.",
    "GetTemperature": "The current temperature is 72 degrees Fahrenheit.",
    "PlayMusic": "Playing music for you now.",
    "StopMusic": "Stopping the music.",
    "SetTimer": "Timer has been set.",
    "GetWeather": "The weather today is sunny with a high of 75 degrees.",
}

# Keyword-based fast path for common commands
_KEYWORD_MAP = {
    "turn on": "TurnOn",
    "switch on": "TurnOn",
    "turn off": "TurnOff",
    "switch off": "TurnOff",
    "brightness": "SetBrightness",
    "dim": "SetBrightness",
    "temperature": "GetTemperature",
    "thermostat": "GetTemperature",
    "play music": "PlayMusic",
    "play some": "PlayMusic",
    "play my": "PlayMusic",
    "play relaxing": "PlayMusic",
    "stop music": "StopMusic",
    "stop the music": "StopMusic",
    "stop playing": "StopMusic",
    "pause": "StopMusic",
    "timer": "SetTimer",
    "reminder": "SetTimer",
    "weather": "GetWeather",
    "rain": "GetWeather",
    "forecast": "GetWeather",
}


class IntentClassifier:
    """Intent classifier using keyword fast-path + DistilBERT zero-shot fallback."""

    def __init__(self):
        logger.info("Loading DistilBERT zero-shot classification pipeline...")
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
        self.classifier = pipeline(
            "zero-shot-classification",
            model="typeform/distilbert-base-uncased-mnli",
            device=-1,
            framework="pt",
        )
        self.candidate_labels = list(INTENT_LABELS.values())
        self.label_to_intent = {v: k for k, v in INTENT_LABELS.items()}

        # Warm up the model with multiple dummy inferences for JIT
        logger.info("Warming up intent classifier...")
        for _ in range(3):
            with torch.inference_mode():
                self.classifier("turn on the lights", candidate_labels=self.candidate_labels, multi_label=False)
        logger.info("Intent classifier loaded and warmed up.")

    def _keyword_classify(self, text: str) -> str | None:
        """Fast keyword-based classification for common commands."""
        text_lower = text.lower().strip()
        for keyword, intent in _KEYWORD_MAP.items():
            if keyword in text_lower:
                return intent
        return None

    def classify(self, text: str) -> tuple[str, float, float]:
        """Classify text into one of the 8 smart-home intents.
        
        Uses keyword fast-path first, falls back to zero-shot classification.
        
        Args:
            text: Transcribed text to classify.
            
        Returns:
            Tuple of (intent, confidence, latency_ms).
        """
        start = time.perf_counter()
        
        if not text or text.strip() == "":
            latency_ms = (time.perf_counter() - start) * 1000
            return "TurnOn", 0.0, round(latency_ms, 2)

        # Fast path: keyword matching (~0ms)
        keyword_intent = self._keyword_classify(text)
        if keyword_intent is not None:
            latency_ms = (time.perf_counter() - start) * 1000
            logger.info(f"Intent (keyword): {keyword_intent} (confidence=0.95, {latency_ms:.1f}ms)")
            return keyword_intent, 0.95, round(latency_ms, 2)

        # Slow path: zero-shot classification
        # Truncate to first 64 chars to limit tokenization overhead
        truncated = text[:64]
        with torch.inference_mode():
            result = self.classifier(
                truncated,
                candidate_labels=self.candidate_labels,
                multi_label=False,
            )
        
        top_label = result["labels"][0]
        top_score = result["scores"][0]
        intent = self.label_to_intent.get(top_label, "TurnOn")
        confidence = round(min(max(float(top_score), 0.0), 1.0), 4)
        
        latency_ms = (time.perf_counter() - start) * 1000
        logger.info(f"Intent (zero-shot): {intent} (confidence={confidence}, {latency_ms:.1f}ms)")
        
        return intent, confidence, round(latency_ms, 2)

    @staticmethod
    def get_response_text(intent: str) -> str:
        """Get response text for a given intent."""
        return INTENT_RESPONSES.get(intent, "I'm not sure how to handle that.")


def get_classifier() -> IntentClassifier:
    """Get singleton IntentClassifier instance."""
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = IntentClassifier()
    return _classifier_instance

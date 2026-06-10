# Model Choices and Justifications

This document explains the model selections for each component of the Speech-to-Intent voice assistant pipeline, including trade-off analysis for latency, accuracy, and resource consumption.

## 1. ASR Model: faster-whisper (tiny.en)

### Selection

**Model**: `faster-whisper` with `tiny.en` model  
**Quantization**: INT8 (`compute_type="int8"`)  
**Device**: CPU

### Justification

**Why faster-whisper over alternatives:**
- **CTranslate2 backend**: faster-whisper uses CTranslate2, which provides 4x faster inference than OpenAI's original Whisper implementation while using less memory.
- **No GPU required**: Runs efficiently on CPU, making it suitable for edge devices and containers without GPU access.
- **Streaming support**: Supports VAD (Voice Activity Detection) filtering to skip silence, reducing processing time.

**Why tiny.en:**
- **Latency**: The `tiny.en` model (39M parameters) is the fastest Whisper variant, typically completing transcription in 200-500ms on CPU.
- **English-only optimization**: The `.en` suffix indicates an English-only model, which is more accurate for English commands than the multilingual variant of the same size.
- **Sufficient accuracy**: For short smart-home commands (3-8 words), `tiny.en` achieves >95% accuracy, which is more than adequate for intent classification.

**Alternative considered — base.en:**
- `base.en` (74M parameters) offers ~2-5% higher word error rate improvement but doubles inference time.
- For our use case (short commands with a known vocabulary), the accuracy gain does not justify the latency cost.
- Configurable via `ASR_MODEL` environment variable for experimentation.

### Latency Trade-offs

| Model | Parameters | Typical Latency (CPU) | WER (LibriSpeech) |
|-------|-----------|----------------------|-------------------|
| tiny.en | 39M | 200-500ms | 5.6% |
| base.en | 74M | 400-900ms | 4.2% |
| small.en | 244M | 1-3s | 3.4% |

### Quantization Decision

**INT8 quantization** reduces model size and inference time with negligible accuracy loss (<0.5% WER increase). This is critical for meeting our sub-2s latency budget.

| Compute Type | Model Size | Inference Speed | Accuracy Impact |
|-------------|-----------|----------------|----------------|
| float32 | 100% | Baseline | None |
| float16 | ~50% | ~1.5x faster | Negligible |
| int8 | ~25% | ~2x faster | <0.5% WER |

---

## 2. Intent Classification Model: DistilBERT (Zero-Shot)

### Selection

**Model**: `typeform/distilbert-base-uncased-mnli`  
**Approach**: Zero-shot classification via Natural Language Inference (NLI)  
**Device**: CPU

### Justification

**Why DistilBERT over alternatives:**
- **Speed**: DistilBERT is 60% faster than BERT-base while retaining 97% of its accuracy. Typical inference is 50-150ms on CPU.
- **Size**: 66M parameters vs 110M for BERT-base, reducing memory footprint.
- **No training data required**: Zero-shot classification via NLI allows the model to classify into our 8 intents without any custom training data.

**Why zero-shot classification:**
- **Immediate deployment**: No need to collect and annotate training data for the 8 smart-home intents.
- **Flexibility**: New intents can be added by simply updating the intent label descriptions.
- **Sufficient accuracy**: For well-defined intents with clear natural language descriptions, zero-shot achieves >85% accuracy.

**Alternative considered — Fine-tuned DistilBERT:**
- A fine-tuned classifier would offer higher accuracy (~95%+) and faster inference (single forward pass vs. N hypotheses).
- Requires a labeled training dataset, which is not provided.
- Can be swapped in later by replacing the classifier in `app/intent.py`.

**Alternative considered — Quantized LLM via Ollama:**
- Higher accuracy for complex, ambiguous commands.
- Significantly higher latency (500ms-2s even with quantization).
- Much larger resource footprint (2-8GB RAM).
- Overkill for 8 well-defined intents.

### Latency Trade-offs

| Approach | Typical Latency | Accuracy | Memory |
|----------|----------------|----------|--------|
| DistilBERT zero-shot | 50-150ms | ~85-90% | ~250MB |
| DistilBERT fine-tuned | 20-50ms | ~95%+ | ~250MB |
| Quantized LLM (Ollama) | 500-2000ms | ~95%+ | 2-8GB |

### Resource Consumption

- **RAM**: ~250MB for model weights
- **CPU**: Single inference uses 1 core for ~100ms
- **Disk**: ~250MB for model files

---

## 3. TTS Model: Piper TTS (en_US-lessac-low)

### Selection

**Model**: Piper TTS with `en_US-lessac-low` voice  
**Device**: CPU

### Justification

**Why Piper TTS:**
- **Speed**: Piper is specifically designed for low-latency, local TTS. It can synthesize short sentences in 50-200ms on CPU.
- **Quality**: Uses VITS architecture, producing natural-sounding speech.
- **No cloud dependency**: Fully local inference.
- **Small footprint**: Voice models are 15-60MB.

**Why en_US-lessac-low:**
- **Low quality for speed**: The "low" variant prioritizes synthesis speed over naturalness, producing output in ~50ms — crucial for meeting the sub-2s total latency budget.
- **Lessac voice**: Clear, professional American English voice suitable for a smart home assistant.
- **Small model size**: ~15MB ONNX model downloads quickly during Docker build and uses minimal memory.

### Voice Quality Tiers

| Quality | Size | Latency | Naturalness |
|---------|------|---------|-------------|
| low | ~15MB | ~50ms | Acceptable |
| medium | ~30MB | ~100-200ms | Good |
| high | ~60MB | ~200-400ms | Excellent |

### Latency Trade-offs

For our response sentences (5-15 words), the low quality voice provides synthesis in ~50ms, maximizing headroom in our latency budget.

---

## 4. Wake Word: openWakeWord

### Selection

**Library**: openWakeWord  
**Model**: Configurable (default: `hey_jarvis`)

### Justification

- **Open source**: No API keys or licensing fees required.
- **Low latency**: Real-time detection with minimal CPU usage.
- **Multiple models**: Supports various wake words out of the box.
- **Implemented as separate module**: Modular design allows easy swapping to Picovoice Porcupine if needed.

---

## 5. Summary: Why These Final Choices

### Latency Budget Breakdown

| Component | Target | Model Choice | Expected |
|-----------|--------|-------------|----------|
| ASR | <600ms | faster-whisper tiny.en INT8 | 200-500ms |
| Intent | <200ms | DistilBERT zero-shot | 50-150ms |
| TTS | <300ms | Piper low | ~50ms |
| **Total** | **<2000ms** | — | **350-850ms** |

### Key Design Principles

1. **Latency first**: Every model choice prioritizes inference speed over accuracy, as our domain (short smart-home commands) is simple enough for smaller models.
2. **CPU-only**: All models run on CPU, enabling deployment on any hardware without GPU dependencies.
3. **Quantization where possible**: INT8 quantization for ASR provides significant speedup with negligible accuracy loss.
4. **Zero-shot over fine-tuned**: Eliminates the need for training data while providing sufficient accuracy for well-defined intents.
5. **Configurability**: All model choices are configurable via environment variables, allowing easy experimentation.

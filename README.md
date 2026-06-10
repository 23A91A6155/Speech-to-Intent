# Speech-to-Intent Voice Assistant

A fully local, end-to-end voice assistant pipeline with sub-2-second latency. The system processes voice commands through a complete pipeline: Speech-to-Text (ASR), Intent Classification (NLU), and Text-to-Speech (TTS), all exposed through a REST API and fully containerized with Docker.

## Project Overview

This project implements a low-latency voice assistant designed for smart home control. It processes audio commands locally without any cloud dependencies, ensuring privacy and speed.

### Supported Intents

| Intent | Description | Example Command |
|--------|-------------|----------------|
| TurnOn | Turn on a device | "Turn on the lights" |
| TurnOff | Turn off a device | "Turn off the fan" |
| SetBrightness | Adjust brightness | "Set brightness to 50 percent" |
| GetTemperature | Check temperature | "What's the temperature?" |
| PlayMusic | Play music | "Play some music" |
| StopMusic | Stop music | "Stop the music" |
| SetTimer | Set a timer | "Set a timer for 5 minutes" |
| GetWeather | Check weather | "What's the weather today?" |

### Architecture

```
Audio Input (.wav)
    │
    ▼
┌──────────────┐
│   ASR        │  faster-whisper (tiny.en, INT8)
│   Module     │  → transcribed text
└──────┬───────┘
       │
       ▼
┌──────────────┐
│   Intent     │  DistilBERT zero-shot classifier
│   Classifier │  → intent + confidence
└──────┬───────┘
       │
       ▼
┌──────────────┐
│   TTS        │  Piper TTS
│   Module     │  → response audio (WAV, Base64)
└──────────────┘
```

## Setup Instructions

### Prerequisites

- Docker and Docker Compose installed
- At least 4GB RAM available
- No GPU required (CPU-optimized)

### Quick Start

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd Speech-to-Intent
   ```

2. Create environment file:
   ```bash
   cp .env.example .env
   ```

3. Build and run with Docker Compose:
   ```bash
   docker-compose up --build
   ```

4. Wait for the health check to pass (models are loaded on first startup).

## Docker Build Instructions

### Build the Docker Image

```bash
docker-compose build
```

This will:
- Install all system and Python dependencies
- Download ML models (faster-whisper, DistilBERT, Piper TTS)
- Configure the application

### Start with Docker Compose

```bash
docker-compose up
```

The service will:
- Build automatically if not already built
- Start the FastAPI server on port 8000
- Run a health check every 30 seconds
- Require no manual intervention

To run in detached mode:
```bash
docker-compose up -d
```

To stop:
```bash
docker-compose down
```

## API Usage

### Health Check

```
GET /health
```

Response:
```json
{
  "status": "ok"
}
```

### Process Intent

```
POST /process-intent
Content-Type: multipart/form-data
Field: audio (.wav file)
```

### Example curl Request

```bash
curl -X POST \
  http://localhost:8000/process-intent \
  -F "audio=@sample_command.wav"
```

### Example API Response

```json
{
  "transcribed_text": "turn on the lights",
  "intent": "TurnOn",
  "confidence": 0.9234,
  "response_audio_b64": "UklGRi4AAABXQVZFZm10IBAAAA...",
  "latencies_ms": {
    "asr": 342.15,
    "intent": 89.43,
    "tts": 156.78,
    "total": 592.36
  }
}
```

### Error Responses

**No file provided (400):**
```bash
curl -X POST http://localhost:8000/process-intent
```
```json
{
  "detail": "No audio file provided. Please upload a .wav file."
}
```

**Invalid file format (400):**
```bash
curl -X POST http://localhost:8000/process-intent -F "audio=@file.mp3"
```
```json
{
  "detail": "Invalid file format: 'file.mp3'. Only .wav files are accepted."
}
```

## Benchmark Execution Instructions

### Running the Benchmark

With the application running (via `docker-compose up`), execute:

```bash
python benchmark.py
```

Or with the benchmark shell script:
```bash
bash run_benchmark.sh
```

The benchmark will:
1. Generate 25 synthetic WAV command files in `benchmark/`
2. Send each file to the `/process-intent` endpoint
3. Collect latency measurements for ASR, Intent, TTS, and Total
4. Compute p50, p95, and p99 percentiles
5. Save results to `results/latency_report.json`

### Latency Report

The benchmark generates `results/latency_report.json` with the following structure:

```json
{
  "asr_ms": {
    "p50": 245.32,
    "p95": 412.56,
    "p99": 498.71
  },
  "intent_ms": {
    "p50": 67.89,
    "p95": 112.34,
    "p99": 145.67
  },
  "tts_ms": {
    "p50": 123.45,
    "p95": 198.76,
    "p99": 234.56
  },
  "total_ms": {
    "p50": 456.78,
    "p95": 789.12,
    "p99": 945.23
  }
}
```

All values are floating-point milliseconds. The target performance metric is:

```
total_ms.p95 < 2000.0
```

### How Latency Reports Are Generated

1. **Data Collection**: Each of the 25 benchmark requests returns per-stage latencies from the API response.
2. **Aggregation**: Latencies are grouped by stage (ASR, Intent, TTS, Total).
3. **Percentile Calculation**: NumPy's `percentile()` function computes p50 (median), p95, and p99.
4. **Output**: Results are serialized to JSON and written to `results/latency_report.json`.

## Environment Variables

See `.env.example` for all configurable variables:

| Variable | Default | Description |
|----------|---------|-------------|
| ASR_MODEL | tiny.en | Whisper model size (tiny.en, base.en) |
| ASR_COMPUTE_TYPE | int8 | Compute type for quantization |
| PIPER_VOICE | en_US-lessac-low | Piper TTS voice model |
| HOST | 0.0.0.0 | Server bind address |
| PORT | 8000 | Server port |
| WAKE_WORD_MODEL | hey_jarvis | Wake word model name |

## Project Structure

```
.
├── app/
│   ├── __init__.py          # Package init
│   ├── api.py               # FastAPI endpoints
│   ├── pipeline.py          # Pipeline orchestrator
│   ├── wake_word.py         # Wake word detection module
│   ├── asr.py               # ASR (faster-whisper)
│   ├── intent.py            # Intent classification (DistilBERT)
│   └── tts.py               # TTS (Piper)
├── models/                  # Model weights directory
├── results/                 # Benchmark results
├── benchmark/               # Sample WAV files
├── Dockerfile               # Docker image definition
├── docker-compose.yml       # Docker Compose configuration
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variable template
├── README.md                # This file
├── MODEL_CHOICES.md         # Model selection justification
├── benchmark.py             # Benchmark script
└── main.py                  # Application entrypoint
```

## License

This project is for educational and research purposes.

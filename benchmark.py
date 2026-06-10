#!/usr/bin/env python3
"""
Benchmark script for the Speech-to-Intent Voice Assistant.

Generates synthetic WAV command files, sends them to the /process-intent endpoint,
collects latency measurements, computes percentiles, and saves results to
results/latency_report.json.

Usage:
    python benchmark.py [--url URL] [--num-requests N]
"""

import os
import io
import sys
import json
import math
import wave
import struct
import time
import argparse
import numpy as np
import requests

# Benchmark commands - representative smart home voice commands
BENCHMARK_COMMANDS = [
    "turn on the living room lights",
    "turn off the bedroom fan",
    "set brightness to fifty percent",
    "what is the temperature inside",
    "play some jazz music",
    "stop the music please",
    "set a timer for ten minutes",
    "what is the weather today",
    "turn on the kitchen lights",
    "turn off the hallway light",
    "set the brightness to maximum",
    "get the current temperature",
    "play my favorite playlist",
    "stop playing music",
    "set a timer for five minutes",
    "what is the weather forecast",
    "turn on the porch light",
    "turn off all the lights",
    "dim the lights to thirty percent",
    "check the thermostat",
    "play relaxing music",
    "pause the music",
    "set a reminder for two hours",
    "is it going to rain today",
    "turn on the fan",
]


def generate_wav_file(output_path: str, duration: float = 2.0, sample_rate: int = 16000) -> str:
    """Generate a synthetic WAV file with speech-like audio.

    Creates a WAV file with varying frequency tones that simulate
    the spectral characteristics of speech for benchmarking purposes.

    Args:
        output_path: Path to save the WAV file.
        duration: Duration in seconds.
        sample_rate: Sample rate in Hz.

    Returns:
        Path to the generated WAV file.
    """
    num_samples = int(sample_rate * duration)
    samples = []

    for i in range(num_samples):
        t = i / sample_rate
        # Mix multiple frequencies to simulate speech spectrum
        freq1 = 150 + 50 * math.sin(2 * math.pi * 3 * t)
        freq2 = 300 + 100 * math.sin(2 * math.pi * 5 * t)
        freq3 = 800 + 200 * math.sin(2 * math.pi * 7 * t)

        sample = (
            0.3 * math.sin(2 * math.pi * freq1 * t)
            + 0.2 * math.sin(2 * math.pi * freq2 * t)
            + 0.1 * math.sin(2 * math.pi * freq3 * t)
        )

        # Apply envelope
        envelope = min(1.0, t * 10) * max(0.0, 1.0 - (t - duration + 0.1) * 10)
        sample *= envelope * 0.5

        samples.append(max(-32768, min(32767, int(sample * 32767))))

    with wave.open(output_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))

    return output_path


def generate_benchmark_wavs(benchmark_dir: str, num_files: int = 25) -> list[str]:
    """Generate benchmark WAV files.

    Args:
        benchmark_dir: Directory to save WAV files.
        num_files: Number of files to generate.

    Returns:
        List of paths to generated WAV files.
    """
    os.makedirs(benchmark_dir, exist_ok=True)
    wav_files = []

    for i in range(num_files):
        filename = f"command_{i + 1:02d}.wav"
        filepath = os.path.join(benchmark_dir, filename)

        # Vary duration slightly for each command
        duration = 1.5 + (i % 5) * 0.2
        generate_wav_file(filepath, duration=duration)
        wav_files.append(filepath)

    print(f"Generated {len(wav_files)} benchmark WAV files in {benchmark_dir}/")
    return wav_files


def send_request(url: str, wav_path: str) -> dict | None:
    """Send a WAV file to the /process-intent endpoint.

    Args:
        url: Full URL to the /process-intent endpoint.
        wav_path: Path to the WAV file.

    Returns:
        Parsed JSON response or None on failure.
    """
    try:
        with open(wav_path, "rb") as f:
            files = {"audio": (os.path.basename(wav_path), f, "audio/wav")}
            response = requests.post(url, files=files, timeout=30)

        if response.status_code == 200:
            return response.json()
        else:
            print(f"  Error: HTTP {response.status_code} - {response.text[:200]}")
            return None
    except requests.RequestException as e:
        print(f"  Request failed: {e}")
        return None


def compute_percentiles(values: list[float]) -> dict:
    """Compute p50, p95, p99 percentiles.

    Args:
        values: List of float values.

    Returns:
        Dict with p50, p95, p99 as floats.
    """
    arr = np.array(values)
    return {
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
    }


def run_benchmark(base_url: str, num_requests: int = 25) -> dict:
    """Run the full benchmark suite.

    Args:
        base_url: Base URL of the API (e.g., http://localhost:8000).
        num_requests: Number of benchmark requests to send.

    Returns:
        Latency report dictionary.
    """
    process_url = f"{base_url.rstrip('/')}/process-intent"

    # Step 1: Check health
    print("Checking API health...")
    try:
        health_resp = requests.get(f"{base_url.rstrip('/')}/health", timeout=10)
        health_data = health_resp.json()
        if health_data.get("status") != "ok":
            print(f"Health check failed: {health_data}")
            sys.exit(1)
        print("API is healthy.\n")
    except Exception as e:
        print(f"Cannot reach API at {base_url}: {e}")
        sys.exit(1)

    # Step 2: Generate WAV files
    benchmark_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark")
    wav_files = generate_benchmark_wavs(benchmark_dir, num_files=num_requests)

    # Step 3: Send requests and collect latencies
    asr_latencies = []
    intent_latencies = []
    tts_latencies = []
    total_latencies = []

    print(f"\nRunning {num_requests} benchmark requests...\n")
    print(f"{'#':<4} {'Intent':<18} {'ASR':>8} {'Intent':>8} {'TTS':>8} {'Total':>8}")
    print("-" * 60)

    for i, wav_path in enumerate(wav_files):
        result = send_request(process_url, wav_path)

        if result and "latencies_ms" in result:
            lat = result["latencies_ms"]
            asr_latencies.append(lat["asr"])
            intent_latencies.append(lat["intent"])
            tts_latencies.append(lat["tts"])
            total_latencies.append(lat["total"])

            print(
                f"{i + 1:<4} {result.get('intent', 'N/A'):<18} "
                f"{lat['asr']:>7.1f} {lat['intent']:>7.1f} "
                f"{lat['tts']:>7.1f} {lat['total']:>7.1f}"
            )
        else:
            print(f"{i + 1:<4} {'FAILED':<18}")

    # Step 4: Compute percentiles
    if not total_latencies:
        print("\nNo successful requests. Cannot generate report.")
        sys.exit(1)

    report = {
        "asr_ms": compute_percentiles(asr_latencies),
        "intent_ms": compute_percentiles(intent_latencies),
        "tts_ms": compute_percentiles(tts_latencies),
        "total_ms": compute_percentiles(total_latencies),
    }

    # Step 5: Print summary
    print("\n" + "=" * 60)
    print("LATENCY REPORT SUMMARY")
    print("=" * 60)
    for stage, metrics in report.items():
        print(f"\n  {stage}:")
        for pct, val in metrics.items():
            print(f"    {pct}: {val:.2f} ms")

    # Check performance target
    total_p95 = report["total_ms"]["p95"]
    target = 2000.0
    status = "PASS" if total_p95 < target else "FAIL"
    print(f"\n  Performance Target: total_ms.p95 < {target:.1f} ms")
    print(f"  Actual: {total_p95:.2f} ms")
    print(f"  Result: {status}")
    print("=" * 60)

    return report


def save_report(report: dict, output_path: str):
    """Save latency report to JSON file.

    Args:
        report: Latency report dictionary.
        output_path: Path to save the JSON file.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark the Speech-to-Intent Voice Assistant"
    )
    parser.add_argument(
        "--url",
        default="http://localhost:8000",
        help="Base URL of the API (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--num-requests",
        type=int,
        default=25,
        help="Number of benchmark requests (default: 25)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output path for latency report (default: results/latency_report.json)",
    )

    args = parser.parse_args()

    output_path = args.output or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "results", "latency_report.json"
    )

    report = run_benchmark(args.url, args.num_requests)
    save_report(report, output_path)


if __name__ == "__main__":
    main()

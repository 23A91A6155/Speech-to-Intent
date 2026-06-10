#!/bin/bash
# ===========================================
# Speech-to-Intent Benchmark Runner
# ===========================================
# Usage: bash run_benchmark.sh [BASE_URL]
#
# This script runs the benchmark against the running
# Speech-to-Intent API and generates a latency report.

set -e

BASE_URL="${1:-http://localhost:8000}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "============================================"
echo "Speech-to-Intent Benchmark"
echo "============================================"
echo "API URL: ${BASE_URL}"
echo ""

# Check if API is reachable
echo "Checking API health..."
HEALTH=$(curl -sf "${BASE_URL}/health" 2>/dev/null || echo '{"status":"error"}')
STATUS=$(echo "$HEALTH" | python3 -c "import sys,json; print(json.load(sys.stdin).get('status','error'))" 2>/dev/null || echo "error")

if [ "$STATUS" != "ok" ]; then
    echo "ERROR: API is not healthy at ${BASE_URL}"
    echo "Response: ${HEALTH}"
    echo ""
    echo "Make sure the application is running:"
    echo "  docker-compose up"
    exit 1
fi

echo "API is healthy."
echo ""

# Run benchmark
python3 "${SCRIPT_DIR}/benchmark.py" --url "${BASE_URL}"

echo ""
echo "Benchmark complete. Results saved to results/latency_report.json"

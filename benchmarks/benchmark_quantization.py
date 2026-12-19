
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

OLLAMA_URL = "http://localhost:11434"
MODELS = [
    "qwen2.5:3b",
    "qwen2.5:3b-instruct-fp16",
]

PROMPT = (
    "Explain enterprise AI model orchestration, including "
    "model selection, local inference, provider independence, "
    "and security. Use approximately 150 words."
)

RUNS = 3
TIMEOUT = 300.0


def benchmark_model(model):
    results = []

    print(f"\nBenchmarking {model}")

    for run in range(1, RUNS + 1):
        start = time.perf_counter()

        try:
            response = httpx.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": model,
                    "prompt": PROMPT,
                    "stream": False,
                },
                timeout=TIMEOUT,
            )
            response.raise_for_status()
            data = response.json()

            latency = time.perf_counter() - start
            eval_seconds = data.get("eval_duration", 0) / 1e9
            eval_count = data.get("eval_count", 0)

            speed = (
                eval_count / eval_seconds
                if eval_seconds > 0 else 0
            )

            result = {
                "model": model,
                "run": run,
                "latency_seconds": round(latency, 3),
                "generated_tokens": eval_count,
                "tokens_per_second": round(speed, 2),
                "response": data.get("response", ""),
                "success": True,
            }

            print(
                f"Run {run}: {latency:.2f}s, "
                f"{speed:.2f} tokens/sec"
            )

        except (httpx.HTTPError, ValueError) as exc:
            result = {
                "model": model,
                "run": run,
                "success": False,
                "error": str(exc),
            }

        results.append(result)

    return results


def main():
    all_results = []

    for model in MODELS:
        all_results.extend(benchmark_model(model))

    summaries = []

    for model in MODELS:
        successful = [
            r for r in all_results
            if r["model"] == model and r["success"]
        ]

        if not successful:
            continue

        latencies = [r["latency_seconds"] for r in successful]
        speeds = [r["tokens_per_second"] for r in successful]

        summaries.append({
            "model": model,
            "successful_runs": len(successful),
            "average_latency_seconds": round(
                statistics.mean(latencies), 3
            ),
            "average_tokens_per_second": round(
                statistics.mean(speeds), 2
            ),
            "average_generated_tokens": round(
                statistics.mean(
                    r["generated_tokens"] for r in successful
                ), 2
            ),
        })

    output = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "prompt": PROMPT,
        "runs_per_model": RUNS,
        "summary": summaries,
        "results": all_results,
    }

    output_path = (
        Path(__file__).parent / "quantization_results.json"
    )

    output_path.write_text(
        json.dumps(output, indent=4),
        encoding="utf-8",
    )

    print("\nSummary:")
    for item in summaries:
        print(item)

    print(f"\nSaved results to {output_path}")


if __name__ == "__main__":
    main()

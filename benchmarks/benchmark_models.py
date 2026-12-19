
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

OLLAMA_URL = "http://localhost:11434"

MODELS = [
    "llama3.2:latest",
    "qwen2.5:7b",
]

PROMPT = """
Explain enterprise AI model orchestration.
Cover model selection, local inference, provider
independence, and security in simple terms.
"""

RUNS = 3
TIMEOUT = 300.0


def benchmark_model(model):
    results = []

    print(f"\nBenchmarking {model}...")

    for run in range(1, RUNS + 1):
        try:
            start = time.perf_counter()

            response = httpx.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": model,
                    "prompt": PROMPT,
                    "stream": False
                },
                timeout=TIMEOUT
            )

            response.raise_for_status()
            data = response.json()

            total_seconds = time.perf_counter() - start

            eval_count = data.get("eval_count", 0)
            eval_duration = data.get("eval_duration", 0)
            prompt_count = data.get("prompt_eval_count", 0)

            generation_seconds = (
                eval_duration / 1_000_000_000
            )

            tokens_per_second = (
                eval_count / generation_seconds
                if generation_seconds > 0 else 0
            )

            result = {
                "model": model,
                "run": run,
                "latency_seconds": round(total_seconds, 3),
                "generation_seconds": round(
                    generation_seconds, 3
                ),
                "prompt_tokens": prompt_count,
                "generated_tokens": eval_count,
                "tokens_per_second": round(
                    tokens_per_second, 2
                ),
                "success": True
            }

            results.append(result)

            print(
                f"Run {run}: "
                f"Latency={result['latency_seconds']}s, "
                f"Speed={result['tokens_per_second']} tokens/sec"
            )

        except (httpx.HTTPError, ValueError) as exc:
            print(f"Run {run} failed: {exc}")

            results.append({
                "model": model,
                "run": run,
                "success": False,
                "error": str(exc)
            })

    return results


def summarize_model(model, all_results):
    successful = [
        item for item in all_results
        if item["model"] == model and item["success"]
    ]

    if not successful:
        return {
            "model": model,
            "successful_runs": 0
        }

    latencies = [
        item["latency_seconds"] for item in successful
    ]

    speeds = [
        item["tokens_per_second"] for item in successful
    ]

    return {
        "model": model,
        "successful_runs": len(successful),
        "average_latency_seconds": round(
            statistics.mean(latencies), 3
        ),
        "median_latency_seconds": round(
            statistics.median(latencies), 3
        ),
        "latency_std_deviation": round(
            statistics.stdev(latencies), 3
        ) if len(latencies) > 1 else 0,
        "average_generation_seconds": round(
            statistics.mean(
                item["generation_seconds"]
                for item in successful
            ), 3
        ),
        "average_prompt_tokens": round(
            statistics.mean(
                item["prompt_tokens"]
                for item in successful
            ), 2
        ),
        "average_generated_tokens": round(
            statistics.mean(
                item["generated_tokens"]
                for item in successful
            ), 2
        ),
        "average_tokens_per_second": round(
            statistics.mean(speeds), 2
        )
    }


def main():
    all_results = []

    for model in MODELS:
        all_results.extend(benchmark_model(model))

    summaries = [
        summarize_model(model, all_results)
        for model in MODELS
    ]

    output = {
        "benchmark_timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "runs_per_model": RUNS,
        "prompt": PROMPT.strip(),
        "results": all_results,
        "summary": summaries
    }

    output_path = (
        Path(__file__).parent / "benchmark_results.json"
    )

    output_path.write_text(
        json.dumps(output, indent=4),
        encoding="utf-8"
    )

    print("\nBenchmark summary:")

    for item in summaries:
        print(item)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()

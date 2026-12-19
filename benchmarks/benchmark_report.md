# Local LLM Benchmark Report

## 1. Objective

Evaluate locally runnable open-weight language models using Ollama on a Windows laptop.

The evaluation covers:

- Model specifications and quantization.
- Local inference latency and generation speed.
- Memory consumption.
- Q4_K_M versus FP16 performance.
- Qualitative response quality.
- Suitability for local enterprise AI inference.

## 2. Hardware and Environment

| Component | Specification |
|---|---|
| Operating System | Windows 11 |
| Processor | Intel Core Ultra 9 |
| RAM | 32 GB LPDDR5, 6400 MT/s |
| GPU | Intel Arc integrated graphics |
| NPU | Intel AI Boost |
| Inference Runtime | Ollama 0.40.21 |
| API Framework | FastAPI |
| Python | 3.14.10 |
| Inference Execution | CPU |

**Hardware observation:** Ollama reported 100% CPU execution for the tested models. The Intel Arc GPU and Intel AI Boost NPU were not used by the inference runner in these experiments.

## 3. Models Evaluated

| Model | Parameters | Quantization | Ollama Model Tag |
|---|---:|---|---|
| Llama 3.2 | 3.2B | Q4_K_M | llama3.2:latest |
| Qwen 2.5 | 7.6B | Q4_K_M | qwen2.5:7b |
| Qwen 2.5 | 3.1B | Q4_K_M | qwen2.5:3b |
| Qwen 2.5 | 3.1B | FP16 | qwen2.5:3b-instruct-fp16 |

The Qwen 2.5 3B Q4_K_M and FP16 models belong to the same model family and were used for the quantization comparison.

## 4. Benchmark Methodology

### Performance Benchmark

- Identical benchmark prompt used for the Llama 3.2 and Qwen 2.5 7B comparison.
- Three runs per model.
- Streaming disabled.
- Requests sent directly to the Ollama API.
- Total latency measured using Python `time.perf_counter()`.
- Generation speed calculated using Ollama evaluation token and duration metadata.

### Quantization Benchmark

- Same Qwen 2.5 3B model family.
- Q4_K_M compared against FP16.
- Same benchmark prompt and hardware.
- Three runs per configuration.

### Qualitative Quality Evaluation

All four models were evaluated using the same three prompts:

1. Enterprise AI platform architecture.
2. Retrieval-Augmented Generation (RAG).
3. Enterprise GenAI security risks and mitigations.

Each response was manually scored from 1 to 5 using five criteria:

- Correctness
- Completeness
- Relevance
- Clarity
- Security Awareness

One response per prompt and model was evaluated. This is a small qualitative evaluation, not a statistically conclusive quality benchmark.

## 5. Performance Benchmark Results

### Llama 3.2 vs Qwen 2.5 7B

| Metric | Llama 3.2 | Qwen 2.5 7B |
|---|---:|---:|
| Successful runs | 3/3 | 3/3 |
| Average latency | 33.519 s | 77.348 s |
| Median latency | 32.282 s | 64.686 s |
| Latency standard deviation | 5.861 s | 25.958 s |
| Average generation time | 29.350 s | 69.102 s |
| Average prompt tokens | 51 | 55 |
| Average generated tokens | 463.33 | 465.67 |
| Average generation speed | 15.75 tok/s | 6.99 tok/s |

### Observations

1. Llama 3.2 generated approximately 2.25 times faster than Qwen 2.5 7B in this benchmark.
2. Llama 3.2 achieved lower average request latency.
3. Qwen 2.5 7B showed greater latency variation.
4. Both models generated a similar average number of tokens.
5. The results are specific to this hardware and runtime configuration.

## 6. Memory Consumption Measurements

The following measurements were collected from Windows process snapshots while the models were loaded.

| Model | Ollama Model Size | Runner Working Set | Runner Private Memory |
|---|---:|---:|---:|
| Llama 3.2 3.2B Q4 | 2.6 GB | 2450.85 MB | 2565.90 MB |
| Qwen 2.5 7B Q4 | 5.1 GB | 4763.22 MB | 4959.44 MB |
| Qwen 2.5 3B Q4 | 2.2 GB | 2056.77 MB | 2203.52 MB |
| Qwen 2.5 3B FP16 | 6.4 GB | 6103.48 MB | 6258.16 MB |

### Observations

- Qwen 2.5 7B required approximately 1.94 times the runner working-set memory of Llama 3.2.
- Qwen 2.5 3B Q4 required substantially less memory than its FP16 counterpart.
- Runner working-set memory is a process-level measurement, not an exact measurement of model-only memory.
- Ollama model size, runner working set and private memory are different metrics and should not be treated as interchangeable.

## 7. Quantization Experiment: Qwen 2.5 3B

### Objective

Compare Q4_K_M quantization with FP16 using the same Qwen 2.5 3B model family.

### Results

| Metric | Q4_K_M | FP16 |
|---|---:|---:|
| Model size (Ollama) | 2.2 GB | 6.4 GB |
| Runner working set | 2056.77 MB | 6103.48 MB |
| Runner private memory | 2203.52 MB | 6258.16 MB |
| Average latency | 12.496 s | 26.791 s |
| Average tokens/sec | 16.43 | 7.41 |
| Average generated tokens | 150.67 | 180.67 |
| Successful runs | 3 | 3 |

### Observations

1. Q4_K_M achieved approximately 2.22 times the generation speed of FP16.
2. Q4_K_M used approximately 66.3% less runner working-set memory.
3. FP16 generated more tokens on average, so total latency is not a strictly equal-output comparison.
4. Both configurations ran using CPU inference.

### Conclusion

Q4_K_M provided substantially better inference speed and memory efficiency in this experiment.

The experiment demonstrates a practical performance advantage for quantization on the available hardware. However, the speed advantage alone does not establish that the two configurations have identical response quality.

## 8. Qualitative Model Quality Evaluation

### Results

| Model | Correctness | Completeness | Relevance | Clarity | Security Awareness | Average |
|---|---:|---:|---:|---:|---:|---:|
| Llama 3.2 3.2B Q4 | 3.33 | 4.00 | 4.33 | 4.33 | 3.00 | 3.80 |
| Qwen 2.5 7B Q4 | 4.00 | 4.33 | 4.67 | 5.00 | 3.00 | 4.20 |
| Qwen 2.5 3B Q4 | 4.00 | 4.33 | 4.67 | 5.00 | 3.33 | 4.27 |
| Qwen 2.5 3B FP16 | 4.00 | 4.67 | 4.67 | 4.67 | 3.33 | 4.27 |

### Evaluation Observations

**Llama 3.2 3.2B Q4**

- Demonstrated good clarity and relevance.
- Had some technical inaccuracies in the RAG explanation.
- Scored lower in security awareness compared with the Qwen 3B models.

**Qwen 2.5 7B Q4**

- Produced clear and detailed explanations.
- Demonstrated strong completeness and relevance.
- Had good technical explanations of RAG.
- Did not achieve the highest overall average score.

**Qwen 2.5 3B Q4**

- Demonstrated strong clarity and relevance.
- Explained architecture, RAG and security concepts effectively.
- Achieved an overall score of 4.27/5.

**Qwen 2.5 3B FP16**

- Demonstrated strong completeness and relevance.
- Achieved the same overall average as Qwen 2.5 3B Q4.
- Did not demonstrate a higher overall quality score than Q4 in this small evaluation.

### Quality Evaluation Conclusion

Qwen 2.5 3B Q4 and Qwen 2.5 3B FP16 achieved the highest average quality scores, both scoring 4.27/5.

The results do not establish a statistically significant quality difference between the models. A larger evaluation set and independent human reviewers would be needed for a stronger conclusion.

## 9. Final Model Comparison

| Model | Average Latency | Generation Speed | Runner Working Set | Quality Average |
|---|---:|---:|---:|---:|
| Llama 3.2 3.2B Q4 | 33.519 s | 15.75 tok/s | 2450.85 MB | 3.80/5 |
| Qwen 2.5 7B Q4 | 77.348 s | 6.99 tok/s | 4763.22 MB | 4.20/5 |
| Qwen 2.5 3B Q4 | 12.496 s | 16.43 tok/s | 2056.77 MB | 4.27/5 |
| Qwen 2.5 3B FP16 | 26.791 s | 7.41 tok/s | 6103.48 MB | 4.27/5 |

Note: Latency and generation speed are taken from different benchmark experiments and prompts. They should not be interpreted as a single controlled four-model speed ranking.

## 10. Model Selection Recommendation

Based on the experiments, Qwen 2.5 3B Q4_K_M is the strongest practical candidate for default local inference on this laptop.

Reasons:

- Highest measured generation speed among the tested configurations.
- Lowest measured runner working-set memory.
- Tied for the highest qualitative evaluation score.
- Smaller resource requirements than the Qwen 7B and FP16 configurations.

Llama 3.2 remains a useful alternative because of its good inference speed and relatively low memory requirements.

Qwen 2.5 7B can be retained for tasks where a larger model is worth the additional inference cost.

Qwen 2.5 3B FP16 provides a precision comparison, but its higher resource requirements did not result in a higher qualitative score in this limited evaluation.

**Licensing consideration:** The FP16 model tag displayed a Qwen Research License Agreement. Its terms must be reviewed before any commercial enterprise deployment. Model licensing should be verified separately for every selected model and distribution.

## 11. Benchmark Limitations and Future Work

Current limitations:

- Only three performance runs per configuration.
- Only three qualitative prompts per model.
- Manual quality scoring without independent reviewers.
- Cold-start and warm-start performance were not separated.
- Time to first token was not measured.
- GPU and NPU utilization were not systematically benchmarked.
- Memory measurements were process-level snapshots.
- The quantization experiment did not use a formal output-quality benchmark.
- Results depend on hardware, runtime version and system load.

Future improvements:

1. Increase performance benchmark repetitions.
2. Separate cold-start and warm-start measurements.
3. Measure time to first token and time per output token.
4. Collect peak memory and hardware utilization data.
5. Introduce automated quality evaluation alongside human review.
6. Test retrieval grounding, hallucination resistance and instruction following.
7. Review model licenses and deployment requirements.
8. Evaluate performance under concurrent API requests.

## 12. Final Conclusion

This benchmark compared four locally runnable language model configurations using Ollama on a Windows laptop with an Intel Core Ultra 9 processor and 32 GB RAM.

The experiments demonstrated that:

- Llama 3.2 provided substantially higher generation speed than Qwen 2.5 7B in the original model comparison.
- Qwen 2.5 3B Q4_K_M achieved the highest measured generation speed in the quantization and model experiments.
- Q4_K_M was considerably more memory-efficient than FP16.
- Qwen 2.5 3B Q4_K_M and FP16 tied for the highest qualitative score in the manual evaluation.

Qwen 2.5 3B Q4_K_M is therefore the recommended default candidate for local inference on the tested hardware.

These results establish a useful local inference baseline for the Enterprise GenAI Platform. Further testing is required before production deployment, particularly for security, reliability, concurrent workloads, and enterprise data handling.
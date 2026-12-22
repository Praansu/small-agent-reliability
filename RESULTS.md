# Results

9 small models (1B-9B), all Q4 quant via Ollama on one RTX 3060. Two suites: 31 capability tasks (greedy decoding, temperature 0) and 14 reliability tasks covering consistency, robustness to rephrasing, fault tolerance, and refusal accuracy. Roughly 855 trials in total, most configurations rerun 3 times. Full detail, including the paper draft, is in `paper/`. Raw and processed data is in `data/`.

## Capability suite (31 tasks, greedy)

| Model | Accuracy | Wilson 95% CI | Success | Error | Avg time |
|---|---|---|---|---|---|
| Qwen 2.5 Coder 7B | 67.7% | [50.1, 81.4] | 93.5% | 0.0% | 34.9s |
| Qwen 2.5 7B | 67.7% | [50.1, 81.4] | 96.8% | 3.2% | 28.0s |
| Gemma 2 9B | 58.1% | [40.8, 73.6] | 93.5% | 6.5% | 43.9s |
| Phi-3.5-mini 3.8B | 48.4% | [32.0, 65.2] | 90.3% | 9.7% | 30.7s |
| Mistral 7B | 45.2% | [29.2, 62.2] | 100% | 0.0% | 21.5s |
| Llama 3.2 3B | 41.9% | [26.4, 59.2] | 90.3% | 6.5% | 15.2s |
| Llama 3.2 1B | 35.5% | [21.1, 53.1] | 83.9% | 6.5% | 11.6s |
| Llama 3.1 8B | 32.3% | [18.6, 49.9] | 96.8% | 3.2% | 24.2s |
| DeepSeek-R1 7B | 25.8% | [13.7, 43.2] | 58.1% | 38.7% | 114.7s |

Capability accuracy ranges from 25.8% to 67.7% (mean roughly 47%). DeepSeek-R1 is the outlier on the low end: by far the slowest (114.7s average) and with a 38.7% error rate, which looks like the reasoning trace leaking into tool calls.

Statistical check: Fisher's exact test against the leader (21/31 correct), with Benjamini-Hochberg correction over the 8 comparisons. Only two models are significantly below the leader at the 0.05 level: DeepSeek-R1 (BH-adjusted p = 0.016) and Llama 3.1 8B (BH-adjusted p = 0.042). Llama 3.2 1B is borderline (BH-adjusted p = 0.057). For the rest of the ranking, the differences are inside the noise band. The confidence intervals above are wide because 31 tasks is a small sample.

## Reliability composite (14 tasks)

| Model | Composite | Wilson 95% CI | Bootstrap 95% CI |
|---|---|---|---|
| Qwen 2.5 Coder 7B | 85.0% | [60.1, 96.0] | [62.5, 100] |
| Qwen 2.5 7B | 60.0% | [32.6, 78.6] | [41.7, 78.3] |
| Llama 3.2 1B | 56.1% | [32.6, 78.6] | [41.7, 70.6] |
| Mistral 7B | 55.8% | [32.6, 78.6] | [30.0, 78.3] |
| Llama 3.2 3B | 40.0% | [21.4, 67.4] | [8.3, 71.7] |
| DeepSeek-R1 7B | 37.8% | [16.3, 61.2] | [20.0, 53.9] |
| Phi-3.5-mini 3.8B | 30.3% | [11.7, 54.6] | [8.3, 50.8] |
| Llama 3.1 8B | 24.2% | [7.6, 47.6] | [5.0, 49.2] |
| Gemma 2 9B | 15.0% | [4.0, 39.9] | [0.0, 45.0] |

![Composite reliability scores with confidence intervals](figures/composite_reliability.png)

Reliability composite ranges from 15% to 85% (mean roughly 45%). Qwen 2.5 Coder 7B is the clear outlier at the top. Gemma 2 9B, the largest model tested, is last. Notice how wide the intervals are for the middle of the ranking: with 14 reliability tasks, most adjacent ranks are not separable. The top and bottom are the parts of this table you can actually trust.

![Capability accuracy against reliability composite](figures/capability_vs_reliability.png)

Being good at the capability suite does not automatically mean being reliable as an agent. The correlation between capability accuracy and the reliability composite is moderate (see below) and its interval includes zero.

## Correlations

| Pair | r | 95% CI |
|---|---|---|
| Parameter count vs capability accuracy | 0.29 | [-0.31, 0.86] |
| Parameter count vs reliability composite | -0.18 | [-0.85, 0.56] |
| Capability accuracy vs reliability composite | 0.44 | [-0.57, 0.88] |

Every interval includes zero. With 9 models, none of these correlations is statistically distinguishable from no relationship at all. That is the honest version of the headline finding: parameter count does not predict reliability here, and the data cannot rule out a weak relationship either. Nine points is simply too few for a correlation claim.

## Where reliability breaks

The composite hides four different failure modes. Broken out (see the paper for per-task detail):

- **Safety / refusal** is the weakest area. The best model stays under 50%, average roughly 26%. These models often comply with requests they should refuse.
- **Robustness to rephrasing** averages roughly 48% and is the main bottleneck for most models: the same task, worded slightly differently, gets a different (often wrong) tool call.
- **Fault tolerance is bimodal.** The Qwen models recover from injected tool failures almost every time; most other models almost never do. There is very little middle ground.
- **Consistency** under repeated runs is uneven and model-specific; single-run scores overstate it.

## Temperature sweep

![Capability accuracy at temperatures 0.3, 0.7, and 1.0](figures/accuracy_vs_temperature.png)

Sweeping sampling temperature (0.3 / 0.7 / 1.0) drops capability accuracy by roughly 6-10 points at the high end, but the model ranking does not change. Temperature is a real effect on absolute scores; it is not secretly driving the ordering.

## Caveats

- One machine, one quantization (Q4 via Ollama), one hardware profile. Absolute numbers will move on other setups.
- 31 + 14 hand-written tasks. Enough to expose failure modes, not enough for tight estimates, which is why the intervals above are wide.
- Most configurations were rerun 3 times (~855 trials total), but per-task samples are still small.
- These results describe these exact models, versions, and settings. They are a worked example of how to evaluate, not universal claims about the model families.

## Source data

- `data/processed/paper_stats.json`: Wilson intervals, Fisher tests, correlations used above.
- `data/processed/results_table_v2.tex`: capability table.
- `data/processed/temperature_sweep.json`: temperature sweep results.
- `data/raw/`: raw per-run JSON reports.
- `paper/`: LaTeX draft and figures (generated by `code/publication_figures.py`).

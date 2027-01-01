# Changelog

## 0.2.0 - 2027-01-02

- `sar-eval` CLI (`code/cli.py`): list the 31-task capability suite,
  print the fixed 8-task reproducibility subset, run the subset against
  a local Ollama model, and render subset reports as Markdown tables
  (single or multi-model comparison).
- Installable package via `pyproject.toml`. The core CLI is stdlib-only;
  model runs use the `eval` extras. `llama-cpp-python` stays out of the
  extras (slow source build) and remains available via
  `code/requirements.txt` for GGUF users.
- pytest suite for the CLI (`tests/test_cli.py`) and a GitHub Actions CI
  workflow that installs the package and runs the tests.

## Earlier work

- Full 9-model benchmark (~855 trials, temperature sweep): results,
  confidence intervals and figures in RESULTS.md and figures/.
- NeurIPS-format paper draft in paper/, PDF built in CI and published
  to the rolling paper-latest release.
- Documented 8-task subset rerun in REPRODUCE.md.

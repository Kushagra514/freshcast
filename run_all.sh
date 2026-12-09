#!/usr/bin/env bash
# Full reproduction: pipeline -> rolling backtest -> decision benchmarks. ~2-3 h on a laptop CPU.
set -euo pipefail
export MLFLOW_DISABLE_AGENT_HINT=1
uv run python -m freshcast.pipeline
uv run python -m freshcast.report
uv run python -m freshcast.backtest
uv run python -m freshcast.experiments.capacity_benchmark
uv run python -m freshcast.experiments.markdown_benchmark
uv run python -m freshcast.experiments.cost_sensitivity
uv run python -m freshcast.experiments.dfl_benchmark

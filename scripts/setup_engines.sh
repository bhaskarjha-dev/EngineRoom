#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$HOME/.local/go/bin:$HOME/go/bin:$PATH"

uv python install 3.13 3.12

# Primary vLLM + GuideLLM + Eval environment (Python 3.13)
UV_PROJECT_ENVIRONMENT="$HOME/.venvs/engineroom-vllm" uv sync --locked --python 3.13 --extra vllm --extra eval

# Isolated llm-compressor quantization environment (Python 3.13)
UV_PROJECT_ENVIRONMENT="$HOME/.venvs/engineroom-quant" uv sync --locked --python 3.13 --extra quant

# Isolated SGLang serving server environment (Python 3.12 for prebuilt outlines-core wheels)
uv venv --python 3.12 "$HOME/.venvs/engineroom-sglang"
uv pip install --python "$HOME/.venvs/engineroom-sglang/bin/python" "sglang>=0.5.23"

# Controller envtest binaries
setup-envtest use 1.37.0 --bin-dir "$HOME/.local/share/kubebuilder-envtest" -p path
echo "WSL2 EngineRoom environments ready. Run '~/.venvs/engineroom-vllm/bin/python scripts/run_gpu_study.py --phase status' to inspect GPU progress."

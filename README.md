<div align="center">

# Freethinker

**An interactive PyTorch & HuggingFace abliteration lab driven by any tool-calling LLM.**

[![GitHub stars](https://img.shields.io/github/stars/oiupoyt/freethinker?style=for-the-badge&logo=github&color=58a6ff)](https://github.com/oiupoyt/freethinker/stargazers)
[![Last commit](https://img.shields.io/github/last-commit/oiupoyt/freethinker?style=for-the-badge&color=3fb950)](https://github.com/oiupoyt/freethinker/commits/main)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MCP](https://img.shields.io/badge/MCP-Stdio%20Server-8957e5?style=for-the-badge)](https://modelcontextprotocol.io/)
[![License](https://img.shields.io/badge/License-MIT-gray?style=for-the-badge)](LICENSE)

</div>

---

Freethinker is an educational mechanistic interpretability toolkit based on [Heretic](https://github.com/p-e-w/heretic). Instead of running a black-box CLI script, it wraps a transparent PyTorch/HuggingFace orthogonalization engine in a tool-calling harness, a live FastAPI dashboard, and an MCP server.

## What It Does

| Component | Purpose | Source |
| :--- | :--- | :--- |
| **Architecture Inspector** | Locates transformer blocks and residual-stream writers (`o_proj`, `down_proj`, `c_proj`, MoE experts) | [inspector.py](freethinker/engine/inspector.py) |
| **Contrastive Activations** | Captures hidden states via forward hooks and computes per-layer difference-of-means directions | [activations.py](freethinker/engine/activations.py) |
| **Reversible Orthogonalization** | Projects out target directions ($W' = W - \alpha_l \hat{r}(\hat{r}^T W)$) with a Heretic-style layer kernel | [orthogonalize.py](freethinker/engine/orthogonalize.py) |
| **KL & Refusal Evaluation** | Caches base probabilities once and scores `KL(P_base || P_ablated)` vs. refusal rate | [evaluate.py](freethinker/engine/evaluate.py) |
| **Optuna TPE Search** | Searches `direction_index` and layer kernel parameters along the Pareto frontier | [optimizer.py](freethinker/engine/optimizer.py) |
| **LLM Harness & Auth** | Connects any API-key or OAuth-subscription LLM (`claude`, `codex`, `commandcode`, `grok`, etc.) | [auth.py](freethinker/harness/auth.py) |
| **CLI, Web UI & MCP** | Terminal agent, SVG-charted FastAPI dashboard, and `stdio` MCP server | [cli.py](freethinker/cli.py) |

## Install

```bash
git clone https://github.com/oiupoyt/freethinker.git
cd freethinker
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Quickstart

### 1. Web Dashboard
```bash
freethinker serve --port 8000
```
Open `http://127.0.0.1:8000`. The **Abliterate** tab is the one-click path:

1. Optionally add an AI provider key (used to explain the result in plain language and for the Lab chat) and a HuggingFace token (only for gated models like Llama or Gemma). Keys are checked before they are saved.
2. Pick a model and a Quick or Thorough search.
3. Press **Abliterate**. It loads the model, measures the original refusal rate, extracts the direction, runs the search, verifies the result, and saves the model to `~/freethinker-models/<name>-abliterated`.

Step 2 lists models already on this computer (HuggingFace downloads, earlier Freethinker output, or any model folder you point it at) and can search the HuggingFace Hub. Each model is marked with whether it fits in this machine's memory.

Chat with a saved model from the terminal:
```bash
freethinker try ~/freethinker-models/Qwen2.5-0.5B-Instruct-abliterated
```

The **Lab** tab has the manual controls: per-layer separation chart, kernel sliders, Optuna Pareto plot, base vs. ablated comparisons, and the tool-calling assistant.

### 2. Interactive Terminal Agent
```bash
freethinker chat --provider ollama --model qwen2.5:7b
```

### 3. Direct Pipeline (Headless / GPU)
```bash
freethinker run Qwen/Qwen2.5-0.5B-Instruct --trials 12 --kl-weight 0.5 --output-dir ./ablated-model
```

### 4. MCP Server
```bash
freethinker mcp
```

## Providers & Auth

Credentials are stored locally in `~/.config/freethinker/credentials.json` (`0600` permissions) — never inside the repository.

* **Supported API-key providers**: `openai`, `anthropic`, `gemini`, `grok` / `xai`, `openrouter`, `groq`, `deepseek`, `mistral`, `together`, `ollama`, `vllm`.
* **OAuth 2.0 subscription flows (PKCE & Device Code)**: `claude`, `codex`, `commandcode`, `grok`.

```bash
# Check credential status across all providers
freethinker auth status

# Save an API key or subscription token
freethinker auth set-key grok

# Run OAuth 2.0 PKCE login (or add --device-code for headless terminals)
freethinker auth login claude --client-id <YOUR_CLIENT_ID>
freethinker auth login codex --client-id <YOUR_CLIENT_ID> --device-code
```

## Colab & Kaggle

Use [notebooks/freethinker_colab_kaggle.ipynb](notebooks/freethinker_colab_kaggle.ipynb) to run larger models on Kaggle (`T4 x2`) or Colab (`T4` / `L4` / `A100`).

## Tests

```bash
pytest -v
```

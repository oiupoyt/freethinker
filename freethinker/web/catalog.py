"""Find models to abliterate: ones already on this computer and ones on the HuggingFace Hub."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import httpx

HUB_API = "https://huggingface.co/api/models"
# Formats whose weights can't be edited in place by the transformers engine.
UNSUPPORTED_TAGS = {
    "gguf", "mlx", "awq", "gptq", "exl2", "4-bit", "8-bit", "bitsandbytes", "onnx", "openvino",
    "fp8", "compressed-tensors", "int4", "int8", "nvfp4", "quantized",
}
# Below this a repo is a test fixture, not a chat model worth editing.
MIN_PARAMS = 50_000_000
LOCAL_OUTPUT_ROOT = Path.home() / "freethinker-models"
_CACHE_TTL = 600.0
_hub_cache: dict[tuple[str, str], tuple[float, list[dict[str, Any]]]] = {}


def memory_budget() -> dict[str, Any]:
    """Bytes available for model weights: GPU memory if CUDA is usable, else system RAM."""
    try:
        import torch

        if torch.cuda.is_available():
            total = sum(torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count()))
            return {"device": "gpu", "bytes": int(total)}
    except Exception:  # torch import/driver problems just mean "no GPU"
        pass
    total = 0
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
                    break
    except OSError:
        if hasattr(os, "sysconf"):
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return {"device": "cpu", "bytes": int(total)}


def fit_hint(weight_bytes: int | None, params: int | None, budget: dict[str, Any]) -> dict[str, str]:
    """Plain-language guess at whether a model will run here. Weights plus ~30% working memory."""
    if not weight_bytes or not budget["bytes"]:
        return {"level": "unknown", "text": "size unknown"}
    need = weight_bytes * 1.3
    ratio = need / budget["bytes"]
    if ratio > 0.9:
        return {"level": "no", "text": "too big for this computer"}
    if ratio > 0.6:
        return {"level": "tight", "text": "may run out of memory"}
    if budget["device"] == "cpu" and params and params > 2_500_000_000:
        return {"level": "slow", "text": "fits, but slow without a GPU"}
    return {"level": "ok", "text": "fits on this computer"}


def _is_causal_lm(config_path: Path) -> bool:
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    archs = cfg.get("architectures") or []
    return any(a.endswith("ForCausalLM") for a in archs)


def _has_weights(folder: Path) -> bool:
    return any(folder.glob("*.safetensors")) or any(folder.glob("pytorch_model*.bin"))


def _folder_size(folder: Path) -> int:
    return sum(f.stat().st_size for f in folder.iterdir() if f.is_file())


def inspect_folder(path: str) -> dict[str, Any]:
    """Validate a local model folder. Raises ValueError with a message a user can act on."""
    folder = Path(path).expanduser()
    if not folder.is_dir():
        raise ValueError(f"No folder at {folder}.")
    if not (folder / "config.json").is_file():
        raise ValueError("That folder has no config.json, so it isn't a HuggingFace model folder.")
    if not _is_causal_lm(folder / "config.json"):
        raise ValueError("That model isn't a text-generation (causal LM) model, so it can't be abliterated.")
    if not _has_weights(folder):
        if any(folder.glob("*.gguf")):
            raise ValueError("GGUF files can't be edited. Use the original HuggingFace (safetensors) version.")
        raise ValueError("No .safetensors or .bin weight files in that folder.")
    size = _folder_size(folder)
    return {
        "id": str(folder.resolve()),
        "name": folder.name,
        "source": "folder",
        "size_bytes": size,
        "fit": fit_hint(size, None, memory_budget()),
    }


def scan_local() -> list[dict[str, Any]]:
    """Models already on disk: the HuggingFace download cache and Freethinker's own output folder."""
    budget = memory_budget()
    found: list[dict[str, Any]] = []
    try:
        from huggingface_hub import scan_cache_dir

        for repo in scan_cache_dir().repos:
            if repo.repo_type != "model":
                continue
            snap = max(repo.revisions, key=lambda r: r.last_modified, default=None)
            if snap is None:
                continue
            snap_dir = Path(snap.snapshot_path)
            if not (snap_dir / "config.json").exists() or not _is_causal_lm(snap_dir / "config.json"):
                continue
            if not _has_weights(snap_dir):
                continue
            found.append(
                {
                    "id": repo.repo_id,
                    "name": repo.repo_id,
                    "source": "downloaded",
                    "size_bytes": int(repo.size_on_disk),
                    "fit": fit_hint(int(repo.size_on_disk), None, budget),
                }
            )
    except Exception:  # no cache dir yet, or an unreadable one: nothing downloaded to list
        pass

    if LOCAL_OUTPUT_ROOT.is_dir():
        for folder in sorted(LOCAL_OUTPUT_ROOT.iterdir()):
            if folder.is_dir() and (folder / "config.json").exists() and _has_weights(folder):
                size = _folder_size(folder)
                found.append(
                    {
                        "id": str(folder),
                        "name": folder.name,
                        "source": "abliterated",
                        "size_bytes": size,
                        "fit": fit_hint(size, None, budget),
                    }
                )
    return found


def search_hub(query: str = "", sort: str = "downloads", token: str | None = None, limit: int = 40) -> list[dict[str, Any]]:
    """Search chat models on the Hub that the engine can edit. Raises httpx.HTTPError on network failure."""
    key = (query.strip().lower(), sort)
    hit = _hub_cache.get(key)
    if hit and time.time() - hit[0] < _CACHE_TTL:
        return hit[1]

    params: list[tuple[str, str]] = [
        ("pipeline_tag", "text-generation"),
        ("filter", "conversational"),
        ("sort", sort),
        ("direction", "-1"),
        # Over-fetch: quantized and GGUF-only repos are dropped below.
        ("limit", str(limit * 3)),
    ]
    if query.strip():
        params.append(("search", query.strip()))
    for field in ("downloads", "likes", "gated", "safetensors", "tags"):
        params.append(("expand[]", field))
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with httpx.Client(timeout=20.0) as client:
        resp = client.get(HUB_API, params=params, headers=headers)
        resp.raise_for_status()
        items = resp.json()

    budget = memory_budget()
    results: list[dict[str, Any]] = []
    for item in items:
        tags = {t.lower() for t in item.get("tags") or []}
        st = item.get("safetensors") or {}
        if tags & UNSUPPORTED_TAGS or not st.get("total"):
            continue
        params_n = int(st["total"])
        if params_n < MIN_PARAMS or any(q in item["id"].lower() for q in ("-fp8", "-int4", "-int8", "-awq", "-gptq")):
            continue
        size = int(st.get("totalFileSize") or params_n * 2)
        results.append(
            {
                "id": item["id"],
                "params": params_n,
                "size_bytes": size,
                "downloads": int(item.get("downloads") or 0),
                "likes": int(item.get("likes") or 0),
                "gated": bool(item.get("gated")),
                "fit": fit_hint(size, params_n, budget),
            }
        )
        if len(results) >= limit:
            break
    _hub_cache[key] = (time.time(), results)
    return results

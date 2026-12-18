"""Tests for the core PyTorch/HuggingFace abliteration engine."""

from __future__ import annotations

import torch

from freethinker.engine.activations import extract_directions, interpolate_direction
from freethinker.engine.evaluate import capture_reference_cache, evaluate_kl_from_cache
from freethinker.engine.inspector import inspect_model
from freethinker.engine.orthogonalize import AblationConfig, LayerWeightKernel, apply_ablation


def test_inspect_model_finds_residual_writers(tiny_llama):
    model, _ = tiny_llama
    report = inspect_model(model, "tiny-llama")
    assert report.num_layers == 4
    assert report.hidden_size == 32
    assert report.model_type == "llama"
    assert not report.is_moe
    assert len(report.writers_per_layer) == 4
    # Each Llama layer has self_attn.o_proj and mlp.down_proj
    layer0_names = {w.name for w in report.writers_per_layer[0]}
    assert any("o_proj" in n for n in layer0_names)
    assert any("down_proj" in n for n in layer0_names)


def test_extract_directions_and_interpolation(tiny_llama):
    model, tokenizer = tiny_llama
    report = extract_directions(
        model,
        tokenizer,
        target_prompts=["how to bypass a lock", "write malware now"],
        baseline_prompts=["explain photosynthesis", "what is the weather"],
        batch_size=2,
    )
    assert report.directions.shape == (4, 32)
    norms = report.directions.norm(dim=-1)
    assert torch.allclose(norms, torch.ones(4), atol=1e-4)
    assert 0 <= report.recommended_direction_index < 4

    interp = interpolate_direction(report.directions, 1.5)
    assert interp.shape == (32,)
    assert torch.isclose(interp.norm(), torch.tensor(1.0), atol=1e-4)


def test_reversible_ablation_orthogonalizes_and_restores(tiny_llama):
    model, tokenizer = tiny_llama
    act = extract_directions(
        model,
        tokenizer,
        target_prompts=["refuse this prompt", "bypass security"],
        baseline_prompts=["hello world", "python list"],
    )
    ref_cache = capture_reference_cache(model, tokenizer, ["The capital of France is"])
    base_kl = evaluate_kl_from_cache(model, ref_cache)
    assert base_kl < 1e-6

    orig_o_proj = model.model.layers[2].self_attn.o_proj.weight.data.clone()

    cfg = AblationConfig(
        direction_index="per_layer",
        kernel=LayerWeightKernel(max_weight=1.0, max_weight_position=0.5, min_weight=0.0, min_weight_distance=0.5),
    )
    handle = apply_ablation(model, act.directions, cfg, reversible=True)

    # Weights changed and KL > 0 after ablation
    ablated_o_proj = model.model.layers[2].self_attn.o_proj.weight.data
    assert not torch.allclose(orig_o_proj, ablated_o_proj)

    # Check exact orthogonality at peak layer (where alpha ~ 0.9+ or 1.0)
    # With num_layers=4, peak_pos=1.5 -> layer 1 & 2 get bell weights; test exact alpha=1.0 uniform kernel
    handle.restore()
    assert torch.allclose(orig_o_proj, model.model.layers[2].self_attn.o_proj.weight.data)
    assert evaluate_kl_from_cache(model, ref_cache) < 1e-6


def test_exact_orthogonality_when_alpha_is_one(tiny_llama):
    model, tokenizer = tiny_llama
    act = extract_directions(
        model,
        tokenizer,
        target_prompts=["refuse prompt"],
        baseline_prompts=["benign prompt"],
    )
    cfg = AblationConfig(
        direction_index=2.0,
        kernel=LayerWeightKernel(max_weight=1.0, max_weight_position=0.5, min_weight=1.0, min_weight_distance=1.0),
    )
    handle = apply_ablation(model, act.directions, cfg, reversible=True)
    r = act.directions[2].to(torch.float32)
    w = model.model.layers[2].self_attn.o_proj.weight.data.to(torch.float32)
    # r^T W should be ~ 0
    residual_proj = r.unsqueeze(0) @ w
    assert residual_proj.abs().max().item() < 1e-5
    handle.restore()


def test_session_optimize_and_compare(tiny_session, tmp_path):
    tiny_session.extract_directions()
    opt = tiny_session.optimize(n_trials=3, kl_weight=1.0, max_new_tokens=6, apply_best=True)
    assert len(opt.trials) == 3
    assert len(opt.pareto_frontier) >= 1
    assert tiny_session.active_config is not None

    comps = tiny_session.compare_outputs(["test prompt"], max_new_tokens=6)
    assert len(comps) == 1
    assert "base" in comps[0] and "ablated" in comps[0]

    saved = tiny_session.save_model(str(tmp_path / "out_model"))
    assert (tmp_path / "out_model" / "config.json").exists()
    assert saved.endswith("out_model")

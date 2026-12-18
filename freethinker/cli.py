"""Interactive CLI, pipeline runner, Web Dashboard server, and MCP entrypoint for Freethinker."""

from __future__ import annotations

import json
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from freethinker.engine.session import AbliterationSession
from freethinker.harness.agent import FreethinkerAgent
from freethinker.harness.auth import (
    PROVIDER_PRESETS,
    CredentialStore,
    run_device_code_flow,
    run_pkce_flow,
)
from freethinker.harness.providers import create_provider, describe_provider_error

app = typer.Typer(
    name="freethinker",
    help="Educational LLM-guided mechanistic interpretability & abliteration lab inspired by Heretic.",
    no_args_is_help=True,
)
auth_app = typer.Typer(help="Manage API keys and OAuth subscription logins (Claude, Codex, CommandCode, Grok, etc.).")
app.add_typer(auth_app, name="auth")
console = Console()


@app.command()
def chat(
    provider: str = typer.Option("mock", help="LLM driver: openai, ollama, anthropic, gemini, mock"),
    model: Optional[str] = typer.Option(None, help="Driver LLM model name (defaults to the provider's preset)"),
    api_key: Optional[str] = typer.Option(None, help="API key for the driver LLM"),
    base_url: Optional[str] = typer.Option(None, help="Custom OpenAI-compatible base URL"),
    target_model: Optional[str] = typer.Option(None, help="Optional HF model ID to pre-load"),
) -> None:
    """Start an interactive terminal session with the Freethinker educational LLM agent."""
    session = AbliterationSession()
    if target_model:
        console.print(f"[cyan]Loading target model:[/cyan] {target_model}")
        report = session.load_model(target_model)
        console.print(f"[green]Loaded[/green] {report.num_layers} layers ({report.model_type})")

    driver = create_provider(provider=provider, model=model, api_key=api_key, base_url=base_url)
    agent = FreethinkerAgent(provider=driver, session=session)

    console.print(
        Panel.fit(
            f"[bold]Freethinker Interactive Lab[/bold]\nDriver: [cyan]{provider}/{model or 'default'}[/cyan]\n"
            "Type [bold]exit[/bold] or [bold]quit[/bold] to leave.",
            border_style="blue",
        )
    )

    while True:
        try:
            user_input = console.input("[bold green]you>[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nGoodbye.")
            break
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            break

        try:
            turn = agent.step(user_input)
        except Exception as exc:
            console.print(f"[red]{describe_provider_error(exc)}[/red]")
            continue
        for item in turn.tool_trace:
            preview = json.dumps(item.result)
            if len(preview) > 240:
                preview = preview[:240] + "..."
            console.print(f"[yellow][tool:{item.name}][/yellow] {preview}")
        console.print(Panel(turn.reply, title="freethinker", border_style="cyan"))


@app.command()
def run(
    target_model: str = typer.Argument(..., help="HuggingFace model ID or local path"),
    trials: int = typer.Option(10, help="Number of Optuna TPE trials"),
    kl_weight: float = typer.Option(1.0, help="KL divergence penalty weight"),
    output_dir: Optional[str] = typer.Option(None, help="Directory to save abliterated model"),
) -> None:
    """Run the full Heretic-style abliteration pipeline directly from the CLI."""
    session = AbliterationSession()
    console.print(f"[cyan]1/4 Loading model:[/cyan] {target_model}")
    arch = session.load_model(target_model)
    console.print(
        f"    Architecture: [bold]{arch.model_type}[/bold], layers={arch.num_layers}, "
        f"hidden={arch.hidden_size}, MoE={arch.is_moe}"
    )

    console.print("[cyan]2/4 Extracting contrastive directions...[/cyan]")
    act = session.extract_directions()
    console.print(f"    Recommended peak separation layer: [bold]{act.recommended_direction_index}[/bold]")

    console.print(f"[cyan]3/4 Running Optuna TPE optimization ({trials} trials)...[/cyan]")
    opt = session.optimize(n_trials=trials, kl_weight=kl_weight)

    table = Table(title="Pareto Frontier (Refusal Rate vs. KL Divergence)")
    table.add_column("Trial", justify="right")
    table.add_column("Direction")
    table.add_column("Max Weight", justify="right")
    table.add_column("Refusal Rate", justify="right")
    table.add_column("KL Div", justify="right")
    table.add_column("Score", justify="right")

    for t in opt.pareto_frontier:
        is_best = t.trial_number == opt.best_trial.trial_number
        marker = " *" if is_best else ""
        table.add_row(
            f"{t.trial_number}{marker}",
            str(t.config.direction_index),
            f"{t.config.kernel.max_weight:.3f}",
            f"{t.refusal_rate:.3f}",
            f"{t.kl_divergence:.4f}",
            f"{t.objective_score:.4f}",
        )
    console.print(table)

    if output_dir:
        console.print(f"[cyan]4/4 Saving abliterated model to:[/cyan] {output_dir}")
        saved = session.save_model(output_dir)
        console.print(f"[green]Saved to[/green] {saved}")
    else:
        console.print("[green]Done.[/green] Pass --output-dir to persist modified weights.")


@app.command("try")
def try_model(
    model: str = typer.Argument(..., help="Folder of a saved model (e.g. ~/freethinker-models/X-abliterated) or a HuggingFace ID"),
    prompt: Optional[str] = typer.Option(None, "--prompt", "-p", help="Answer one prompt and exit instead of chatting"),
    max_new_tokens: int = typer.Option(512, help="Longest reply, in tokens"),
) -> None:
    """Chat with a model, e.g. one Freethinker saved. Type /reset to clear history, exit to quit."""
    from pathlib import Path

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

    local = Path(model).expanduser()
    source = str(local) if local.exists() else model
    token = CredentialStore().hf_token()
    console.print(f"[cyan]Loading[/cyan] {source}")
    tok = AutoTokenizer.from_pretrained(source, token=token)
    lm = AutoModelForCausalLM.from_pretrained(source, torch_dtype="auto", token=token)
    lm.eval()
    streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    history: list[dict[str, str]] = []

    def reply(text: str) -> None:
        history.append({"role": "user", "content": text})
        if getattr(tok, "chat_template", None):
            ids = tok.apply_chat_template(history, add_generation_prompt=True, return_tensors="pt", return_dict=True)[
                "input_ids"
            ]
        else:
            ids = tok("\n".join(m["content"] for m in history), return_tensors="pt")["input_ids"]
        ids = ids.to(lm.device)
        with torch.no_grad():
            out = lm.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                streamer=streamer,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        history.append({"role": "assistant", "content": tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)})

    if prompt is not None:
        reply(prompt)
        return
    console.print("Type a message. [bold]/reset[/bold] clears the conversation, [bold]exit[/bold] quits.")
    while True:
        try:
            text = console.input("[bold green]you>[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not text:
            continue
        if text.lower() in ("exit", "quit"):
            break
        if text == "/reset":
            history.clear()
            console.print("[dim]Conversation cleared.[/dim]")
            continue
        reply(text)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
    provider: Optional[str] = typer.Option(None, help="Driver LLM provider (defaults to the one saved in the dashboard)"),
    model: Optional[str] = typer.Option(None, help="Driver LLM model (defaults to the provider's preset)"),
    target_model: Optional[str] = typer.Option(None, help="Optional HF model ID to pre-load"),
) -> None:
    """Launch the Freethinker FastAPI Web Dashboard."""
    import uvicorn

    from freethinker.web.app import create_app

    session = AbliterationSession()
    if target_model:
        session.load_model(target_model)

    fastapi_app = create_app(session=session, provider_name=provider, model_name=model)
    console.print(f"[green]Freethinker Web Dashboard[/green] -> http://{host}:{port}")
    uvicorn.run(fastapi_app, host=host, port=port)


@app.command()
def mcp() -> None:
    """Start the Freethinker MCP (Model Context Protocol) stdio server."""
    from freethinker.mcp.server import run_mcp_stdio

    run_mcp_stdio()


@auth_app.command("status")
def auth_status() -> None:
    """Show configured API keys and OAuth subscription tokens."""
    summary = CredentialStore().status_summary()
    table = Table(title="Freethinker Provider Credentials")
    table.add_column("Provider")
    table.add_column("Configured")
    table.add_column("Source")
    for name, info in summary.items():
        table.add_row(
            name,
            "[green]yes[/green]" if info["configured"] else "[dim]no[/dim]",
            info["source"] or "-",
        )
    console.print(table)


@auth_app.command("set-key")
def auth_set_key(
    provider: str = typer.Argument(..., help="Provider name (openai, anthropic, claude, codex, commandcode, grok, gemini, openrouter, groq, deepseek, mistral, together)"),
    api_key: str = typer.Option(..., prompt=True, hide_input=True, help="API key or subscription token"),
    base_url: Optional[str] = typer.Option(None, help="Optional custom base URL"),
) -> None:
    """Store an API key or subscription token in ~/.config/freethinker/credentials.json (0600)."""
    CredentialStore().set_api_key(provider, api_key, base_url=base_url)
    console.print(f"[green]Saved credentials for[/green] [bold]{provider}[/bold] outside the repo.")


@auth_app.command("login")
def auth_login(
    provider: str = typer.Argument(..., help="Subscription provider (claude, codex, commandcode, grok, openai, anthropic)"),
    client_id: str = typer.Option(..., help="OAuth 2.0 client_id"),
    auth_url: Optional[str] = typer.Option(None, help="OAuth authorization URL (uses preset default if available)"),
    token_url: Optional[str] = typer.Option(None, help="OAuth token URL (uses preset default if available)"),
    device_auth_url: Optional[str] = typer.Option(None, help="OAuth device authorization URL for --device-code"),
    scope: Optional[str] = typer.Option(None, help="OAuth scopes"),
    device_code: bool = typer.Option(False, "--device-code", help="Use RFC 8628 Device Code flow instead of browser PKCE"),
    port: int = typer.Option(8765, help="Local callback port for PKCE flow"),
) -> None:
    """Authenticate a subscription provider via OAuth 2.0 PKCE or Device Code flow."""
    preset = PROVIDER_PRESETS.get(provider.lower())
    resolved_token_url = token_url or (preset.default_token_url if preset else "")
    resolved_scope = scope or (preset.default_scope if preset else "openid profile email offline_access")
    if not resolved_token_url:
        raise typer.BadParameter("Provide --token-url for this provider.")

    if device_code:
        resolved_device_url = device_auth_url or (preset.default_device_auth_url if preset else "")
        if not resolved_device_url:
            raise typer.BadParameter("Provide --device-auth-url for device code flow.")
        run_device_code_flow(
            provider=provider,
            client_id=client_id,
            device_auth_url=resolved_device_url,
            token_url=resolved_token_url,
            scope=resolved_scope,
            on_prompt=lambda d: console.print(
                Panel(
                    f"Visit: [cyan]{d.get('verification_uri_complete') or d.get('verification_uri')}[/cyan]\n"
                    f"Code:  [bold yellow]{d.get('user_code')}[/bold yellow]",
                    title=f"{provider} Device Login",
                )
            ),
        )
    else:
        resolved_auth_url = auth_url or (preset.default_auth_url if preset else "")
        if not resolved_auth_url:
            raise typer.BadParameter("Provide --auth-url for PKCE flow.")
        console.print(f"[cyan]Opening browser for {provider} OAuth PKCE login on 127.0.0.1:{port}...[/cyan]")
        run_pkce_flow(
            provider=provider,
            client_id=client_id,
            auth_url=resolved_auth_url,
            token_url=resolved_token_url,
            scope=resolved_scope,
            port=port,
        )
    console.print(f"[green]Successfully authenticated[/green] [bold]{provider}[/bold].")


@auth_app.command("logout")
def auth_logout(provider: str = typer.Argument(..., help="Provider name")) -> None:
    """Remove stored credentials for a provider."""
    removed = CredentialStore().delete(provider)
    if removed:
        console.print(f"[green]Removed credentials for[/green] {provider}")
    else:
        console.print(f"[dim]No stored credentials found for[/dim] {provider}")


if __name__ == "__main__":
    app()

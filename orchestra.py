#!/usr/bin/env python3
# Copyright 2026 Shaunak Galvankar
# SPDX-License-Identifier: Apache-2.0
"""openPaper: write papers with any model. A fork of Google's PaperOrchestra.

  python orchestra.py setup                  choose a provider, save its key to .env
  python orchestra.py check                  test your model, vision and LaTeX
  python orchestra.py write --raw_materials_dir DIR [--model PROVIDER/MODEL] ...
  python orchestra.py ui                     the same, in your browser
  python orchestra.py providers              every supported provider
  python orchestra.py models [PROVIDER]      the models you can use there
"""

import getpass
import os
import subprocess
import sys

REPO_DIR = os.path.dirname(os.path.abspath(__file__))

try:
    import dotenv

    from utils.llm import providers as P
except ImportError as e:
    sys.exit(f"{e}. Install the requirements first: pip install -r requirements.txt")

GROUPS = [
    ("cloud", "Major labs"),
    ("china", "Chinese labs"),
    ("gateway", "Gateways (one key, many models)"),
    ("local", "On your own machine or cluster"),
]


def cmd_providers(_args) -> int:
    for group, title in GROUPS:
        print(f"\n{title}")
        for p in P.PROVIDERS.values():
            if p.group != group:
                continue
            if p.name == "custom":
                detail = "set LLM_BASE_URL (and LLM_API_KEY if it needs one)"
            elif p.is_local:
                detail = P.base_url(p)
            else:
                detail = p.key_envs[0]
            ready = P.is_configured(p) and not p.is_local
            model = f"{p.name}/{p.default_model or '<model>'}"
            print(f"  {'✅' if ready else '  '} {model:<46} {detail}")
    try:
        print(f"\nCurrent model: {P.default_model()}")
    except ValueError as e:
        print(f"\n{e}")
    return 0


def _list_models(provider):
    from utils.llm.backends import get_backend, reset_backends

    reset_backends()
    return sorted(get_backend(provider).list_models())


def cmd_models(args) -> int:
    try:
        provider = P.get_provider(args[0]) if args else P.resolve(None).provider
        if provider is None:
            print(f"Unknown provider '{args[0]}'. Run: python orchestra.py providers")
            return 1
        for model in _list_models(provider):
            print(f"{provider.name}/{model}")
    except Exception as e:
        print(f"❌ {e}")
        return 1
    return 0


def cmd_check(args) -> int:
    from utils.llm.health import check_latex, check_model, check_vision

    try:
        model = args[0] if args else P.default_model()
    except ValueError as e:
        print(f"❌ {e}")
        return 1
    works = check_model(model)
    print(f"{'✅' if works.ok else '❌'} {works.message}")
    if works.ok:
        vision = check_vision(model)
        print(f"{'✅' if vision.ok else 'ℹ️ '} {vision.message}")
    latex = check_latex()
    print(f"{'✅' if latex.ok else '❌'} {latex.message}")
    return 0 if works.ok and latex.ok else 1


def _save(key: str, value: str):
    if not os.path.exists(P.ENV_FILE):
        # Created private from the start, because it will hold keys.
        os.close(os.open(P.ENV_FILE, os.O_CREAT | os.O_WRONLY, 0o600))
    dotenv.set_key(P.ENV_FILE, key, value)
    os.environ[key] = value


def _ask(question: str, default: str = "") -> str:
    answer = input(f"{question}{f' [{default}]' if default else ''}: ").strip()
    return answer or default


def cmd_setup(_args) -> int:
    choices = []
    print("Which provider should write your papers?")
    for group, title in GROUPS:
        print(f"\n  {title}")
        for p in P.PROVIDERS.values():
            if p.group == group:
                choices.append(p)
                note = " (key found)" if not p.is_local and P.is_configured(p) else ""
                print(f"    {len(choices):>2}. {p.label}{note}")
    answer = _ask("\nNumber or name")
    if answer.isdigit() and 1 <= int(answer) <= len(choices):
        provider = choices[int(answer) - 1]
    else:
        provider = P.get_provider(answer)
    if provider is None:
        print(f"'{answer}' is not one of the choices.")
        return 1

    if provider.name == "azure":
        _save("AZURE_OPENAI_ENDPOINT", _ask("Azure endpoint (https://...azure.com)"))
    if provider.name == "custom":
        url = _ask("Server URL", P.base_url(provider) or "http://localhost:8000/v1")
        _save("LLM_BASE_URL", url)
    elif provider.is_local:
        url = _ask("Server URL", P.base_url(provider))
        if url != P.base_url(provider):
            _save(f"{provider.env_prefix}_BASE_URL", url)

    if not provider.is_local and not P.is_configured(provider):
        if provider.key_url:
            print(f"Get a key at {provider.key_url}")
        key = getpass.getpass(f"{provider.label} API key (hidden while you type): ").strip()
        if not key:
            print("No key entered.")
            return 1
        _save(provider.key_envs[0], key)
    elif provider.name == "custom" and not P.api_key(provider):
        key = getpass.getpass("API key, if it needs one (hidden; Enter to skip): ").strip()
        if key:
            _save("LLM_API_KEY", key)

    models = []
    try:
        models = _list_models(provider)
    except Exception as e:
        print(f"(Could not list the models: {str(e)[:200]})")
    if models:
        shown = models[:30]
        print("\nModels:\n  " + "\n  ".join(shown))
        if len(models) > len(shown):
            print(f"  ... {len(models)} in all: python orchestra.py models {provider.name}")
    suggested = provider.default_model or ""
    if not suggested or (provider.is_local and suggested not in models):
        suggested = models[0] if models else suggested
    model = _ask("Model", suggested)
    if not model:
        print("No model chosen.")
        return 1
    _save("PAPER_MODEL", f"{provider.name}/{model.removeprefix(provider.name + '/')}")
    print(f"\nSaved to {P.ENV_FILE}. Testing...")
    return cmd_check([])


def cmd_write(args) -> int:
    from paper_writing_cli import main

    return main(args)


def cmd_ui(args) -> int:
    app = os.path.join(REPO_DIR, "frontend", "app.py")
    return subprocess.call(
        [sys.executable, "-m", "streamlit", "run", app, *args], cwd=REPO_DIR
    )


COMMANDS = {
    "setup": cmd_setup, "check": cmd_check, "write": cmd_write, "ui": cmd_ui,
    "providers": cmd_providers, "models": cmd_models,
}  # fmt: skip


def main() -> int:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    if args[0] not in COMMANDS:
        print(f"Unknown command '{args[0]}'.\n{__doc__}")
        return 1
    try:
        return COMMANDS[args[0]](args[1:])
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")
        return 130


if __name__ == "__main__":
    sys.exit(main())

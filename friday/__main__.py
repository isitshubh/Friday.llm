"""Command line entry point: ``python -m friday`` (TUI) plus headless helpers."""
from __future__ import annotations

import argparse
import asyncio
import sys


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="friday",
        description="FRIDAY — modular terminal AI assistant for Termux and Linux Mint.",
    )
    parser.add_argument("--version", action="store_true", help="print version and exit")
    parser.add_argument("--check", action="store_true", help="run the startup dependency check, print Working/Not Working lists, and exit")
    parser.add_argument("--brief", action="store_true", help="print the Daily Brief / Session Recall and exit")
    parser.add_argument("--scan", action="store_true", help="rescan and index data.for.llm/, then exit")
    parser.add_argument("--ask", metavar="PROMPT", help="headless one-shot prompt (streams the reply, auto-denies approvals)")
    return parser


async def _cmd_check() -> int:
    from .deps import check_dependencies, format_report_text
    from .runtime import Runtime

    rt = Runtime(auto_deny=True)
    try:
        await rt.ensure_local_model(wait_seconds=15)
        report = await check_dependencies(rt.paths, rt.cfg, rt.router)
        if rt._llama_error:
            print(f"Note: {rt._llama_error}")
        print(format_report_text(report))
        print(f"\nStatus: {report.chip()} — required failures: {len(report.required_failures)}, "
              f"optional not working: {len(report.optional_failures)}")
        return 0 if report.ok else 1
    finally:
        await rt.aclose()


async def _cmd_brief() -> int:
    from .brief import build_daily_brief, format_brief_text
    from .runtime import Runtime

    rt = Runtime(auto_deny=True)
    try:
        rt.rescan()
        brief = build_daily_brief(rt.db, rt.paths, rt.cfg, mark_seen=True)
        print(format_brief_text(brief))
        return 0
    finally:
        await rt.aclose()


async def _cmd_scan() -> int:
    from .runtime import Runtime

    rt = Runtime(auto_deny=True)
    try:
        result = rt.rescan()
        print(result.summary())
        return 0
    finally:
        await rt.aclose()


async def _cmd_ask(prompt: str) -> int:
    from .llm import ProviderError
    from .runtime import Runtime

    rt = Runtime(auto_deny=True)
    rt.rescan()
    await rt.ensure_local_model()
    if rt._llama_error:
        sys.stderr.write(f"[friday] {rt._llama_error}\n")
    wrote_any = False

    def on_token(delta: str, _full: str) -> None:
        nonlocal wrote_any
        wrote_any = True
        sys.stdout.write(delta)
        sys.stdout.flush()

    def on_step() -> None:
        nonlocal wrote_any
        if wrote_any:
            sys.stdout.write("\n")
            sys.stdout.flush()

    def on_tool(name: str, args: dict) -> None:
        sys.stderr.write(f"\n[friday] tool → {name} {str(args)[:160]}\n")
        sys.stderr.flush()

    try:
        await rt.agent.respond(prompt, on_token=on_token, on_step=on_step, on_tool=on_tool)
        if wrote_any:
            sys.stdout.write("\n")
        return 0
    except ProviderError as exc:
        sys.stderr.write(f"\nfriday error: {exc}\n")
        return 1
    finally:
        await rt.aclose()


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.version:
        from . import __version__

        print(f"FRIDAY {__version__}")
        return 0
    if args.check:
        return asyncio.run(_cmd_check())
    if args.brief:
        return asyncio.run(_cmd_brief())
    if args.scan:
        return asyncio.run(_cmd_scan())
    if args.ask:
        return asyncio.run(_cmd_ask(args.ask))

    from .ui.app import FridayApp

    app = FridayApp()
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

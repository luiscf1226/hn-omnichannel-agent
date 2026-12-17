"""Command line: validate tenant YAML files, print the graph, run the demo server."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pydantic import ValidationError

from .settings import Settings
from .tenants import TenantRegistry, load_tenant


def _validate(paths: list[str]) -> int:
    settings = Settings.from_env()
    files = [Path(p) for p in paths] or sorted(
        p for p in settings.tenants_dir.glob("*.yaml") if not p.name.startswith("_")
    )
    failed = 0
    tenants = []
    for path in files:
        try:
            tenant = load_tenant(path)
            tenants.append(tenant)
            print(
                f"OK    {path}  ({tenant.name}: {len(tenant.catalog)} catalog items, {len(tenant.faqs)} FAQs, "
                f"{len(tenant.knowledge_docs)} docs)"
            )
        except (ValidationError, ValueError, OSError) as exc:
            failed += 1
            print(f"FAIL  {path}\n{exc}\n")
    if not failed:
        try:
            TenantRegistry(tenants)
        except ValueError as exc:
            failed += 1
            print(f"FAIL  registry: {exc}")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hn-agent")
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser(
        "validate", help="validate tenant YAML files (default: every file in TENANTS_DIR)"
    )
    validate.add_argument("paths", nargs="*")
    sub.add_parser("graph", help="print the LangGraph as a mermaid diagram")
    serve = sub.add_parser("serve", help="run the demo server")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.command == "validate":
        return _validate(args.paths)
    if args.command == "graph":
        from .service import AgentService

        service = AgentService(Settings.from_env(checkpointer="memory"))
        print(service.graph.get_graph().draw_mermaid())
        return 0
    if args.command == "serve":
        import uvicorn

        uvicorn.run("hn_agent.api.app:app", host=args.host, port=args.port)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())

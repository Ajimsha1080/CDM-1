#!/usr/bin/env python3
"""CDM-1 Unified Command-Line Interface (CLI).
Provides enterprise commands for serving, development playground,
one-shot decisions, and health diagnostics.
"""

import sys
import argparse
import json


def cmd_version(args):
    from cdm import __version__
    print(f"CDM-1 Cognitive Decision Architecture v{__version__}")
    print("Decision core: rules. Neural networks are learned per workflow from its decisions (shadow mode).")


def cmd_serve(args):
    import uvicorn
    host = args.host or "127.0.0.1"
    port = int(args.port or 8000)
    print(f"[*] Launching CDM-1 REST API on http://{host}:{port} ...")
    uvicorn.run("api.main:app", host=host, port=port, reload=args.reload)


def cmd_playground(args):
    from scripts.start_playground import main as start_pg
    print("[*] Launching CDM-1 Developer Playground...")
    start_pg()


def cmd_decide(args):
    from sdk.cdm_sdk import CDM
    client = CDM(mode=args.mode)
    structured = {}
    if args.structured_json:
        try:
            structured = json.loads(args.structured_json)
        except Exception as e:
            print(f"[!] Invalid JSON for --structured-json: {e}")
            sys.exit(1)
    
    candidates = [c.strip() for c in args.candidates.split(",")] if args.candidates else None
    res = client.decide(
        text=args.text,
        structured_features=structured,
        task=args.task,
        candidates=candidates,
    )
    print(json.dumps(res.model_dump(), indent=2))


def main():
    parser = argparse.ArgumentParser(
        prog="cdm",
        description="CDM-1 Cognitive Decision Model Enterprise CLI",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available CDM-1 commands")

    # version
    parser_ver = subparsers.add_parser("version", help="Print CDM-1 version and architecture details")
    parser_ver.set_defaults(func=cmd_version)

    # serve
    parser_serve = subparsers.add_parser("serve", help="Start the FastAPI REST backend server")
    parser_serve.add_argument("--host", default="127.0.0.1", help="Host interface to bind")
    parser_serve.add_argument("--port", type=int, default=8000, help="Port to listen on")
    parser_serve.add_argument("--reload", action="store_true", help="Enable live auto-reload")
    parser_serve.set_defaults(func=cmd_serve)

    # playground
    parser_pg = subparsers.add_parser("playground", help="Launch the Next.js Developer Playground UI")
    parser_pg.set_defaults(func=cmd_playground)

    # decide
    parser_decide = subparsers.add_parser("decide", help="Submit a one-shot cognitive decision inquiry")
    parser_decide.add_argument("text", help="Inquiry or problem text")
    parser_decide.add_argument("--task", default="choice", choices=["choice", "binary", "score", "predict"], help="Decision task type")
    parser_decide.add_argument("--candidates", help="Comma-separated candidate action IDs")
    parser_decide.add_argument("--structured-json", help="JSON string of structured tabular features")
    parser_decide.add_argument("--mode", default="local", choices=["local", "hosted"], help="Execution mode")
    parser_decide.set_defaults(func=cmd_decide)

    args = parser.parse_args()
    if not hasattr(args, "func"):
        parser.print_help()
        sys.exit(0)
    args.func(args)


if __name__ == "__main__":
    main()

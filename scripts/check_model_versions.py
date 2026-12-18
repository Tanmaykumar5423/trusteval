"""Resolve pinned Gemini model IDs to the API's concrete `modelVersion` strings.

Writes `docs/reports/model_versions.json` so reports can disclose exactly which snapshot was
used. Pinned IDs only; intentionally refuses unpinned `-latest` aliases as evidence models.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _llm_utils import load_env_file

DEFAULT_MODELS = [
    "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-3.1-flash-lite",
    "gemini/gemini-3.1-flash-lite-preview",
]


def resolve_model_version(model: str, api_key: str, *, timeout: float = 45.0) -> dict:
    api_model = model.split("/", 1)[1] if "/" in model else model
    if api_model.endswith("-latest"):
        raise ValueError(
            f"Refusing unpinned alias {model}: `-latest` aliases cannot establish model identity."
        )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{api_model}?key={api_key}"
    req = urllib.request.Request(url, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"HTTP {exc.code} for {model}: {detail}") from exc
    return {
        "api_model": str(payload.get("name", "")).split("/")[-1],
        "version": str(payload.get("version") or payload.get("modelVersion") or "unknown"),
        "display_name": str(payload.get("displayName") or ""),
        "latency_s": round(time.time() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--out", default="docs/reports/model_versions.json")
    args = parser.parse_args()

    load_env_file()
    import os

    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY is not configured")
    models: dict[str, object] = {}
    details: dict[str, object] = {}
    for model in args.models:
        try:
            info = resolve_model_version(model, api_key)
            details[model] = info
            models[model] = info["version"]
        except Exception as exc:
            details[model] = {"error": str(exc)}
            models[model] = f"ERROR: {exc}"
        print(f"{model} -> {models[model]}", flush=True)

    payload = {
        "checked_at": datetime.now(UTC).isoformat(),
        "source": "generativelanguage.googleapis.com/v1beta/models/<id> (`version` field)",
        "note": (
            "Pinned model IDs are used in reports. `gemini-flash-lite-latest` was used in an "
            "earlier draft and resolved to an existing model rather than a distinct third "
            "model; that draft's two-judge claims were retracted. Proxy labels were generated "
            "by gemini-3.1-flash-lite-preview (version 3.1-flash-lite-preview-03-2026), a "
            "sibling snapshot of Judge B gemini-3.1-flash-lite (3.1-flash-lite-05-2026)."
        ),
        "models": models,
        "details": details,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

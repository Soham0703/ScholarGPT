"""Phase 0 Gemini Free-Tier Verification Script (Zero Key Exposure)."""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path


def load_dotenv_key(env_path: Path) -> str | None:
    """Load GEMINI_API_KEY from .env or environment without printing it."""
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key.strip()
    if not env_path.exists():
        return None
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == "GEMINI_API_KEY":
            return v.strip().strip('"').strip("'")
    return None


def call_gemini(url: str, payload: dict, api_key: str) -> tuple[int, dict]:
    """Perform a minimal Gemini API call with header-based API key."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = {"raw_error": body[:300]}
        return exc.code, parsed
    except Exception as exc:  # noqa: BLE001
        return 0, {"error": str(exc)}


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    env_path = root / ".env"
    api_key = load_dotenv_key(env_path)

    if not api_key or api_key == "your_gemini_api_key_here":
        print("STATUS: BLOCKED - GEMINI_API_KEY not configured in .env or environment.")
        print(f"EXPECTED_PATH: {env_path}")
        return 2

    print("GEMINI_API_KEY detected (redacted).")

    candidate_models = [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
    ]

    working_models: list[str] = []
    for model in candidate_models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        status, resp = call_gemini(
            url,
            {
                "contents": [{"parts": [{"text": "Reply with exactly: OK"}]}],
                "generationConfig": {"maxOutputTokens": 16, "temperature": 0.0},
            },
            api_key,
        )
        if status == 200:
            text = (
                resp.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
                .strip()
            )
            print(f"[PASS] {model}: HTTP 200, output={text!r}")
            working_models.append(model)
        else:
            err_msg = resp.get("error", {}).get("message", str(resp)) if isinstance(resp, dict) else str(resp)
            print(f"[FAIL] {model}: HTTP {status} -> {err_msg[:200]}")

    # Also test gemini-embedding-001 (needed if Fallback Profile A is selected)
    emb_url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"
    emb_status, emb_resp = call_gemini(
        emb_url,
        {
            "model": "models/gemini-embedding-001",
            "content": {"parts": [{"text": "Retrieval augmented generation test"}]},
            "outputDimensionality": 384,
        },
        api_key,
    )
    if emb_status == 200:
        dims = len(emb_resp.get("embedding", {}).get("values", []))
        print(f"[PASS] gemini-embedding-001: HTTP 200, dims={dims}")
    else:
        err_msg = emb_resp.get("error", {}).get("message", str(emb_resp)) if isinstance(emb_resp, dict) else str(emb_resp)
        print(f"[FAIL] gemini-embedding-001: HTTP {emb_status} -> {err_msg[:200]}")

    return 0 if working_models else 1


if __name__ == "__main__":
    sys.exit(main())

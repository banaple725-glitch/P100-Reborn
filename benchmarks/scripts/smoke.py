#!/usr/bin/env python3
"""Confirm that the local server can generate tokens at short context."""
import argparse
import json
from urllib.error import URLError
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18096)
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    try:
        with urlopen(base + "/health", timeout=10) as response:
            if json.load(response).get("status") != "ok":
                parser.exit(1, "Server is not ready. Check its startup output.\n")
        data = json.dumps({"prompt": "Write a greeting in one sentence:",
                           "n_predict": 32, "temperature": 0}).encode()
        request = Request(base + "/completion", data, {"Content-Type": "application/json"})
        with urlopen(request, timeout=120) as response:
            result = json.load(response)
    except (URLError, TimeoutError, ValueError) as error:
        parser.exit(1, f"Smoke request failed: {error}\n")
    count = result.get("tokens_predicted", 0)
    if not 0 < count <= 32 or result.get("truncated") is not False or not result.get("content", "").strip():
        parser.exit(1, "Smoke request returned no usable generation or was truncated.\n")
    print(f"Smoke test passed. Generated {count} tokens.")


if __name__ == "__main__":
    main()

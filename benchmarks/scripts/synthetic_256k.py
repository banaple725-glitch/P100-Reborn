#!/usr/bin/env python3
"""Exercise retrieval, completion, EOS and streaming decode at a synthetic 256K."""
import argparse
import json
import re
import statistics
import time
import urllib.request
import uuid

CONTEXT = 262144
TAIL = 388
NEEDLE = "SPRING-COMET-814"
PLACEHOLDER = "P100_REBORN_SYNTHETIC_PAYLOAD"
TASKS = {
    "handover": "Write a detailed handover for the next fictional observatory shift.",
    "capacity": "Write a detailed capacity plan for the fictional observatory.",
    "drill": "Write a detailed tabletop drill for the fictional observatory.",
}


def post(base, path, data, timeout):
    request = urllib.request.Request(base + path, json.dumps(data).encode(),
                                     {"Content-Type": "application/json"}, method="POST")
    return urllib.request.urlopen(request, timeout=timeout)


def request_json(base, path, data, timeout):
    with post(base, path, data, timeout) as reply:
        return json.load(reply)


def tokenize(base, text, timeout, add_special=False, parse_special=True):
    return request_json(base, "/tokenize", {"content": text, "add_special": add_special,
                                             "parse_special": parse_special}, timeout)["tokens"]


def template(base, content, timeout):
    response = request_json(base, "/apply-template", {
        "messages": [{"role": "user", "content": content}],
        "chat_template_kwargs": {"enable_thinking": False},
    }, timeout)
    return response["prompt"]


def filler_tokens(base, timeout, size):
    batch = "".join(
        f"Fictional observatory log {number:04d}. Shift checked sample counts, "
        "reviewed queue limits and confirmed the next calibration window.\n"
        for number in range(512)
    )
    tokens = tokenize(base, batch, timeout, parse_special=False)
    if not tokens:
        raise ValueError("Tokenizer returned no filler tokens")
    return (tokens * ((size + len(tokens) - 1) // len(tokens)))[:size]


def completion(base, prompt, output, timeout, stream):
    return post(base, "/completion", {
        "prompt": prompt, "id_slot": 0, "cache_prompt": True, "stream": stream,
        "return_tokens": True, "n_predict": output, "temperature": 0, "seed": 141421,
        "ignore_eos": False,
    }, timeout)


def run_task(base, task, prompt, marker, timeout):
    arrivals = []
    pieces = []
    final = None
    with completion(base, prompt, 4096, timeout, stream=True) as reply:
        for line in reply:
            if not line.startswith(b"data:"):
                continue
            data = line.removeprefix(b"data:").strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError("Server returned a completion error")
            if event.get("stop"):
                final = event
                break
            now = time.perf_counter()
            pieces.append(event.get("content", ""))
            count = len(event.get("tokens", []))
            if count:
                arrivals.append((now, count))
    if final is None:
        raise RuntimeError("Streaming completion ended without a final event")
    total = sum(count for _, count in arrivals)
    elapsed = arrivals[-1][0] - arrivals[0][0] if len(arrivals) > 1 else 0
    if elapsed <= 0 or total != final["tokens_predicted"]:
        raise RuntimeError("Incomplete token-bearing stream")
    timings = final["timings"]
    cached, recomputed = timings["cache_n"], timings["prompt_n"]
    content = "".join(pieces)
    result = {
        "task": task, "cached_tokens": cached, "recomputed_tokens": recomputed,
        "generated_tokens": total,
        "decode_tokens_per_second": (total - arrivals[0][1]) / elapsed,
        "natural_eos": final["stop_type"] == "eos",
        "retrieval_passed": bool(re.search(r"(?m)^" + NEEDLE + r"\s*$", content)),
        "completion_marker_passed": bool(re.search(r"(?m)^" + marker + r"\s*$", content)),
        "truncated": final["truncated"],
    }
    result["passed"] = (cached > 0 and recomputed > 0 and cached + recomputed == CONTEXT
                        and final["tokens_evaluated"] == CONTEXT
                        and result["natural_eos"] and result["retrieval_passed"]
                        and result["completion_marker_passed"] and not result["truncated"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18096)
    parser.add_argument("--timeout", type=float, default=3600, help="HTTP timeout in seconds")
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    timeout = args.timeout
    prefix, _ = template(base, PLACEHOLDER, timeout).split(PLACEHOLDER, 1)
    head = tokenize(base, prefix + f"Fictional observatory dossier. Ticket 041 code: {NEEDLE}.\n",
                    timeout, add_special=True)
    prefix_length = CONTEXT - TAIL
    if len(head) >= prefix_length:
        raise ValueError("Chat template exceeds prefix budget")
    common = head + filler_tokens(base, timeout, prefix_length - len(head))

    prepared = {}
    for name, assignment in TASKS.items():
        marker = "P100_REBORN_DONE_" + name.upper()
        instruction = (
            f"\nPut the exact code for ticket 041 on the first line. {assignment} "
            f"Use six sections. Finish with {marker} on its own line, then stop."
        )
        before, after = template(base, PLACEHOLDER + instruction, timeout).split(PLACEHOLDER, 1)
        if before != prefix:
            raise ValueError("Chat template changed the shared prefix")
        tail = tokenize(base, after, timeout)
        if len(tail) > TAIL:
            raise ValueError("Chat template exceeds tail budget")
        padding = filler_tokens(base, timeout, TAIL - len(tail))
        prepared[name] = common + padding + tail, marker

    with completion(base, common, 1, timeout, stream=False) as reply:
        prime = json.load(reply)
    if prime["tokens_evaluated"] != prefix_length or prime["truncated"]:
        raise RuntimeError("Server did not accept the full priming prompt")
    filename = "reborn-synthetic-" + uuid.uuid4().hex + ".bin"
    slot = "/slots/0?action="
    saved = request_json(base, slot + "save", {"filename": filename}, timeout)["n_saved"]
    if saved < prefix_length - 1:
        raise RuntimeError("Snapshot contains fewer tokens than expected")

    rows = []
    for name, (prompt, marker) in prepared.items():
        restored = request_json(base, slot + "restore", {"filename": filename}, timeout)["n_restored"]
        if restored != saved:
            raise RuntimeError("Slot restore count differs from save")
        rows.append(run_task(base, name, prompt, marker, timeout))

    passed = all(row["passed"] for row in rows)
    print(json.dumps({
        "protocol": "synthetic-256k", "results": rows,
        "median_decode_tokens_per_second": statistics.median(
            row["decode_tokens_per_second"] for row in rows),
        "snapshot": filename, "passed": passed,
    }, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

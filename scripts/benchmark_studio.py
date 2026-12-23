"""Deterministic sanity checks for the résumé. No recordings or live ASR."""

import gc
import json
import tracemalloc

from fastapi.testclient import TestClient

from backend.asr_review import edit_distance
from studio.api import build


def full_table(a, b):
    table = [list(range(len(b) + 1))] + [
        [i] + [0] * len(b) for i in range(1, len(a) + 1)
    ]
    for i, x in enumerate(a, 1):
        for j, y in enumerate(b, 1):
            table[i][j] = min(
                table[i - 1][j] + 1, table[i][j - 1] + 1, table[i - 1][j - 1] + (x != y)
            )
    return table[-1][-1]


def peak(fn, a, b):
    gc.collect()
    tracemalloc.start()
    try:
        result = fn(a, b)
        return result, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def benchmark():
    a, b = "a" * 512, "b" * 512
    n, base = peak(full_table, a, b)
    m, rolling = peak(edit_distance, a, b)
    assert n == m == 512
    counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    with TestClient(build()) as client:
        for i in range(1, 501):
            for text, other, expected in [
                (f"{i} packets", f"{i + 10} packets", True),
                (f"cancel order {i}", f"do not cancel order {i}", True),
                (f"{i} packets", f"{i} packets", False),
                (f"cancel order {i}", f"cancel order {i}", False),
            ]:
                response = client.post(
                    "/v2/assess", json={"text": text, "other": other}
                )
                response.raise_for_status()
                signals = response.json()["signals"]
                flagged = bool(
                    set(signals) & {"quantity mismatch", "polarity mismatch"}
                )
                counts[
                    ("t" if expected == flagged else "f") + ("p" if flagged else "n")
                ] += 1
    return {
        "task": "synthetic number/polarity disagreement flags only",
        "pairs": counts,
        "full_peak_python_bytes": base,
        "rolling_peak_python_bytes": rolling,
        "reduction_percent": round(100 * (1 - rolling / base), 2),
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))

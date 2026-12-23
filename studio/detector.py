"""Local, auditable error-risk training. No serialized executable objects."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from time import perf_counter_ns

import numpy as np
from scipy.special import expit

from studio.policy import FEATURES, Signals, extract


@dataclass
class Example:
    speaker: str
    language: str
    category: str
    signals: Signals
    app: str = "local"
    variety: str = "unspecified"

    @property
    def target(self):
        return self.category != "clean"


@dataclass
class Detector:
    weights: list[float]
    bias: float
    threshold: float

    def predict(self, features):
        return float(expit(np.dot(features, self.weights) + self.bias))

    def asks(self, signals):
        return signals.hard or self.predict(signals.features) >= self.threshold


def partition(speaker):
    # Stable buckets so later evidence cannot move a test speaker into training.
    bucket = int(sha256(("bolifix-v1:" + speaker).encode()).hexdigest(), 16) % 10
    return "test" if bucket < 2 else "validation" if bucket < 4 else "train"


def fit_local_groups(groups):
    """Synchronous weighted gradient averaging, simulated in one process."""
    batches = []
    for app in sorted(groups):
        rows = groups[app]
        X = np.array([r.signals.features + [1.0] for r in rows])
        y = np.array([r.target for r in rows])
        batches.append((X, y))
    w = np.zeros(len(FEATURES) + 1)
    count = sum(len(y) for _, y in batches)
    for _ in range(300):
        grad = sum(X.T @ (expit(X @ w) - y) for X, y in batches) / count
        grad[:-1] += 0.01 * w[:-1]
        w -= 0.7 * grad
    return Detector(w[:-1].tolist(), float(w[-1]), 0.5)


def metrics(rows, model=None):
    tp = fp = tn = fn = 0
    for r in rows:
        flag = model.asks(r.signals) if model else r.signals.baseline
        if r.target:
            if flag:
                tp += 1
            else:
                fn += 1
        elif flag:
            fp += 1
        else:
            tn += 1
    return {
        "n": len(rows),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "recall": round(tp / (tp + fn), 4) if tp + fn else None,
        "precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "unnecessary_rate": round(fp / (fp + tn), 4) if fp + tn else None,
        "accuracy": round((tp + tn) / len(rows), 4),
        "cost": 5 * fn + fp,
    }


def train(examples, *, synthetic=False):
    split = {
        s: [r for r in examples if partition(r.speaker) == s]
        for s in ("train", "validation", "test")
    }
    for s, rows in split.items():
        if {r.target for r in rows} != {False, True}:
            raise ValueError(
                f"Need both errors and clean controls in {s} with independent speaker codes"
            )
    groups = {
        a: [r for r in split["train"] if r.app == a] for a in {r.app for r in examples}
    }
    if not all(groups.values()):
        raise ValueError("Each participating app must contribute training data")
    model = fit_local_groups(groups)

    # Threshold selection never sees the test set.
    def loss(t):
        model.threshold = t
        return metrics(split["validation"], model)["cost"], abs(t - 0.5)

    model.threshold = min([i / 20 for i in range(1, 20)], key=loss)
    test = split["test"]
    baseline = metrics(test)
    score = metrics(test, model)
    blocks = []
    if synthetic:
        blocks.append("synthetic")
    if (
        len({r.speaker for r in test}) < 10
        or min(score["tp"] + score["fn"], score["tn"] + score["fp"]) < 20
    ):
        blocks.append("insufficient independent support")
    if (
        score["fn"] > baseline["fn"]
        or score["fp"] > baseline["fp"]
        or score["cost"] >= baseline["cost"]
    ):
        blocks.append("no safe improvement over rules")
    slices = {}
    for attr in ("language", "category", "variety", "app"):
        for key in sorted({getattr(r, attr) for r in examples}):
            subset = [r for r in test if getattr(r, attr) == key]
            name = attr + "/" + key
            if len(subset) < 3:
                blocks.append("insufficient test support: " + name)
            if not subset:
                continue
            before, after = metrics(subset), metrics(subset, model)
            if before["fn"] < after["fn"] or before["fp"] < after["fp"]:
                blocks.append("regression: " + name)
            slices[name] = {"rules": before, "candidate": after}
    elapsed = []
    for row in test:
        start = perf_counter_ns()
        model.predict(row.signals.features)
        elapsed.append((perf_counter_ns() - start) / 1e6)
    p95 = float(np.percentile(elapsed, 95))
    if p95 > 10:
        blocks.append("scorer latency")
    return {
        "model": asdict(model),
        "features": list(FEATURES),
        "rules": baseline,
        "candidate": score,
        "splits": {
            k: {"clips": len(v), "speakers": len({r.speaker for r in v})}
            for k, v in split.items()
        },
        "slices": slices,
        "scorer_p95_ms": round(p95, 5),
        "blocked_by": blocks,
        "synthetic": synthetic,
        "participants": len(groups),
    }


def fingerprint(items):
    return sha256(
        json.dumps(items, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def demo():
    # Pipeline exercise only. Deliberately varied confidence including counterexamples.
    rows = []
    for i in range(100):
        for j, (text, second, label) in enumerate(
            [
                ("paanch packet", "pandrah packet", "quantity"),
                ("cancel", "do not cancel", "action"),
                ("send to Neha", "send to Sneha", "person"),
                ("पाँच पैकेट", "", "clean"),
                ("thank you", "", "clean"),
                ("১৫ প্যাকেট", "", "clean"),
                ("कल सुबह", "", "other"),
                ("कल सुबह", "", "clean"),
            ]
        ):
            conf = (
                None
                if j in (3, 5)
                else (0.54 if (label != "clean") != (i % 7 == 0) else 0.94)
            )
            rows.append(
                Example(
                    f"demo-{i}",
                    ["hi", "en", "en", "hi", "en", "bn", "hi", "hi"][j],
                    label,
                    extract(text, second, confidence=conf),
                    ["delivery", "support"][i % 2],
                )
            )
    return train(rows, synthetic=True)

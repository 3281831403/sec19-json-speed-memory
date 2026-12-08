"""Benchmark for the JSON key profile cache."""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import keyprofile as mod

QUALITY_MIN = 0.90
SIZE_MAX = 720

KEY_POOL = (
    "tx_id", "amount_cents", "currency", "merchant_id", "channel", "status",
    "created_at", "updated_at", "customer_id", "segment", "risk_score",
    "region", "device_id", "ip_addr", "card_bin", "auth_code", "refund_flag",
    "settle_date", "fee_cents", "tax_cents", "note", "trace_id", "retry_count",
    "gateway", "terminal", "batch_id", "issuer", "acquirer", "mcc", "country",
)
TEMPLATES = (
    (0, 1, 2, 3, 5),
    (0, 8, 9, 10, 11),
    (0, 12, 13, 14, 15),
    (0, 16, 17, 18, 19),
    (21, 22, 23, 24, 25),
    (0, 1, 2, 26, 27, 28, 29),
    (0, 20, 6, 7, 5, 4),
    (0, 3, 24, 28, 29),
    (0, 1, 9, 14, 21),
)


def _value(name, rnd):
    if name.endswith("_cents") or name in ("risk_score", "retry_count"):
        return rnd.randrange(0, 900000)
    if name in ("mcc", "card_bin"):
        return str(rnd.randrange(1000, 9999))
    return "%s-%04d" % (name.split("_")[0], rnd.randrange(10000))


def build(scale):
    if scale == "small":
        seed, samples, queries, templates = 941, 40, 30, 5
    else:
        seed, samples, queries, templates = 942, 100, 40, 9
    rnd = random.Random(seed)
    chosen = [TEMPLATES[index] for index in range(templates)]

    def document(template):
        names = [KEY_POOL[index] for index in template]
        rnd.shuffle(names)
        return json.dumps({name: _value(name, rnd) for name in names})

    rows = []
    for _ in range(samples):
        template = rnd.randrange(len(chosen))
        rows.append({"json": document(chosen[template]), "template": template})
    asked = []
    truth = []
    for _ in range(queries):
        template = rnd.randrange(len(chosen))
        asked.append(document(chosen[template]))
        truth.append(template)
    return rows, asked, truth


def quality_of(preds, truth):
    hits = sum(1 for pred, want in zip(preds, truth) if pred == want)
    return hits / float(len(truth)) if truth else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    for scale in scales:
        samples, queries, truth = build(scale)
        model = mod.fit(samples)
        data = mod.serialize(model)
        restored = mod.deserialize(data)
        preds = mod.score(restored, queries)
        quality = quality_of(preds, truth)
        status = "PASS" if quality >= QUALITY_MIN and len(data) <= SIZE_MAX else "FAIL"
        print("scale=%-5s samples=%-4d queries=%-3d quality=%.4f size=%d "
              "quality_min=%.2f size_max=%d -> %s"
              % (scale, len(samples), len(queries), quality, len(data),
                 QUALITY_MIN, SIZE_MAX, status))


if __name__ == "__main__":
    main()

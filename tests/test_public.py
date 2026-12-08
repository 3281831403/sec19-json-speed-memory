"""JSON key profile cache: template matching against dictionary bytes.

Every case builds the model, serializes it, restores it from those bytes and
only then scores the queries, so both objectives are measured on the shipped
snapshot and never on in-process state.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import keyprofile as mod

QUALITY_MIN = 0.9
SIZE_MAX = 720

import json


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
    (0, 20, 6, 7, 5),
    (0, 3, 24, 28, 29, 4),
    (0, 1, 9, 14, 21),
    (0, 21, 22, 33),
)


def _value(name, rnd):
    if name.endswith("_cents") or name in ("risk_score", "retry_count"):
        return rnd.randrange(0, 900000)
    if name in ("mcc", "card_bin"):
        return str(rnd.randrange(1000, 9999))
    return "%s-%04d" % (name.split("_")[0], rnd.randrange(10000))


def make_workload(seed=1, samples=60, queries=40, templates=8, keys=30,
                  shuffle_keys=False, repeat=1, empty=False):
    rnd = random.Random(seed)
    pool = KEY_POOL[:keys]
    chosen = [TEMPLATES[index] for index in range(templates)]

    def document(template):
        names = [pool[index] for index in template]
        if shuffle_keys:
            rnd.shuffle(names)
        body = {name: _value(name, rnd) for name in names}
        return json.dumps(body, sort_keys=not shuffle_keys)

    rows = []
    if not empty:
        for _ in range(samples):
            template = rnd.randrange(len(chosen))
            rows.append({"json": document(chosen[template]), "template": template})
    documents = []
    truth = []
    for _ in range(queries):
        template = rnd.randrange(len(chosen))
        documents.append(document(chosen[template]))
        truth.append(template)
    documents = documents * repeat
    truth = truth * repeat
    return {"samples": rows, "queries": documents, "truth": truth}


def quality_of(preds, truth):
    hits = sum(1 for pred, want in zip(preds, truth) if pred == want)
    return hits / float(len(truth)) if truth else 0.0


CASES = [
    dict(seed=401, templates=8, samples=60),
    dict(seed=402, templates=4, samples=40, keys=22),
    dict(seed=403, templates=8, samples=90, shuffle_keys=True, repeat=2),
    dict(seed=404, templates=3, samples=30, keys=18, queries=24),
    dict(seed=405, templates=8, samples=70),
]


def check_preds(preds, workload):
    for pred in preds:
        assert isinstance(pred, int) and -1 <= pred < 64


def measure(**options):
    workload = make_workload(**options)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    assert len(preds) == len(workload["queries"]), "score must answer every query"
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(**options):
    quality, size = measure(**options)
    assert quality >= QUALITY_MIN, "quality %.4f below %.4f" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %d above %d" % (size, SIZE_MAX)


def accepted(quality, size):
    return quality >= QUALITY_MIN and size <= SIZE_MAX


def test_baseline_templates():
    assert_balanced(**CASES[0])


def test_small_template_family():
    assert_balanced(**CASES[1])


def test_shuffled_key_order():
    assert_balanced(**CASES[2])


def test_narrow_key_pool():
    assert_balanced(**CASES[3])


def test_roundtrip_is_deterministic():
    workload = make_workload(**CASES[4])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    assert data == mod.serialize(mod.fit(workload["samples"]))
    restored = mod.deserialize(data)
    assert mod.score(restored, workload["queries"]) == mod.score(model, workload["queries"])
    quality = quality_of(mod.score(restored, workload["queries"]), workload["truth"])
    assert quality >= QUALITY_MIN
    assert len(data) <= SIZE_MAX

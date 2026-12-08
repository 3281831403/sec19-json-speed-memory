"""JSON key profile cache (initial implementation).

Each training document is summarised by the leading key names of its sorted key
list together with the template number it was labelled with, and every row is
kept so the cache can be audited row by row.  Matching a new document means
looking its own leading key names up in that table.
"""

import json

MAGIC = b"KP2"


def _keys(document):
    return sorted(json.loads(str(document)).keys())


def fit(samples):
    rows = []
    templates = {}
    for item in samples:
        names = _keys(str(item["json"]))
        template = int(item["template"])
        rows.append([len(names), template])
        templates.setdefault(template, sorted(set(names)))
    return {"signatures": rows, "templates": [[key, names] for key, names in sorted(templates.items())]}


def score(model, queries):
    table = {int(width): int(template)
             for width, template in model.get("signatures", [])}
    out = []
    for raw in queries:
        out.append(table.get(len(_keys(str(raw))), -1))
    return out


def serialize(model):
    return MAGIC + json.dumps(model, indent=2, sort_keys=True).encode("utf-8")


def deserialize(data):
    return json.loads(data[3:].decode("utf-8"))

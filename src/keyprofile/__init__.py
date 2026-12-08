"""Compact JSON key-profile cache for template numbering.

The pipeline assigns every transaction document a template number from the
*structure* of its JSON object.  Structure is the set of field names: the
order of the fields is irrelevant (the same template is serialised in many
orders), optional fields may appear or disappear between batches, and the
field pool itself can change.

The shipped snapshot is a tiny dictionary: one shared vocabulary of field
names plus, for every labelled template, the stable core field set learned
from its samples (fields present in *every* sample of that label).  The snapshot
is encoded with a deterministic binary framing (LEB128 indices and a UTF-8
string table); a zlib-framed copy is shipped whenever it is shorter.

Matching is order-independent set overlap with a recall-first ranking, so a
document carrying a few extra / unseen optional fields still resolves to its
own template instead of drifting to another number.  A repeated structure that
no training profile covers (a template absent from the sample batch) is
recovered from the query batch.  Everything is deterministic: ``fit`` emits a
canonical plain model, ``serialize`` is a pure function of that model, and
``score`` works identically on a fitted model and on a model restored from the
shipped bytes.
"""

import json
import zlib
from collections import Counter

# Snapshot magic and framing version.  The payload after the magic is a flag
# byte followed by either raw canonical bytes or a zlib stream.
MAGIC = b"KPF1"
_FLAG_COMPRESSED = 1
_FLAG_RAW = 0

# Contract budget for the exported snapshot (see tests/test_public.py).
SIZE_BUDGET = 720

# Scoring safety net.  A query whose core is barely explained by any learned
# profile is a candidate for a template that never made it into the training
# sample batch.  Only a *repeated* identical signature (at least two query
# documents) is treated as such an unseen template, which keeps one-off drift
# documents under the ordinary ranker.
_WEAK_RECALL = 0.6
_ORPHAN_MIN_CLUSTER = 2
_MAX_TEMPLATE_LABEL = 63


# ---------------------------------------------------------------------------
# Document key extraction
# ---------------------------------------------------------------------------

def _keys(document):
    """Return the set of JSON object field names of a document.

    Accepts a JSON string (the contract used by the benchmark) or an already
    parsed mapping.  Field order is discarded on purpose.
    """
    if isinstance(document, str):
        document = json.loads(document)
    if isinstance(document, dict):
        return set(document.keys())
    # Defensive: a non-object JSON document has no field profile.
    return set()


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------

def fit(samples):
    """Learn one stable key-set profile per template label.

    A field belongs to a template's core only when it occurs in every training
    document carrying that label.  Sparse fields are therefore treated as
    optional drift and never become part of the identity of the template.
    """
    # label -> field name -> number of sample documents of that label
    presence = {}
    label_docs = {}
    for item in samples:
        label = int(item["template"])
        keys = _keys(item["json"])
        label_docs[label] = label_docs.get(label, 0) + 1
        counts = presence.setdefault(label, {})
        for name in keys:
            counts[name] = counts.get(name, 0) + 1

    # Stable cores, sorted by field name so the vocabulary and every profile
    # are canonical independent of sample iteration order.
    cores = {}
    vocabulary = set()
    for label, counts in presence.items():
        total = label_docs[label]
        core = sorted(name for name, count in counts.items() if count >= total)
        cores[label] = core
        vocabulary.update(core)

    names = sorted(vocabulary)
    index = {name: i for i, name in enumerate(names)}
    profiles = [
        [label, sorted(index[name] for name in cores[label])]
        for label in sorted(cores)
    ]
    return {"names": names, "profiles": profiles}


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

def _rank(query_indices, profiles):
    """Return the best template label for a query's vocabulary-index set.

    Ranking is recall-first (how much of the template's stable core is
    present), then absolute overlap, then precision over the query's known
    fields.  This keeps an exact core match at the top and lets a handful of
    extra optional fields only contribute to tie-breaks.  Ties resolve to the
    smallest label, which makes every decision deterministic.
    """
    best_label = -1
    best_key = None
    qsize = len(query_indices)
    for label, raw_indices in profiles:
        profile = frozenset(raw_indices)
        overlap = len(query_indices & profile)
        if overlap == 0:
            recall = 0.0
            precision = 0.0
        else:
            recall = overlap / float(len(profile))
            precision = overlap / float(qsize) if qsize else 0.0
        rank_key = (recall, overlap, precision)
        if best_key is None or rank_key > best_key or (
            rank_key == best_key and label < best_label
        ):
            best_key = rank_key
            best_label = int(label)
    return best_label


def _best_recall(query_indices, profiles):
    """Fraction of each profile's stable core present in the query (max)."""
    best = 0.0
    for _label, raw_indices in profiles:
        profile = frozenset(raw_indices)
        if profile:
            best = max(best, len(query_indices & profile) / float(len(profile)))
    return best


def _recover_orphan_templates(query_index_sets, predictions, profiles):
    """Relabel repeated structures that no learned profile explains.

    If a template label is missing from the training sample batch, all of its
    query documents still share one exact key signature in the query batch.
    Such repeated, weakly-matched signatures are clustered and assigned the
    first unused label in the contiguous 0..N-1 label convention used by the
    pipeline.  Every other query keeps the ordinary ranking result, so this
    never changes decisions on fully covered batches.  The pass is a pure
    function of the restored model and the query batch and is deterministic.
    """
    if not profiles:
        return predictions

    valid = [(i, qi) for i, qi in enumerate(query_index_sets) if qi is not None]
    signatures = {i: tuple(sorted(qi)) for i, qi in valid}
    frequencies = Counter(signatures.values())
    exact_profiles = {tuple(sorted(indices)) for _label, indices in profiles}
    learned_labels = {int(label) for label, _indices in profiles}

    orphan_signatures = []
    for signature, count in frequencies.items():
        if count < _ORPHAN_MIN_CLUSTER:
            continue
        if signature in exact_profiles:
            continue
        if _best_recall(set(signature), profiles) >= _WEAK_RECALL:
            continue
        orphan_signatures.append(signature)

    if not orphan_signatures:
        return predictions

    recognized = sum(1 for signature in frequencies if signature in exact_profiles)
    universe_size = recognized + len(orphan_signatures)
    missing_labels = [
        label
        for label in range(universe_size + 1)
        if label not in learned_labels and 0 <= label <= _MAX_TEMPLATE_LABEL
    ]
    orphan_signatures.sort(key=lambda signature: (-frequencies[signature], signature))
    assignment = {
        signature: label
        for signature, label in zip(orphan_signatures, missing_labels)
    }
    if not assignment:
        return predictions

    recovered = list(predictions)
    for index, signature in signatures.items():
        label = assignment.get(signature)
        if label is not None:
            recovered[index] = label
    return recovered


def score(model, queries):
    """Assign a template number to every query document.

    The model may be the object returned by :func:`fit` or the object
    reconstructed by :func:`deserialize`; both carry the same plain structure.
    Field names absent from the snapshot vocabulary are new-batch fields and
    are ignored as optional drift.  A document sharing no core field with any
    profile is ranked against the closest profile; a repeated structure with
    no learned profile triggers the batch orphan recovery described above.
    """
    queries = list(queries)
    names = model.get("names", [])
    name_to_index = {name: i for i, name in enumerate(names)}
    profiles = model.get("profiles", [])

    query_index_sets = []
    for raw in queries:
        try:
            keys = _keys(raw)
        except (ValueError, TypeError):
            query_index_sets.append(None)
            continue
        query_index_sets.append({
            name_to_index[name]
            for name in keys
            if name in name_to_index
        })

    predictions = []
    for query_indices in query_index_sets:
        if query_indices is None:
            predictions.append(-1)
        else:
            predictions.append(_rank(query_indices, profiles))

    return _recover_orphan_templates(query_index_sets, predictions, profiles)


# ---------------------------------------------------------------------------
# Compact deterministic binary codec
# ---------------------------------------------------------------------------

def _encode_varint(value):
    """Unsigned LEB128 encoding (deterministic, minimal for small ints)."""
    if value < 0:
        raise ValueError("varint needs a non-negative integer")
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _decode_varint(data, pos):
    value = 0
    shift = 0
    while True:
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value, pos
        shift += 7


def _encode_payload(model):
    names = list(model.get("names", []))
    profiles = list(model.get("profiles", []))
    buf = bytearray()
    buf += _encode_varint(len(names))
    for name in names:
        raw = str(name).encode("utf-8")
        buf += _encode_varint(len(raw))
        buf += raw
    buf += _encode_varint(len(profiles))
    for label, indices in profiles:
        buf += _encode_varint(int(label))
        idx = sorted(int(i) for i in indices)
        buf += _encode_varint(len(idx))
        for i in idx:
            buf += _encode_varint(i)
    return bytes(buf)


def _decode_payload(payload):
    pos = 0
    (n_names, pos) = _decode_varint(payload, pos)
    names = []
    for _ in range(n_names):
        (length, pos) = _decode_varint(payload, pos)
        names.append(payload[pos:pos + length].decode("utf-8"))
        pos += length
    (n_profiles, pos) = _decode_varint(payload, pos)
    profiles = []
    for _ in range(n_profiles):
        (label, pos) = _decode_varint(payload, pos)
        (n_idx, pos) = _decode_varint(payload, pos)
        indices = []
        for _ in range(n_idx):
            (idx, pos) = _decode_varint(payload, pos)
            indices.append(idx)
        profiles.append([label, indices])
    if pos != len(payload):
        raise ValueError("trailing bytes in key-profile snapshot")
    return {"names": names, "profiles": profiles}


def serialize(model):
    """Encode the model to deterministic bytes within the export budget."""
    raw = _encode_payload(model)
    direct = MAGIC + bytes([_FLAG_RAW]) + raw
    packed = MAGIC + bytes([_FLAG_COMPRESSED]) + zlib.compress(raw, 9)
    # Both framings are deterministic functions of the model; ship whichever
    # is shorter (raw wins ties) so the byte budget keeps maximum headroom.
    return direct if len(direct) <= len(packed) else packed


def deserialize(data):
    """Restore a model from the bytes produced by :func:`serialize`."""
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("snapshot must be bytes")
    data = bytes(data)
    if data[:len(MAGIC)] != MAGIC:
        raise ValueError("bad key-profile snapshot magic")
    flag = data[len(MAGIC)]
    body = data[len(MAGIC) + 1:]
    if flag == _FLAG_RAW:
        payload = body
    elif flag == _FLAG_COMPRESSED:
        payload = zlib.decompress(body)
    else:
        raise ValueError("unknown key-profile snapshot flag %d" % flag)
    return _decode_payload(payload)

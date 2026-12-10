"""Explicitly selected, causal exports of MemoryStore entries.

No raw media, paths, transcript or descriptions are exported by default.
Downstream applications must enforce revocation independently.
"""
import hashlib
import json
import math
from dataclasses import asdict, is_dataclass


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("finite timestamp required")
    return value


def _identifier(scope, stream_id, segment_id):
    return hashlib.sha256(json.dumps([scope, stream_id, segment_id],
                                     separators=(",", ":")).encode()).hexdigest()


def export_entries(store, *, scope, selected_ids, now, start, end,
                   revoked_ids=(), include_description=False, redact=None):
    """Use the same fully-in-the-past rule as memlife.core.index.

    scope is an operator-provided consumer identifier. A selected entry
    must fall entirely in the requested absolute stream-clock window.
    """
    now, start, end = map(_number, (now, start, end))
    if not 0 <= start <= end or not isinstance(scope, str) or not scope:
        raise ValueError("invalid scope or interval")
    if isinstance(selected_ids, str) or isinstance(revoked_ids, str):
        raise ValueError("IDs must be collections")
    selected, revoked = set(selected_ids), set(revoked_ids)
    if include_description and not callable(redact):
        raise ValueError("explicit redaction function required for text export")
    if not isinstance(store.stream_id, str) or not store.stream_id:
        raise ValueError("invalid stream ID")
    seen, records = set(), []
    for entry in store.entries:
        r = asdict(entry) if is_dataclass(entry) else entry
        sid = r["segment_id"]
        if not isinstance(sid, str) or not sid or sid in seen:
            raise ValueError("duplicate or invalid segment ID")
        seen.add(sid)
        if sid not in selected or sid in revoked:
            continue
        a, b = _number(r["abs_start"]), _number(r["abs_end"])
        if not 0 <= a <= b:
            raise ValueError("invalid selected memory interval")
        if a < start or b > end or b > now:
            continue
        out = {"memory_id": _identifier(scope, store.stream_id, sid),
               "segment_id": sid, "stream_id": store.stream_id,
               "abs_start": a, "abs_end": b, "raw_media_included": False}
        if include_description:
            text = redact(r["description"])
            if not isinstance(text, str):
                raise ValueError("redactor must return text")
            out["description"] = text
        records.append(out)
    if selected - seen:
        raise ValueError("unknown selected segment IDs")
    return {"schema_version": 1, "cutoff": now,
            "records": sorted(records, key=lambda r: (r["abs_start"], r["memory_id"]))}


def revocations(store, *, scope, revoked_ids):
    if not isinstance(scope, str) or not scope or isinstance(revoked_ids, str):
        raise ValueError("invalid scope or revoked IDs")
    ids = set(revoked_ids)
    if not all(isinstance(i, str) and i for i in ids):
        raise ValueError("invalid revoked segment ID")
    return {"schema_version": 1, "revoke": sorted(_identifier(scope, store.stream_id, i) for i in ids)}

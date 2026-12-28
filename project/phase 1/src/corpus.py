"""Streaming corpus I/O and stable document-level split identifiers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


TRAIN_FILES = (
    "train_acts.json",
    "train_high_courts.json",
    "train_supreme_court.json",
    "train_tribunals.json",
)


def corpus_files(data_dir, sources=None):
    """Resolve only named training sources; never fall back to test JSON files."""
    names = list(TRAIN_FILES if sources is None else sources)
    if not names or set(names) - set(TRAIN_FILES):
        raise ValueError(f"sources must be a nonempty subset of {TRAIN_FILES}")
    files = []
    for name in names:
        candidates = [Path(data_dir) / name, Path(data_dir) / (name + "l")]
        found = [p for p in candidates if p.is_file()]
        if len(found) != 1:
            raise ValueError(f"Expected exactly one of {candidates}; found {found}")
        files.append(found[0])
    return files


def _read_value(first, events):
    """Consume one JSON value, keeping at most one document in memory."""
    from ijson.common import ObjectBuilder

    builder = ObjectBuilder()
    _, event, value = first
    builder.event(event, value)
    depth = int(event in ("start_map", "start_array"))
    while depth:
        _, event, value = next(events)
        builder.event(event, value)
        depth += int(event in ("start_map", "start_array"))
        depth -= int(event in ("end_map", "end_array"))
    return builder.value


def iter_json_records(path):
    """Read JSONL, a JSON array, an ID mapping, or a {data: [...]} wrapper."""
    path = Path(path)
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                if line.strip():
                    yield str(i), json.loads(line)
        return

    import ijson

    with path.open("rb") as f:
        events = iter(ijson.parse(f))
        first = next(events, None)
        if first is None:
            raise ValueError(f"Empty JSON file: {path}")
        if first[1] == "start_array":
            yield from ((str(i), rec) for i, rec in enumerate(ijson.items(events, "item")))
        elif first[1] == "start_map":
            for prefix, event, key in events:
                if event == "end_map" and prefix == "":
                    break
                if event != "map_key" or prefix != "":
                    raise ValueError(f"Unexpected JSON structure in {path}")
                value_event = next(events)
                if key == "data" and value_event[1] == "start_array":
                    index = 0
                    for child in events:
                        if child[1] == "end_array" and child[0] == "data":
                            break
                        yield str(index), _read_value(child, events)
                        index += 1
                else:
                    yield str(key), _read_value(value_event, events)
        else:
            raise ValueError(f"Expected a JSON object or array in {path}")
        # Exhaust the parser to detect trailing garbage rather than accepting it.
        for _ in events:
            raise ValueError(f"Trailing JSON content in {path}")


def record_text(record):
    if isinstance(record, str):
        text = record
    elif isinstance(record, dict):
        text = next((record[k] for k in ("text", "content", "document") if k in record), None)
    else:
        text = None
    if not isinstance(text, str):
        raise ValueError("Each corpus record must be a string or contain a string text/content/document")
    return text


def document_hash(text):
    """Whitespace-normalized duplicates share a split, even across source files."""
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def is_validation(text, fraction, seed):
    if not 0 < fraction < 1:
        raise ValueError("validation fraction must be strictly between 0 and 1")
    digest = hashlib.sha256(f"{seed}:{document_hash(text)}".encode()).digest()
    return int.from_bytes(digest[:8], "big") < int(fraction * 2**64)

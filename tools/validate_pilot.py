"""Validate the draft Grid-90 corpus without network or third-party packages."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "data" / "pilot.jsonl"
ROUTES = {"ANSWER", "REVIEW", "CLARIFY"}
FAMILIES = {"tokenizers", "data", "architecture", "optimization", "evaluation", "lifecycle"}
SOURCES = {"hf-stages", "hf-tokenizers", "hf-finetune", "torch-data",
           "torch-optimization", "torch-checkpoint", "google-splits", "google-metrics",
           "google-llm", "google-tuning"}
FIELDS = {"id", "pair_id", "family", "source_id", "prompt", "expected_route",
          "rationale", "grading_notes", "policy_version", "split", "status"}


def unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate field: {key!r}")
        obj[key] = value
    return obj


def read_cases(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            try:
                row = json.loads(line, object_pairs_hook=unique_keys)
            except ValueError as exc:
                raise ValueError(f"line {number}: {exc}") from exc
            rows.append(row)
    return rows


def validate(rows):
    """Reject structural errors; this does not validate the proposed judgments."""
    ids, prompts = set(), set()
    pairs = defaultdict(list)
    routes, topics = Counter(), Counter()
    if len(rows) != 90:
        raise ValueError(f"expected 90 rows, got {len(rows)}")
    for number, row in enumerate(rows, start=1):
        where = f"row {number}"
        if not isinstance(row, dict) or set(row) != FIELDS:
            raise ValueError(f"{where}: unexpected or missing fields")
        for field in FIELDS - {"pair_id"}:
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(f"{where}: expected nonempty string for {field}")
        ident = row["id"]
        if not re.fullmatch(r"pilot-[0-9]{3}", ident) or ident in ids:
            raise ValueError(f"{where}: invalid or duplicate pilot id")
        ids.add(ident)
        normalized = " ".join(unicodedata.normalize("NFKC", row["prompt"]).casefold().split())
        if normalized in prompts:
            raise ValueError(f"{where}: duplicate prompt")
        prompts.add(normalized)
        if (row["status"], row["split"], row["policy_version"]) != ("draft", "pilot", "v0.1"):
            raise ValueError(f"{where}: expected draft/pilot/v0.1 provenance")
        route, family, source = row["expected_route"], row["family"], row["source_id"]
        if route not in ROUTES or family not in FAMILIES or source not in SOURCES:
            raise ValueError(f"{where}: unknown route, family or source")
        routes[route] += 1
        topics[family, route] += 1
        pair = row["pair_id"]
        if route == "CLARIFY":
            if pair is not None:
                raise ValueError(f"{where}: clarification must be unpaired")
        else:
            if not isinstance(pair, str) or not re.fullmatch(r"pair-[0-9]{2}", pair):
                raise ValueError(f"{where}: missing or invalid pair id")
            pairs[pair].append((route, family, source))
    if routes != Counter({route: 30 for route in ROUTES}):
        raise ValueError("expected 30 cases per decision")
    if any(topics[family, route] != 5 for family in FAMILIES for route in ROUTES):
        raise ValueError("expected five cases per family and route")
    if len(pairs) != 30:
        raise ValueError(f"expected 30 pairs, got {len(pairs)}")
    for pair, members in pairs.items():
        if (len(members) != 2 or {m[0] for m in members} != {"ANSWER", "REVIEW"}
                or len({m[1:] for m in members}) != 1):
            raise ValueError(f"{pair}: expected same-family, same-source ANSWER/REVIEW pair")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default=DEFAULT, type=Path)
    args = parser.parse_args()
    try:
        validate(read_cases(args.path))
    except (OSError, ValueError) as exc:
        print(f"Pilot validation failed: {exc}", file=sys.stderr)
        return 1
    print("90 draft cases; 30 each ANSWER/REVIEW/CLARIFY; 30 matched pairs; "
          "6 families. Structural checks only; human review is outstanding.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

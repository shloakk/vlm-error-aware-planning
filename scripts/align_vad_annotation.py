"""Filter a released VAD annotation to the tokens in an action cache.

Run this script with the VAD Python environment.  That environment uses the
same legacy NumPy version that later unpickles the annotation, avoiding an
incompatible ``numpy._core`` reference in the output pickle.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import sys


def row_token(row: dict) -> str:
    for key in ("token", "sample_idx", "sample_token"):
        value = row.get(key)
        if value:
            return str(value)
    raise KeyError("annotation row has no token")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.annotation.resolve() == args.output.resolve():
        raise SystemExit("refusing to overwrite the source annotation")

    with args.cache.open() as handle:
        cache_rows = [json.loads(line) for line in handle if line.strip()]
    cache_tokens = {str(row["token"]) for row in cache_rows}
    if len(cache_tokens) != len(cache_rows):
        raise SystemExit("action cache contains duplicate tokens")

    with args.annotation.open("rb") as handle:
        annotation = pickle.load(handle)
    infos = annotation["infos"] if isinstance(annotation, dict) else annotation

    filtered = [row for row in infos if row_token(row) in cache_tokens]
    filtered_tokens = {row_token(row) for row in filtered}
    if len(filtered_tokens) != len(filtered):
        raise SystemExit("annotation contains duplicate selected tokens")
    if filtered_tokens != cache_tokens:
        missing = sorted(cache_tokens - filtered_tokens)
        raise SystemExit(
            f"annotation is missing {len(missing)} cache tokens; first={missing[:5]}"
        )

    if isinstance(annotation, dict):
        output = dict(annotation)
        output["infos"] = filtered
    else:
        output = filtered

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp")
    with temporary.open("wb") as handle:
        pickle.dump(output, handle, protocol=4)
    temporary.replace(args.output)

    # Reopen with this exact interpreter before declaring the artifact valid.
    with args.output.open("rb") as handle:
        verified = pickle.load(handle)
    verified_infos = verified["infos"] if isinstance(verified, dict) else verified
    if [row_token(row) for row in verified_infos] != [row_token(row) for row in filtered]:
        raise SystemExit("written annotation failed ordered-token verification")

    print(f"PYTHON {sys.version.split()[0]}")
    try:
        import numpy
        print(f"NUMPY {numpy.__version__}")
    except ImportError:
        print("NUMPY unavailable")
    print(f"SOURCE_ROWS {len(infos)}")
    print(f"ALIGNED_ROWS {len(filtered)}")
    print(f"CACHE_ROWS {len(cache_rows)}")
    print(f"OUTPUT {args.output}")
    print("TRAIN_ALIGNMENT_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

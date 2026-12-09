"""Build an expected-by-predicted confusion matrix from a saved evaluation. Review class errors without reloading the model."""
import argparse
import json
from pathlib import Path


def summarize(data):
    labels = ("buy", "wait", "skip")
    matrix = {label: dict.fromkeys(labels, 0) for label in labels}
    unavailable = 0
    for row in data["rows"]:
        if not isinstance(row, dict):
            raise ValueError("evaluation rows must be objects")
        expected = row["expected"]
        if expected not in matrix:
            raise ValueError("unknown expected label")
        baseline = row.get("baseline")
        if baseline is not None and not isinstance(baseline, dict):
            raise ValueError("baseline must be an object or null")
        if baseline is None or baseline.get("choice") is None:
            unavailable += 1
            continue
        choice = baseline["choice"]
        if not isinstance(choice, str) or choice not in labels:
            raise ValueError("unknown prediction label")
        matrix[expected][choice] += 1
    return {"expected_by_predicted": matrix, "unavailable": unavailable}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="path to the saved input file")
    args = parser.parse_args()
    try:
        with args.input.open(encoding="utf-8-sig") as source:
            data = json.load(source)
        result = summarize(data)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"Invalid input: {exc}\n")
    print(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

"""Build an expected-by-predicted confusion matrix from a saved evaluation. Review class errors without reloading the model."""
import argparse
import json
from pathlib import Path


LABELS = ("buy", "wait", "skip")


def choice_for(row, field):
    result = row.get(field)
    if result is None:
        return None
    if not isinstance(result, dict):
        raise ValueError(f"{field} must be an object or null")
    choice = result.get("choice")
    if choice is not None and choice not in LABELS:
        raise ValueError(f"unknown {field} prediction label")
    return choice


def summarize(data, order_changes=False):
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        raise ValueError("expected a list of evaluation rows")
    matrix = {label: dict.fromkeys(LABELS, 0) for label in LABELS}
    unavailable = changed = comparable = 0
    for row in data["rows"]:
        if not isinstance(row, dict):
            raise ValueError("evaluation rows must be objects")
        expected = row["expected"]
        if expected not in LABELS:
            raise ValueError("unknown expected label")
        baseline = choice_for(row, "baseline")
        if order_changes:
            reordered = choice_for(row, "reordered")
            if baseline is None or reordered is None:
                unavailable += 1
                continue
            matrix[baseline][reordered] += 1
            comparable += 1
            changed += baseline != reordered
        elif baseline is None:
            unavailable += 1
        else:
            matrix[expected][baseline] += 1
    if order_changes:
        return {"baseline_by_reordered": matrix, "unavailable": unavailable,
                "comparable": comparable, "changed": changed,
                "change_rate": changed / comparable if comparable else None}
    return {"expected_by_predicted": matrix, "unavailable": unavailable}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="path to the saved input file")
    parser.add_argument("--order-changes", action="store_true",
                        help="compare baseline choices with the reversed option order")
    args = parser.parse_args()
    try:
        with args.input.open(encoding="utf-8-sig") as source:
            data = json.load(source)
        result = summarize(data, args.order_changes)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"Invalid input: {exc}\n")
    print(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

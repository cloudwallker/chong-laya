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


def summarize(data, order_changes=False, by_category=False):
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        raise ValueError("expected a list of evaluation rows")
    matrix = {label: dict.fromkeys(LABELS, 0) for label in LABELS}
    categories = {}
    unavailable = changed = comparable = 0
    for row in data["rows"]:
        if not isinstance(row, dict):
            raise ValueError("evaluation rows must be objects")
        expected = row["expected"]
        if expected not in LABELS:
            raise ValueError("unknown expected label")
        baseline = choice_for(row, "baseline")
        if by_category:
            category = row.get("category")
            if not isinstance(category, str) or not category.strip():
                raise ValueError("a nonempty category is required")
            group = categories.setdefault(category.strip(), {"correct": 0, "scored": 0, "unavailable": 0})
            if baseline is None:
                group["unavailable"] += 1
            else:
                group["scored"] += 1
                group["correct"] += expected == baseline
        elif order_changes:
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
    if by_category:
        for group in categories.values():
            group["accuracy"] = group["correct"] / group["scored"] if group["scored"] else None
        return {"categories": categories}
    if order_changes:
        return {"baseline_by_reordered": matrix, "unavailable": unavailable,
                "comparable": comparable, "changed": changed,
                "change_rate": changed / comparable if comparable else None}
    return {"expected_by_predicted": matrix, "unavailable": unavailable}


def paraphrase_changes(data):
    """Match variants by pair ID, independent of row order."""
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        raise ValueError("expected a list of evaluation rows")
    pairs = {}
    for row in data["rows"]:
        if not isinstance(row, dict):
            raise ValueError("evaluation rows must be objects")
        key = row.get("pair_id")
        if not isinstance(key, str) or not key.strip():
            raise ValueError("expected a nonempty pair_id")
        variant, expected = row.get("variant"), row.get("expected")
        if variant not in ("original", "paraphrase") or expected not in LABELS:
            raise ValueError("unknown variant or expected label")
        pair = pairs.setdefault(key.strip(), {"expected": expected})
        if pair["expected"] != expected or variant in pair:
            raise ValueError("inconsistent labels or duplicate variant in pair")
        pair[variant] = choice_for(row, "baseline")

    matrix = {label: dict.fromkeys(LABELS, 0) for label in LABELS}
    changes = []
    unavailable = []
    for key, pair in sorted(pairs.items()):
        before, after = pair.get("original"), pair.get("paraphrase")
        if before is None or after is None:
            unavailable.append(key)
            continue
        matrix[before][after] += 1
        if before != after:
            changes.append({"pair_id": key, "expected": pair["expected"],
                            "original": before, "paraphrase": after})
    comparable = len(pairs) - len(unavailable)
    return {"original_by_paraphrase": matrix, "unavailable_pairs": unavailable,
            "comparable": comparable, "changed": len(changes), "changes": changes,
            "change_rate": len(changes) / comparable if comparable else None}


def class_report(data):
    """Score each decision class, excluding rows with no baseline prediction."""
    summary = summarize(data)
    matrix = summary["expected_by_predicted"]
    classes = {}
    for label in LABELS:
        correct = matrix[label][label]
        support = sum(matrix[label].values())
        predicted = sum(row[label] for row in matrix.values())
        classes[label] = {
            "support": support,
            "predicted": predicted,
            "precision": correct / predicted if predicted else None,
            "recall": correct / support if support else None,
            "f1": 2 * correct / (support + predicted) if support + predicted else None,
        }
    scores = [row["f1"] for row in classes.values() if row["f1"] is not None]
    return {"classes": classes, "unavailable": summary["unavailable"],
            "macro_f1": sum(scores) / len(scores) if scores else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="path to the saved input file")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--by-category", action="store_true",
                      help="show correct, scored and unavailable baselines per category")
    mode.add_argument("--paraphrase-changes", action="store_true",
                      help="compare baseline choices within each original/paraphrase pair")
    mode.add_argument("--order-changes", action="store_true",
                        help="compare baseline choices with the reversed option order")
    mode.add_argument("--class-report", action="store_true",
                      help="show per-decision precision, recall, F1 and macro F1")
    args = parser.parse_args()
    try:
        with args.input.open(encoding="utf-8-sig") as source:
            data = json.load(source)
        if args.class_report:
            result = class_report(data)
        elif args.paraphrase_changes:
            result = paraphrase_changes(data)
        else:
            result = summarize(data, args.order_changes, args.by_category)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"Invalid input: {exc}\n")
    print(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

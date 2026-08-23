import argparse
import json
from collections import defaultdict, Counter
from pathlib import Path

def classify_step_regime(labels, masks):
    labels = labels or []
    masks = masks or []
    supervised = [lab for lab, m in zip(labels, masks) if m]
    if not supervised:
        return "no_supervision"
    obs = [x for x in supervised if x is not None]
    if not obs:
        return "no_supervision"
    pos = sum(x == 1 for x in obs)
    neg = sum(x == 0 for x in obs)
    unk = sum(x is None for x in supervised)
    if pos > 0 and neg > 0:
        return "mixed"
    if pos > 0 and neg == 0 and unk == 0:
        return "all_pos"
    if neg > 0 and pos == 0 and unk == 0:
        return "all_neg"
    if pos > 0 and neg == 0 and unk > 0:
        return "pos_with_unknown"
    if neg > 0 and pos == 0 and unk > 0:
        return "neg_with_unknown"
    return "other"

def local_signal(row):
    sig = row.get("step_signal_local") or {}
    return {
        "observed": int(sig.get("observed", 0) or 0),
        "pos": int(sig.get("pos", 0) or 0),
        "neg": int(sig.get("neg", 0) or 0),
        "none": int(sig.get("none", 0) or 0),
        "mixed": bool(sig.get("mixed", False)),
    }

def integration_signal(row):
    sig = row.get("step_signal_integration") or {}
    return {
        "observed": int(sig.get("observed", 0) or 0),
        "pos": int(sig.get("pos", 0) or 0),
        "neg": int(sig.get("neg", 0) or 0),
        "none": int(sig.get("none", 0) or 0),
        "mixed": bool(sig.get("mixed", False)),
    }

def rank_failing_candidate(row):
    loc = local_signal(row)
    integration = integration_signal(row)
    parse_ok = 0 if row.get("parse_error") else 1
    nonempty = 1 if (row.get("answer") or "").strip() else 0
    if loc["mixed"]:
        level = 4
    elif loc["neg"] > 0:
        level = 3
    elif integration["mixed"]:
        level = 2
    elif integration["neg"] > 0:
        level = 1
    else:
        level = 0
    balance_local = min(loc["pos"], loc["neg"])
    balance_integration = min(integration["pos"], integration["neg"])
    return (
        level,
        balance_local,
        loc["observed"],
        loc["neg"],
        -loc["none"],
        balance_integration,
        integration["observed"],
        integration["neg"],
        parse_ok,
        nonempty,
        -len(row.get("answer", "")),
    )

def rank_passing_candidate(row):
    loc_reg = classify_step_regime(row.get("step_labels_local"), row.get("step_masks"))
    parse_ok = 0 if row.get("parse_error") else 1
    nonempty = 1 if (row.get("answer") or "").strip() else 0
    loc = local_signal(row)

    regime_score = {
        "all_pos": 5,
        "pos_with_unknown": 4,
        "mixed": 3,
        "no_supervision": 2,
        "all_neg": 1,
        "neg_with_unknown": 1,
        "other": 0,
    }.get(loc_reg, 0)

    return (
        regime_score,
        loc["pos"],
        -loc["neg"],
        parse_ok,
        nonempty,
        -len(row.get("answer", "")),
    )

def main():
    parser = argparse.ArgumentParser(
        description="Select at most one passing and one failing candidate per task."
    )
    parser.add_argument("--input", required=True, help="Officially validated candidate JSONL")
    parser.add_argument(
        "--output",
        required=True,
        help="Selected training candidates (at most one passing and one failing per task)",
    )
    args = parser.parse_args()

    groups = defaultdict(list)
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            groups[row.get("task_id")].append(row)

    out_rows = []
    stats = Counter()

    for task_id, rows in groups.items():
        positives = [r for r in rows if int(r.get("outcome_label", 0)) == 1]
        negatives = [r for r in rows if int(r.get("outcome_label", 0)) == 0]

        selected_passing = None
        selected_failing = None

        if positives:
            positives = sorted(positives, key=rank_passing_candidate, reverse=True)
            selected_passing = positives[0]
            out_rows.append(selected_passing)
            stats["rows_positive_written"] += 1
        else:
            stats["groups_without_positive"] += 1

        if negatives:
            negatives = sorted(negatives, key=rank_failing_candidate, reverse=True)
            selected_failing = negatives[0]
            out_rows.append(selected_failing)
            stats["rows_negative_written"] += 1
        else:
            stats["groups_without_negative"] += 1

        stats["groups_total"] += 1
        stats["groups_with_positive"] += int(selected_passing is not None)
        stats["groups_with_negative"] += int(selected_failing is not None)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps({
        "groups_total": stats["groups_total"],
        "groups_with_positive": stats["groups_with_positive"],
        "groups_with_negative": stats["groups_with_negative"],
        "rows_positive_written": stats["rows_positive_written"],
        "rows_negative_written": stats["rows_negative_written"],
        "rows_total_written": stats["rows_positive_written"] + stats["rows_negative_written"],
        "groups_without_positive": stats["groups_without_positive"],
        "groups_without_negative": stats["groups_without_negative"],
        "output": args.output,
    }, indent=2))

if __name__ == "__main__":
    main()

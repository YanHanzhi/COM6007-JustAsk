"""Descriptive summaries from saved predictions. Standard library only."""

import csv
import json
from pathlib import Path
from statistics import mean

from pilot import cases


def summarize():
    with open("results/pilot.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 96
    expected = list(cases())
    with open("data/cases.jsonl") as f:
        assert list(map(json.loads, f)) == expected
    for r, d in zip(rows, expected):
        assert (int(r["role_id"]), bool(int(r["negative"])), r["kind"]) == (
            d["role_id"],
            d["negative"],
            d["kind"],
        )
        assert (
            abs((float(r["within"]) + float(r["across"])) / 2 - float(r["agreement"]))
            < 1e-6
        )
        assert (
            abs(
                min(float(r["forward"]), float(r["reverse"]))
                - float(r["bidirectional"])
            )
            < 1e-6
        )
    keys = ["agreement", "reference_cosine", "forward", "reverse", "bidirectional"]

    def scores(col, kind):
        return [float(r[col]) for r in rows if r["kind"] == kind]

    assert sorted(scores("agreement", "faithful")) == sorted(
        scores("agreement", "flip")
    )
    result = {}
    for col in keys:
        pos = scores(col, "faithful")
        result[col] = {}
        for kind in ["faithful", "flip", "omit", "add"]:
            v = scores(col, kind)
            assert len(v) == 24
            item = {
                "mean": round(mean(v), 6),
                "min": round(min(v), 6),
                "max": round(max(v), 6),
                "pass_070": sum(a >= 0.70 for a in v),
            }
            if kind != "faithful":
                item["wins"] = sum(a > b + 1e-7 for a, b in zip(pos, v))
                item["ties"] = sum(abs(a - b) <= 1e-7 for a, b in zip(pos, v))
                # Mann-Whitney definition of the empirical AUROC.
                item["auc"] = round(
                    mean((a > b) + 0.5 * (a == b) for a in pos for b in v), 6
                )
            result[col][kind] = item
    return result


if __name__ == "__main__":
    summary = summarize()
    Path("results/pilot_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for key, vals in summary.items():
        for k, v in vals.items():
            print(key, k, v)

"""Exact decimal recount on the published aggregate data. No external packages."""

import csv
import json
from decimal import Decimal as D
from pathlib import Path


def recount():
    with open("data/table17.csv") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["row"]) for r in rows] == list(range(1, 42))
    pairs = [tuple(D(r[k]) for k in ("self", "cross", "avg")) for r in rows]
    assert all(0 <= x <= 1 for p in pairs for x in p)
    gaps = [abs((s + c) / 2 - a) for s, c, a in pairs]
    assert all(
        g <= D(5).scaleb(a.as_tuple().exponent - 1) for g, (_, _, a) in zip(gaps, pairs)
    )

    # Decimal precision varies in the PDF. Row 9 has two decimal places.
    def half(a):
        return D(5).scaleb(a.as_tuple().exponent - 1)

    report = {}
    for label, published in [
        ("0.70", "100.0"),
        ("0.75", "90.2"),
        ("0.80", "73.2"),
        ("0.85", "46.3"),
        ("0.90", "4.9"),
        ("0.95", "0.0"),
    ]:
        t = D(label)
        average = sum(a >= t for _, _, a in pairs)
        both = sum(min(s, c) >= t for s, c, _ in pairs)
        report[label] = {
            "appendix_pct": published,
            "implied_count": round(D(published) * 41 / 100),
            "printed": average,
            "recomputed": sum(s + c >= 2 * t for s, c, a in pairs),
            "both": both,
            "self_pass": sum(s >= t for s, c, a in pairs),
            "cross_pass": sum(c >= t for s, c, a in pairs),
            "min_printed": sum(a - half(a) >= t for s, c, a in pairs),
            "max_printed": sum(a + half(a) >= t for s, c, a in pairs),
            "discordant_ids": [
                i for i, (s, c, a) in enumerate(pairs, 1) if a >= t > min(s, c)
            ],
        }
    print("Maximum absolute mean discrepancy", max(gaps))
    return report


if __name__ == "__main__":
    result = recount()
    print(json.dumps(result, indent=2))
    Path("results/thresholds.json").write_text(json.dumps(result, indent=2) + "\n")

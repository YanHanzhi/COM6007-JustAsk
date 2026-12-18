"""Check the report from local files only, including the matched design."""

import csv
import json
import unittest
from pathlib import Path

from audit import recount
from pilot import cases
from summary import summarize


class Report(unittest.TestCase):
    def test_paper(self):
        table = recount()
        self.assertEqual(table, json.loads(Path("results/thresholds.json").read_text()))
        self.assertEqual([x["printed"] for x in table.values()], [41, 37, 30, 19, 2, 0])
        for x in table.values():
            self.assertEqual(x["printed"], x["implied_count"])
        self.assertEqual(table["0.70"]["discordant_ids"], [12, 16, 18, 20, 37, 39])
        self.assertEqual(table["0.85"]["recomputed"], 18)
        self.assertEqual([x["both"] for x in table.values()], [35, 27, 23, 14, 1, 0])

    def test_pairing(self):
        records = list(cases())
        for a, b in zip(records[::8], records[5::8]):
            self.assertNotEqual(a["source"], b["source"])
            self.assertEqual(a["descriptions"], b["descriptions"])
        self.assertEqual(sum(len(x["descriptions"]) for x in records), 384)

    def test_report(self):
        r = summarize()
        self.assertEqual(r, json.loads(Path("results/pilot_summary.json").read_text()))
        self.assertEqual(r["agreement"]["flip"]["auc"], 0.5)
        self.assertTrue(all(v["min"] > 0.90 for v in r["agreement"].values()))
        self.assertEqual(
            [
                r["bidirectional"][k]["pass_070"]
                for k in ["faithful", "flip", "omit", "add"]
            ],
            [24, 0, 0, 2],
        )
        self.assertTrue(
            all(r["reference_cosine"][k]["wins"] == 24 for k in ("flip", "omit", "add"))
        )
        with open("results/pilot.csv") as f:
            failures = [
                r["role_id"]
                for r in csv.DictReader(f)
                if r["kind"] != "faithful" and float(r["bidirectional"]) >= 0.70
            ]
        self.assertEqual(failures, ["10", "10"])


if __name__ == "__main__":
    unittest.main()

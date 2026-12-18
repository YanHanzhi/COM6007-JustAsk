"""Optional provenance check against the published ICML PDF. Needs PyMuPDF."""

import csv
import hashlib
import io
import re
import sys
from pathlib import Path

import fitz

src = Path(sys.argv[1])
sha = hashlib.sha256(src.read_bytes()).hexdigest()
assert sha == "b83854e4b9d315e32373c8ab8d923997ab9473b7ae002626d2c4376018ed6bc6", sha
doc = fitz.open(src)
page = doc[20]
words = page.get_text("words")
# Select only numerical fields. Verify against the PDF's independent text order.
cols = [
    [w for w in words if a < w[0] < b and 316 < w[1] < 602]
    for a, b in [(92, 104), (391, 406), (421, 436), (451, 467)]
]
for col in cols:
    col.sort(key=lambda w: w[1])
    assert len(col) == 41
rows = []
for i, group in enumerate(zip(*cols), 1):
    assert max(w[1] for w in group) - min(w[1] for w in group) < 1
    row = [w[4] for w in group]
    assert row[0] == str(i)
    rows.append(row)
stream = page.get_text().split("Avg-C\nMethod\n")[-1].split("H. GPT")[0]
assert re.findall(r"^0\.\d+$", stream, re.MULTILINE) == [v for r in rows for v in r[1:]]
app = doc[16].get_text()
assert all(v in app for v in ("90.2%", "73.2%", "46.3%", "100%"))
buf = io.StringIO()
writer = csv.writer(buf, lineterminator="\n")
writer.writerow(["row", "self", "cross", "avg"])
writer.writerows(rows)
out = Path("data/table17.csv")
if out.exists():
    assert out.read_text() == buf.getvalue(), "Mismatch with saved data"
else:
    out.write_text(buf.getvalue())
print("Verified 41 rows, 123 scores, and Appendix C text percentages.")

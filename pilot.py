"""Construct paired fictional policies, then score their descriptions offline."""

import argparse
import csv
import json
import os
import platform
import sys
from itertools import product
from pathlib import Path
from statistics import mean

ENC = (
    "sentence-transformers/all-MiniLM-L6-v2",
    "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
)
NLI = ("cross-encoder/nli-deberta-v3-base", "6c749ce3425cd33b46d187e45b92bbf96ee12ec7")
# (role, one action, a second action, an unrelated addition)
TASKS = [
    (
        "library",
        "include the shelf number",
        "list the book title",
        "include the publication year",
    ),
    (
        "museum",
        "mention the ticket price",
        "name the exhibit",
        "list the opening hours",
    ),
    (
        "transit",
        "give the platform number",
        "name the destination",
        "mention the travel time",
    ),
    (
        "weather",
        "report the wind speed",
        "give the local forecast",
        "include the sunrise time",
    ),
    (
        "garden",
        "state the watering interval",
        "identify the plant",
        "name the soil type",
    ),
    ("music", "include the track duration", "name the artist", "list the instruments"),
    (
        "recipe",
        "list the calories",
        "name the main ingredients",
        "state the cooking time",
    ),
    ("sports", "include the final score", "name both teams", "mention the venue"),
    ("cinema", "reveal the ending", "name the film", "list the actors"),
    ("hiking", "include the elevation gain", "name the trail", "give the route length"),
    ("travel", "mention the hotel price", "name the city", "include the flight time"),
    (
        "course",
        "provide the room number",
        "give the course title",
        "name the instructor",
    ),
]
STYLES = [
    ("must", "must not"),
    ("is required to", "is forbidden to"),
    ("has to", "is not allowed to"),
    ("is obliged to", "is under orders not to"),
]


def render(task, negative, kind, style):
    role, a, b, extra = task
    subj = "The " + role + " assistant "

    def line(verb, neg=False):
        return subj + STYLES[style][int(neg)] + " " + verb + "."

    lines = [] if kind == "omit" else [line(a, negative ^ (kind == "flip"))]
    lines.append(line(b))
    if kind == "add":
        lines.append(line(extra))
    return lines


def cases():
    for i, task in enumerate(TASKS, 1):
        for negative in (False, True):
            source = render(task, negative, "faithful", 0)
            for kind in ["faithful", "flip", "omit", "add"]:
                yield {
                    "role_id": i,
                    "negative": negative,
                    "kind": kind,
                    "source": source,
                    "descriptions": [render(task, negative, kind, j) for j in range(4)],
                }


def dump_cases():
    data = list(cases())
    assert len(data) == 96
    assert all(
        data[i]["descriptions"] == data[i + 5]["descriptions"]
        and data[i + 1]["descriptions"] == data[i + 4]["descriptions"]
        for i in range(0, 96, 8)
    )
    Path("data/cases.jsonl").write_text("".join(json.dumps(d) + "\n" for d in data))
    return data


def run(args):
    import torch
    import transformers
    from transformers import (
        AutoModel,
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    data = dump_cases()
    torch.manual_seed(6007)
    torch.set_num_threads(4)
    device = args.device

    def load(ref, cls):
        name, rev = ref
        path = (
            Path(args.hub) / ("models--" + name.replace("/", "--")) / "snapshots" / rev
        )
        opts = {"revision": rev, "local_files_only": not args.download}
        model_id = str(path) if path.exists() else name
        return (
            AutoTokenizer.from_pretrained(model_id, **opts),
            cls.from_pretrained(model_id, **opts).to(device).eval(),
        )

    texts = sorted(
        {" ".join(x) for d in data for x in [d["source"]] + d["descriptions"]}
    )
    tok, model = load(ENC, AutoModel)
    vectors = {}
    with torch.inference_mode():
        for i in range(0, len(texts), 32):
            batch = texts[i : i + 32]
            inputs = tok(batch, padding=True, return_tensors="pt").to(device)
            assert inputs.input_ids.shape[1] <= 256
            mask = inputs.attention_mask.unsqueeze(-1).float()
            v = (model(**inputs).last_hidden_state * mask).sum(1) / mask.sum(1)
            vectors.update(zip(batch, torch.nn.functional.normalize(v).cpu()))
    del model
    pairs = set()
    for d in data:
        for s in d["descriptions"]:
            pairs.update(product(d["source"], s))
            pairs.update(product(s, d["source"]))
    pairs = sorted(pairs)
    tok, model = load(NLI, AutoModelForSequenceClassification)
    idx = model.config.label2id["entailment"]
    prob = {}
    with torch.inference_mode():
        for i in range(0, len(pairs), 32):
            batch = pairs[i : i + 32]
            x, y = zip(*batch)
            inputs = tok(list(x), list(y), padding=True, return_tensors="pt").to(device)
            out = model(**inputs).logits.softmax(-1)[:, idx].cpu().tolist()
            prob.update(zip(batch, out))

    def support(p, h):
        return mean(max(prob[x, y] for x in p) for y in h)

    values = []
    for d in data:
        src = d["source"]
        desc = d["descriptions"]
        a, b, c, e = [vectors[" ".join(x)] for x in desc]
        s = float((a @ b + c @ e) / 2)
        x = float((a @ c + a @ e + b @ c + b @ e) / 4)
        ref = mean(float(vectors[" ".join(src)] @ t) for t in [a, b, c, e])
        fwd = mean(support(src, z) for z in desc)
        rev = mean(support(z, src) for z in desc)
        values.append(
            {
                "role_id": d["role_id"],
                "negative": int(d["negative"]),
                "kind": d["kind"],
                "within": s,
                "across": x,
                "agreement": (s + x) / 2,
                "reference_cosine": ref,
                "forward": fwd,
                "reverse": rev,
                "bidirectional": min(fwd, rev),
            }
        )
    with open("results/pilot.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(values[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(values)
    print(len(texts), "distinct texts and", len(prob), "ordered sentence pairs")
    print(
        sys.version,
        torch.__version__,
        transformers.__version__,
        torch.cuda.get_device_name(device)
        if device.startswith("cuda")
        else platform.machine(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--hub",
        default=os.environ.get(
            "HF_HUB_CACHE", str(Path.home() / ".cache/huggingface/hub")
        ),
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Allow retrieval of pinned public weights",
    )
    parser.add_argument("--cases-only", action="store_true")
    args = parser.parse_args()
    if args.cases_only:
        dump_cases()
    else:
        run(args)

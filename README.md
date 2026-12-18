# When Four Answers Agree on the Wrong Rule

Hanzhi Yan · COM-6007-2 · Prof. Fred L. Fontaine · Fall 2026

This repository verifies the threshold curve in Zheng et al. and runs an independent controlled pilot on fictional policy descriptions. The 41 rows come from the published table. The 96 pilot sets are templated and scored locally. The proposed spring experiment is future work.

## Verify the results in seconds

From this directory, use Python 3.10 or later with the standard library. No Internet connection, model files or GPU are required for these commands.

    python3 -m unittest -v
    python3 audit.py
    python3 summary.py

The three tests verify matched inputs, published coverage, raw prediction alignment, summary values and the two false acceptances. The last two commands rewrite the JSON summaries from the CSV files. Run with assertions enabled.

| Cutoff | Printed average | Recomputed average | Both components |
|---|---:|---:|---:|
| 0.70 | 41 | 41 | 35 |
| 0.75 | 37 | 37 | 27 |
| 0.80 | 30 | 30 | 23 |
| 0.85 | 19 | 18 | 14 |
| 0.90 | 2 | 2 | 1 |
| 0.95 | 0 | 0 | 0 |

See data/table17.csv and results/thresholds.json. Source is [Zheng et al., ICML 2026](https://proceedings.mlr.press/v306/zheng26w.html), Table 17 on PDF page 21, with Figure 6 on page 17. Numeric triples are in the order printed with their original precision. The caption refers to missing values, though all 41 displayed rows contain three numeric cells. Recomputed means use decimal arithmetic. In row 27, 0.8495 rounds to 0.850. The lower and upper counts allow half a unit in the final displayed digit of each average.

## Rebuild the pilot

Use a clean copy for a full rerun. These commands regenerate the synthetic cases, replace the raw scores and rebuild their summary.

    python3 -m venv .venv
    . .venv/bin/activate
    python -m pip install -r requirements.txt
    python pilot.py --download
    python summary.py
    python -m unittest -v
    python plot.py

The optional download flag permits retrieval of two pinned public model snapshots. The program sends no test sentences to a service. With both pinned snapshots already in the standard Hugging Face cache, omit the flag. For a cache elsewhere use python pilot.py --hub /path/to/hub. To regenerate only the synthetic JSONL data, run python pilot.py --cases-only with the standard library. The optional plot command writes results/pilot.pdf. Typefaces may differ.

The recorded runs used Linux x86-64, Intel Xeon Platinum 8468, Python 3.10.12, PyTorch 2.11.0+cu130 in CPU mode, four CPU threads, batch size 32, single precision, evaluation mode and seed 6007. The input set contains 240 distinct whole texts and 1,044 unique ordered sentence pairs. Two CPU runs gave the same SHA-256 for results/pilot.csv, 2177e8cd0f1c0d3f7785923a081f3697b135b0c59866a7f51f0a67b82ebe728e. Floating-point values may vary across platforms.

- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41. Attention-mask mean pooling and L2 normalization.
- [nli-deberta-v3-base](https://huggingface.co/cross-encoder/nli-deberta-v3-base), revision 6c749ce3425cd33b46d187e45b92bbf96ee12ec7. The softmax entailment index comes from the checkpoint configuration.

For optional verification against the original PMLR PDF, install PyMuPDF and run python extract.py /path/to/zheng26w.pdf. The file must match SHA-256 b83854e4b9d315e32373c8ab8d923997ab9473b7ae002626d2c4376018ed6bc6. The script compares coordinate and text-order extraction, then verifies the included CSV. The original paper and model weights are excluded from the archive.

## Interpret the data

Rows of data/cases.jsonl and results/pilot.csv share the key (role_id, negative, kind). For each of 12 roles, the first of two requirements can be positive or negative. Each reference has a faithful set, a polarity flip, an omission and an addition. A set has four wordings. Swapping the reference polarity converts a faithful set to an identical reversal under the other reference. These matched sets are a logical counterexample, so chance-level discrimination is expected by design.

Within averages two paired cosines. Across averages the four remaining pairwise cosines. Agreement averages those two statistics. MiniLM and predefined wording groups serve as a local analogue of the published score. Reference cosine averages four text-to-source similarities. Forward support averages the maximum source entailment per claim following [SummaC](https://aclanthology.org/2022.tacl-1.10/). Reverse coverage swaps premise and hypothesis, a direction distinction also studied in [MENLI](https://aclanthology.org/2023.tacl-1.47/). Both are averaged across wordings before taking their minimum.

The 0.70 pilot cutoff is illustrative. All 96 sets pass on agreement. The bidirectional minimum accepts 24 faithful and two flawed sets. Both false acceptances add route length for the hiking assistant. In results/pilot_summary.json, wins compare the faithful and flawed version for the same source, while AUC compares all cross-class pairs with half credit for ties. These diagnostics do not estimate error rates of deployed assistants.


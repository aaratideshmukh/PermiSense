# PermiSense

**LLM-powered Android malware intelligence.** PermiSense triages Android apps from their static features. It asks Claude for a verdict, grounds that verdict in the most similar *known* apps (retrieval-augmented generation over PostgreSQL + pgvector), and shows a classic machine-learning score next to it. When the two disagree, it flags the app for a human.

Every number in this README comes from a de-duplicated, held-out test set, and the LLM is compared with simple baselines **on exactly the same apps**.

![stack](https://img.shields.io/badge/Flask-REST%20API-blue) ![stack](https://img.shields.io/badge/PostgreSQL-pgvector-336791) ![stack](https://img.shields.io/badge/Claude-structured%20outputs-d97757) ![stack](https://img.shields.io/badge/Docker-compose-2496ed)

## What it does

For each app (picked from the test set, typed as a feature list, or uploaded as an APK), PermiSense returns:

- **Claude's verdict**: malware or benign, a probability, the threat type (e.g. SMS fraud, dropper, root exploit), the key indicators, *innocent explanations* for the same features, a short summary and a recommended action. This comes back as validated JSON (structured outputs).
- **Similar known apps**: the 5 most similar labelled apps, ranked by Jaccard similarity over the 215 features (pgvector `bit` vectors with an HNSW index).
- **A classic second opinion**: a random-forest probability, which is also the fallback verdict when Claude is not configured.
- **A review flag**, raised when Claude and the random forest disagree or the probability is near 50%.
- **Explained features**: each feature found, in plain English, with system-only permissions highlighted.

## How it works

```
 APK / feature list / test app
            │
            ▼
   215 binary features ──► pgvector: 5 most similar labelled apps (train split only)
            │                              │
            ├──► random forest ──► score   │
            ▼                              ▼
   Claude prompt = instructions + 8 worked examples + neighbours (with what they share
                   and how they differ) + the app's features, each explained
            │
            ▼
   JSON verdict ──► report (saved to PostgreSQL) ──► REST API + web console
```

Claude is asked in three ways, so the evaluation shows what each part adds:

| Mode | Prompt contains |
|---|---|
| `zero_shot` | Instructions + the app's features |
| `few_shot` | + 8 worked examples (4 malware patterns, 4 benign look-alikes), picked deterministically from the training split |
| `rag` | + the 5 most similar labelled training apps, with shared and differing features |

## Data, and a trap most projects fall into

The [Drebin-215 dataset](https://doi.org/10.6084/m9.figshare.5854653) has 15,036 apps (5,560 malware, 9,476 benign) described by 215 binary features: permissions, API calls, intents and shell-command strings. It contains no apps and no code.

**About half the rows are exact duplicates.** With a careless random split, 66% of the "unseen" test rows have an identical copy in the training data, and a random forest appears to reach 98.8% accuracy. PermiSense removes duplicates *before* splitting. It also drops 3 feature vectors that occur with both labels, and 5 rows with missing values.

| | Apps |
|---|---|
| Unique apps kept | 7,253 (1,716 malware, 5,537 benign) |
| Train / validation / test | 5,077 / 1,088 / 1,088 (stratified, seed 42) |

The retrieval library holds the training split only, so a test app can never retrieve itself.

## Results

### Classic models, full test split (1,088 apps, 257 malware)

| Method | Accuracy | Precision | Recall | F1 (95% CI) | False-positive rate | ROC-AUC |
|---|---|---|---|---|---|---|
| Always "benign" | 0.764 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic regression | 0.958 | 0.875 | 0.957 | 0.914 (0.89–0.94) | 0.042 | 0.992 |
| Random forest | 0.972 | 0.935 | 0.946 | 0.940 (0.92–0.96) | 0.020 | 0.993 |
| Similar-app vote (k=5, retrieval only, no LLM) | 0.966 | 0.914 | 0.946 | 0.929 (0.91–0.95) | 0.028 | 0.985 |

### Claude

Claude is scored on a fixed stratified sample of 500 test apps (118 malware) in all three modes, and every baseline is re-scored on the same 500 apps. Run `permisense eval-llm --yes` to fill this in; the full table goes to [`results/REPORT.md`](results/REPORT.md).

*Pending: not run yet.*

## Run it

Requires Python 3.10+.

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; on macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
python scripts/download_data.py     # 6.5 MB of CSV, checksum-verified
permisense prepare                  # clean, de-duplicate, split
permisense baselines                # train + score the classic models, leakage check
permisense serve                    # http://127.0.0.1:5000
```

Without Claude credentials everything still works, and verdicts come from the random forest. To turn Claude on, set `ANTHROPIC_API_KEY` (or sign in with `ant auth login`). Choose the model with `PERMISENSE_MODEL` (default `claude-opus-5-5`; `claude-haiku-5-5` is much cheaper).

```bash
permisense eval-llm --model claude-haiku-5-5          # dry run: prints the call count and estimated cost
permisense eval-llm --model claude-haiku-5-5 --yes    # runs it; results are cached, so re-runs are free
permisense report                                     # writes results/REPORT.md
```

### With Docker (PostgreSQL + pgvector)

```bash
docker compose up --build           # http://127.0.0.1:8000
```

The database is reachable only from the app container, and the app only from this computer (`127.0.0.1`).

### APK upload

`pip install -e ".[apk]"` adds [androguard](https://github.com/androguard/androguard), which *reads* the APK (manifest and bytecode) without installing or running it. The upload is deleted right after parsing. The mapping to Drebin features approximates the original extractor; see [`src/permisense/apk.py`](src/permisense/apk.py).

## REST API

| Method | Path | |
|---|---|---|
| GET | `/api/health` | Library size, database, whether Claude is on |
| GET | `/api/features` | The 215 features with categories and notes |
| GET | `/api/samples?split=test&label=malware` | Held-out apps to try |
| POST | `/api/analyze` | `{"features": ["SEND_SMS", ...]}`, `{"vector": [0,1,...]}` or `{"sample_id": "drebin-00042"}`; optional `"mode"` and `"use_llm"` |
| POST | `/api/analyze/apk` | Multipart `file` |
| GET | `/api/analyses`, `/api/analyses/<id>` | Saved reports |

```bash
curl -s localhost:5000/api/analyze -H "Content-Type: application/json" \
  -d '{"features": ["SEND_SMS", "READ_PHONE_STATE", "android.intent.action.BOOT_COMPLETED"]}'
```

## Project layout

```
src/permisense/
  data.py      cleaning, de-duplication, stratified split
  features.py  the 215 features, categories and plain-English notes
  store.py     PostgreSQL + pgvector store (and a SQLite store for local use/tests)
  llm.py       prompts, worked-example selection, Claude call, JSON schema
  engine.py    one call → full report (retrieval + forest + Claude)
  evaluate.py  metrics, bootstrap CIs, cached LLM evaluation, leakage check
  app.py       Flask API + web console      apk.py  static APK feature extraction
tests/         offline tests with a synthetic dataset and a fake Claude client
```

## Limitations

- Drebin apps date from 2010–2012. Modern malware and modern benign apps look different, so these numbers say nothing about today's Play Store.
- Static features miss behaviour that only shows at runtime, and obfuscation can hide API calls.
- Claude's probability is self-reported, not calibrated. The report checks whether it at least agrees with its own verdict.
- The APK extractor approximates Drebin's and has only been unit-tested on hand-built inputs, not on real APKs.

## Data credit

Drebin features: Arp et al., "DREBIN: Effective and Explainable Detection of Android Malware in Your Pocket", NDSS 2014. 215-feature CSV: S. Yerima, figshare, [doi:10.6084/m9.figshare.5854653](https://doi.org/10.6084/m9.figshare.5854653).

## License

MIT

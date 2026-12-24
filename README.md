# PermiSense

[![CI](https://github.com/aaratideshmukh/PermiSense/actions/workflows/ci.yml/badge.svg)](https://github.com/aaratideshmukh/PermiSense/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)](pyproject.toml)
[![Data: Drebin-215](https://img.shields.io/badge/data-Drebin--215-8a5c00)](https://doi.org/10.6084/m9.figshare.5854653)
[![License: MIT](https://img.shields.io/badge/license-MIT-1e8449)](LICENSE)

**Android malware triage: a tested model decides, Claude explains.**

Give PermiSense an Android app. It says whether the app looks like malware, shows why, and tells you when a person should take a closer look. It only reads the app. Nothing is installed or run.

![The PermiSense web page: a malware verdict with its score, the most similar known apps and the features found](docs/screenshot.jpg)

*A test app the model had never seen, with Claude switched off.*

## What you get

- **A verdict**: malware, benign, or *can't tell* when there is nothing to judge, for example when an app hides its real code.
- **Reasons for a person to check**: the score is close, the app looks like malware once its harmless features are ignored, Claude disagrees, or the app asks for powerful newer permissions the model never learned about.
- **The most similar known apps**, out of 5,077.
- **Every feature found**, in plain English, with how common it is in normal apps and in malware. For an APK, also the text that gave it away.
- **Claude's second opinion** (optional): its own verdict, what points where, innocent explanations and a next step.

## How it works

1. **Read.** The app becomes 215 yes/no features: permissions, API calls, intents and shell commands.
2. **Score.** A random forest gives the verdict. It was trained on known apps and on malware *hidden inside normal apps*, because that is how much of it spreads.
3. **Look again.** A second model sees only the 59 suspicious features, so adding harmless ones cannot change its answer. If it does not believe a "benign" verdict, a person is asked.
4. **Compare.** The most similar known apps are looked up by Jaccard similarity, in PostgreSQL with pgvector or in SQLite.
5. **Explain.** Claude gets the features, 8 worked examples and the similar apps, and answers in a fixed JSON format. If it names a feature the app does not have, the report says so.

## Results

The scores come from 1,088 test apps, 257 of them malware. The model's design was chosen without them. The full report is in [`results/REPORT.md`](results/REPORT.md).

| Model | Accuracy | Precision | Recall | F1 (95% CI) | False alarms |
|---|---|---|---|---|---|
| **PermiSense** | 95.9% | 87.9% | 95.7% | 0.916 (0.89–0.94) | 4.1% |
| Plain random forest | 97.2% | 93.5% | 94.6% | 0.940 (0.92–0.96) | 2.0% |
| Vote of the 5 most similar apps | 96.6% | 91.4% | 94.6% | 0.929 (0.91–0.95) | 2.8% |
| Logistic regression | 95.8% | 87.5% | 95.7% | 0.914 (0.89–0.94) | 4.2% |
| Always "benign" | 76.4% | 0% | 0% | 0 | 0% |

A plain forest scores higher here, so why not use it? Because it is easy to fool.

### Can it be fooled?

Anyone can add unused code and permissions to an app. So the test malware gets extra harmless features, and nothing is taken away:

| Attack | Plain forest catches | PermiSense catches | PermiSense catches it or asks a person |
|---|---|---|---|
| None | 95% | 96% | 99% |
| Hidden inside a normal app (average of 20 tries) | 29% | 82% | 91% |
| The 10 most harmless features added | 21% | 89% | 95% |
| 10 features chosen against the model, app by app | 0% | 72% | 88% |
| 10 features chosen against the model *and* its second look | – | 75% | 86% |

PermiSense gives up about one point of accuracy on ordinary apps to keep working when someone tries to get past it.

### When should you trust it?

- It sends 13% of the test apps to a person. 29 of its 45 mistakes are among them. On the rest it is right 98.3% of the time.
- On apps unlike anything it learned from (27% of the test apps), its accuracy falls to 88.7%, with 12% false alarms.
- Real malware is rare. If 1 app in 100 is malware, only 19% of its alarms are real. At 1 in 10 it is 72%. An alarm means "look closer", not "delete it".

### And Claude?

Claude has not been scored yet, which is why it explains but does not decide. `permisense eval-llm` scores it on the same test apps in three ways, to show what each part adds: instructions only, with worked examples, and with the most similar known apps (RAG).

## A trap in the data

The [Drebin-215 dataset](https://doi.org/10.6084/m9.figshare.5854653) describes 15,036 apps, but **about half the rows are exact copies**. With a careless random split, 66% of the "unseen" test apps have a twin in the training data, and a plain forest seems to reach 98.8% accuracy. PermiSense removes the copies *before* splitting. That leaves 7,253 apps: 5,077 to learn from, 1,088 to make choices with and 1,088 for the final test. Only the first group is searched for similar apps, so a test app can never find itself.

## Run it

You need Python 3.10 or newer. These commands are for Windows PowerShell. On macOS and Linux, write `.venv/bin/` instead of `.venv\Scripts\`.

```powershell
python -m venv .venv
.venv\Scripts\pip install -e ".[dev,apk]"
.venv\Scripts\python scripts/download_data.py
.venv\Scripts\permisense prepare
.venv\Scripts\permisense baselines
.venv\Scripts\permisense serve
```

Then open http://127.0.0.1:5000. The download is 6.5 MB of yes/no values (no apps, no code) and its checksum is verified. `baselines` trains the model, attacks it and saves the scores, in about a minute.

### With Docker and PostgreSQL

```powershell
docker compose up --build
```

Then open http://127.0.0.1:8000. Only this computer can reach the app, and only the app can reach the database.

### With Claude

Everything except the second opinion works without Claude. To switch it on, sign in with `ant auth login` or set `ANTHROPIC_API_KEY`, then start PermiSense again.

Scoring Claude costs money, so nothing is sent without `--yes`, and the run stops before it passes the spending limit ($5 unless you change it with `--max-usd`):

```powershell
.venv\Scripts\permisense eval-llm --model claude-haiku-5-5
.venv\Scripts\permisense eval-llm --model claude-haiku-5-5 --yes
.venv\Scripts\permisense report
```

The first line only shows the expected cost: about $1 for 500 apps with Claude Haiku 5.5, about $45 with Claude Opus 5.6. Answers are saved, so a stopped run continues where it left off and no answer is paid for twice.

### Settings

| Variable | Default | What it does |
|---|---|---|
| `PERMISENSE_LLM` | `on` | `off` never contacts Claude |
| `PERMISENSE_MODEL` | `claude-opus-5-6` | The Claude model to ask |
| `PERMISENSE_DECIDER` | `forest` | `claude` lets Claude give the final verdict |
| `DATABASE_URL` | a SQLite file in `data/` | `postgresql://…` uses PostgreSQL with pgvector (install the `postgres` extra) |
| `PERMISENSE_MAX_APK_MB` | `100` | Largest upload |
| `PERMISENSE_APK_TIMEOUT` | `60` | Seconds allowed for reading one app |
| `PERMISENSE_ALLOWED_HOSTS` | none | Extra names the server answers to |

[`config.py`](src/permisense/config.py) has the rest.

## API

| Method | Path | |
|---|---|---|
| POST | `/api/analyze` | One of `features` (names), `vector` (215 zeros and ones) or `sample_id`; optional `mode` and `use_llm` |
| POST | `/api/analyze/apk` | An APK as multipart field `file` |
| GET | `/api/analyses`, `/api/analyses/<id>` | Saved reports |
| GET | `/api/samples?split=test&label=malware` | Test apps to try |
| GET | `/api/features`, `/api/health` | The 215 features; what is switched on |

```powershell
$app = @{ features = "SEND_SMS", "READ_PHONE_STATE", "android.intent.action.BOOT_COMPLETED" } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:5000/api/analyze -Method Post -ContentType application/json -Body $app
```

Without a server: `.venv\Scripts\permisense analyze SEND_SMS READ_PHONE_STATE android.intent.action.BOOT_COMPLETED`.

## Handling hostile files

- An uploaded APK is read in a separate process with limits on time, size and (on Linux) memory. That process is not given your Claude key or database password. The upload is deleted right after.
- Broken files, zip bombs, files with two versions of their own code and apps that hide their code get a clear message, never a "benign".
- Claude only ever sees names from PermiSense's own lists, never text from inside the app, so an app cannot give Claude instructions.
- The server answers only to this computer and refuses requests sent by other websites. The page runs no scripts except its own.

## Limits

- **The apps are old.** Drebin was collected from 2010 to 2012. The report says so when an app is newer, but how well the model does on today's apps has not been measured.
- **Reading is not running.** Code that is downloaded later, or well hidden, stays unseen.
- **The APK reader was tested on small apps built for its tests**, which can trigger all 215 features. It has not been tried on real apps from a store.
- **The attacks are simulated** on the feature lists. No malware was built, changed or run.
- **Claude's percentage is its own guess**, not a measured probability.

## Code

```
src/permisense/
  data.py        cleaning, removing copies, splitting
  features.py    the 215 features in plain English
  apk.py         reads an APK and finds the features
  models.py      the PermiSense model and the plain ones it is compared with
  robustness.py  the attacks, and whether it asks for a person when it should
  llm.py         Claude: prompts, examples, answer format, prices
  store.py       similar apps and saved reports (PostgreSQL + pgvector, or SQLite)
  engine.py      puts one report together
  evaluate.py    scores, and the paid test with its spending limit
  app.py, web/   REST API and web page
tests/           run offline, with made-up data, harmless APKs and a pretend Claude
```

Run the tests with `.venv\Scripts\python -m pytest`.

## Credit

Features: Arp et al., "DREBIN: Effective and Explainable Detection of Android Malware in Your Pocket", NDSS 2014. The 215-feature table: S. Yerima, figshare, [doi:10.6084/m9.figshare.5854653](https://doi.org/10.6084/m9.figshare.5854653).

MIT license.

# Causal Impact Platform

[![ci](https://github.com/miriamkiarie/Casual-Impact-Platform/actions/workflows/ci.yml/badge.svg)](https://github.com/miriamkiarie/Casual-Impact-Platform/actions/workflows/ci.yml)

**Question:** did the campaign change anything, or would it have happened anyway?

**The result in one line:** in a real test on 64,000 customers, the men's email added 0.68 buyers per 100 people (95% range 0.50 to
0.86) and the women's email added 0.31 (0.15 to 0.47).

**What it shows I can do:** plan a test before it runs, check it was fair, and report the change with its uncertainty instead of
a single number.

![Change in visits, purchases and spend for each email, with 95% ranges](docs/images/hillstrom.png)

## Real result (Hillstrom email data, run 31 December 2026)

Customers were split at random into three groups: a men's email, a women's email and no email. The split passes the fairness
check (p = 0.90).

| Campaign | Outcome | With email | Without | Change | 95% range |
|---|---|---|---|---|---|
| Men's email | Visited the site | 18.28% | 10.62% | +7.66 points | +7.00 to +8.32 |
| Men's email | Bought | 1.25% | 0.57% | +0.68 points | +0.50 to +0.86 |
| Men's email | Spend per person | $1.42 | $0.65 | +$0.77 | +$0.49 to +$1.05 |
| Women's email | Visited the site | 15.14% | 10.62% | +4.52 points | +3.89 to +5.16 |
| Women's email | Bought | 0.88% | 0.57% | +0.31 points | +0.15 to +0.47 |
| Women's email | Spend per person | $1.08 | $0.65 | +$0.42 | +$0.17 to +$0.68 |

All six hold up after adjusting for testing six things at once. The data covers two weeks after the emails, from one US retailer
in 2008, so it says nothing about long-term effects or about other shops. The cost of sending is not in the data.

Data: Kevin Hillstrom, MineThatData E-Mail Analytics Challenge, 2008. The file is not in this repository.

## What is inside

| Part | What it does | Data used so far |
|---|---|---|
| `src/causal_impact/readout.py` | Fair split check, change with a 95% range, adjustment for several tests | Real (Hillstrom) |
| `src/causal_impact/experiment_designer.py` | How many people a test needs, the price of peeking early, cost against benefit | SIMULATED |
| `src/causal_impact/quasi_experimental.py` | Difference in differences and matching, for when nobody randomised | SIMULATED |
| `src/causal_impact/report_generator.py` | One-page HTML report of a test plan | SIMULATED |
| `notebooks/` | Walk-through of the plan and of the two non-random methods | SIMULATED |

Reasons behind each choice: [docs/decisions.md](docs/decisions.md).

## Run it

    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python --require-hashes -r requirements-dev.lock
    .venv/bin/python -m pytest -q          # 87 tests

On Windows use `.venv\Scripts\python.exe` instead of `.venv/bin/python`.

For the real result, save the Hillstrom CSV as `data/raw/hillstrom.csv`, then set `PYTHONPATH=src` (PowerShell:
`$env:PYTHONPATH="src"`) and run `python scripts/analyse_hillstrom.py`.

## How changes get shipped (CI/CD)

```mermaid
flowchart LR
  P[Push] --> C[Style, security scan,<br/>tests, known-vulnerability check]
  C -- all pass --> B[Build the package]
  B --> T[Install it somewhere clean<br/>and use it]
  T -- version tag only --> R[(GitHub release)]
  C -- any fail --> X[Stop]
  T -- fail --> X
```

The steps are in [.github/workflows/ci.yml](.github/workflows/ci.yml). This project is a library, not an app, so it ships as an
installable package instead of a Docker image. Every push builds and tries the package. A release happens only when a version tag such as
`v0.1.0` is pushed, because people who install a library need version numbers that mean something. To go back, install an older release.

## Limits

- The two non-random methods have only been checked on simulated data where the true answer is known.
- Choosing who to email (uplift modelling) and deployment are not built.
- The automatic checks skip one known issue in Pillow (CVE-2026-137940), which has no fixed release yet. Matplotlib brings Pillow in.

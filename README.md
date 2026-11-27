# COEN874 Term Project — Q-learning vs SARSA vs Expected SARSA on CliffWalking

**Research question.** How does Q-learning compare with SARSA and Expected SARSA in online return, greedy-policy
optimality and cliff-fall frequency on `CliffWalking-v0` when the exploration rate ε varies?
(3 methods × 5 values of ε × 30 seeds, 50,000 environment steps each, equal tuning effort.)

## Setup (pinned versions)
Python 3.9.6, Gymnasium 1.1.1, NumPy 2.0.2, SciPy 1.13.1, Matplotlib 3.9.4, pandas 2.3.3, PyYAML 6.0.3, pytest 8.4.2,
python-docx 1.2.0, reportlab 4.2.5, svglib 1.5.1 (paper build only). PyTorch / Stable-Baselines3 are **not** needed (tabular study, own agent implementations).
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Note: `CliffWalking-v0` is the only registered version in Gymnasium 1.1.1 and has no time limit; we add `max_episode_steps=200`.

## One command per stage
| Output | Command |
|---|---|
| Unit tests | `python -m pytest -q tests` |
| **Smoke test** (2 seeds, 3k steps, small grid; < 1 min) | `PYTHON=python ./scripts/smoke_test.sh` |
| Tuning (tuning seeds 1000–1004) → `results/tune/` | `python scripts/tune.py` |
| Final runs (seeds 0–29) → `results/raw/runs.pkl` | `python scripts/run_experiments.py` |
| All figures (`figures/*.pdf`) and tables (`tables/*.csv`) | `ALSO_PNG=1 python scripts/analyze.py` |
| Paper (`paper/paper.pdf`, `paper/paper.docx`) | `python scripts/build_paper.py` |

Figure/table map: Fig. 1 `fig1_learning_curves`, Fig. 2 `fig2_final_distributions`, Fig. 3 `fig3_epsilon_sensitivity`,
Fig. 4 `fig4_behaviour`, Fig. 5 `fig5_alpha_and_path_type`, Fig. 6 `fig6_online_curves_extreme_eps`;
Table III `tables/main_results.csv`, Table IV / A1 `tables/stat_tests.csv`, per-seed scores `tables/per_seed_metrics.csv`,
fall model check `tables/falls_per_episode_vs_theory.csv`. Hyper-parameters: `config/config.yaml` (selected α in `results/tune/best_alpha.csv`).

## Layout
`src/cliffrl/` agents, DP (value iteration), runner, metrics, stats · `scripts/` pipeline · `tests/` unit tests · `results/raw/` raw per-seed logs (every episode of every run).

## Method summary
All agents share ε-greedy behaviour (constant ε) and the update Q ← Q + α(y − Q); targets: max (Q-learning), sampled Q(s′,a′) (SARSA), expectation under π_ε (Expected SARSA).
α is tuned per (method, ε) from the same 8-value grid on 5 tuning seeds (objective: mean greedy-evaluation return); greedy evaluation every 500 steps on a separate env instance.
Statistics: bootstrap 95% CI, Kruskal–Wallis, Mann–Whitney U + Holm correction, Cliff's δ and Cohen's d.

## Credits
Own implementations; Gymnasium (Towers et al., 2024), NumPy, SciPy, Matplotlib, pandas. AI-use: see the disclosure in the paper.

"""Stage 1: equal-effort tuning. Same alpha grid, same #seeds (disjoint from report seeds), same budget,
for every (method, epsilon). Objective = area under the greedy-evaluation curve (mean greedy return over all
evaluation points, separate env instance). Online-return AUC is also logged for the sensitivity analysis."""
import argparse, itertools, pickle, os
from multiprocessing import Pool
from common import load_cfg, outdir
from cliffrl.runner import run
from cliffrl.metrics import online_auc

def job(a):
    m, e, al, s, cfg = a
    r = run(m, al, e, s, cfg["budget_steps"], cfg["eval_every"], cfg["gamma"], cfg["env_id"])
    return dict(method=m, eps=e, alpha=al, seed=s, auc=online_auc(r, cfg["budget_steps"]), greedy_auc=float(r["ev_return"].mean()),
                final_greedy=float(r["ev_return"][-5:].mean()))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args(); cfg = load_cfg(a.smoke)
    jobs = [(m, e, al, s, cfg) for m, e, al, s in itertools.product(cfg["methods"], cfg["epsilons"], cfg["alpha_grid"], cfg["tune_seeds"])]
    with Pool(a.workers) as p: rows = p.map(job, jobs, chunksize=4)
    import pandas as pd
    df = pd.DataFrame(rows); d = outdir(a.smoke, "tune")
    df.to_csv(os.path.join(d, "tuning_raw.csv"), index=False)
    g = df.groupby(["method", "eps", "alpha"]).greedy_auc.mean().reset_index()
    best = g.loc[g.groupby(["method", "eps"]).greedy_auc.idxmax()][["method", "eps", "alpha", "greedy_auc"]]
    best.to_csv(os.path.join(d, "best_alpha.csv"), index=False)
    print(best.to_string(index=False))

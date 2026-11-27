"""Stage 2: final runs with tuned alpha on report seeds 0..N-1. Saves raw per-seed logs."""
import argparse, os, pickle
import pandas as pd
from multiprocessing import Pool
from common import load_cfg, outdir, run_kwargs
from cliffrl.runner import run, random_policy_return
from cliffrl.dp import value_iteration
from cliffrl.runner import make_env

def job(a):
    m, e, al, s, cfg = a
    return run(m, al, e, s, **run_kwargs(cfg))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args(); cfg = load_cfg(a.smoke)
    best = pd.read_csv(os.path.join(outdir(a.smoke, "tune"), "best_alpha.csv"))
    amap = {(r.method, round(r.eps, 6)): r.alpha for r in best.itertuples()}
    jobs = [(m, e, amap[(m, round(e, 6))], s, cfg) for m in cfg["methods"] for e in cfg["epsilons"] for s in range(cfg["report_seeds"])]
    with Pool(a.workers) as p: res = p.map(job, jobs, chunksize=2)
    env = make_env(cfg["env_id"], cfg["max_episode_steps"]); V, Q = value_iteration(env, cfg["gamma"])
    ref = dict(optimal_return=float(V[36]), random=[random_policy_return(s, cfg["env_id"], max_episode_steps=cfg["max_episode_steps"]) for s in range(cfg["report_seeds"])], V=V, Qstar=Q)
    with open(os.path.join(outdir(a.smoke, "raw"), "runs.pkl"), "wb") as f: pickle.dump(dict(runs=res, ref=ref, cfg=cfg), f)
    print("saved", len(res), "runs; V*(start) =", ref["optimal_return"])

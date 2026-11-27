"""Per-run scalar metrics (one score per seed = unit of analysis)."""
import numpy as np


def online_auc(res, budget):
    """Step-weighted mean per-step reward over the whole training run = total reward / budget.
    (Equal to the area under the online learning curve; cliff penalty included.)"""
    return float(res["ep_return"].sum() / budget)  # discards the unfinished last episode (negligible)


def final_online_return(res, budget, frac=0.2):
    """Mean return of episodes that *finished* in the last `frac` of the budget."""
    m = res["ep_end"] > (1 - frac) * budget
    return float(res["ep_return"][m].mean()) if m.any() else float("nan")


def falls_per_1k(res, budget):
    return float(res["ep_falls"].sum() / budget * 1000)


def final_greedy(res, last_k=5):
    """Mean greedy return over the last k evaluations (smooths oscillation; env deterministic)."""
    return float(res["ev_return"][-last_k:].mean())


def steps_to_threshold(res, thr):
    """First evaluation step at which greedy return >= thr; NaN-censored value = budget+1 if never."""
    idx = np.flatnonzero(res["ev_return"] >= thr)
    return int(res["ev_step"][idx[0]]) if len(idx) else int(res["ev_step"][-1]) + 1

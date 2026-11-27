"""Statistics: bootstrap CI, Mann-Whitney U, Kruskal-Wallis, Holm-Bonferroni, effect sizes."""
import numpy as np
from scipy import stats


def bootstrap_ci(x, stat=np.mean, n=10000, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    b = stat(x[idx], axis=1)
    return float(np.quantile(b, alpha / 2)), float(np.quantile(b, 1 - alpha / 2))


def cliffs_delta(x, y):
    """P(x>y) - P(x<y); in [-1,1]."""
    x, y = np.asarray(x), np.asarray(y)
    gt = (x[:, None] > y[None, :]).sum(); lt = (x[:, None] < y[None, :]).sum()
    return float((gt - lt) / (len(x) * len(y)))


def cohens_d(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    sp = np.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2))
    return float((x.mean() - y.mean()) / sp) if sp > 0 else float("nan")


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (step-down), same order as input."""
    p = np.asarray(pvals, float); m = len(p)
    order = np.argsort(p); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj


def mwu(x, y):
    try:
        return float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue)
    except ValueError:  # identical samples
        return 1.0


def kruskal(*groups):
    try:
        return float(stats.kruskal(*groups).pvalue)
    except ValueError:
        return 1.0

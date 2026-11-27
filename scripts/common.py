import os, sys, yaml
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

def load_cfg(smoke=False):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "config.yaml")))
    if smoke:  # tiny budget, 2 seeds, reduced grid: runs end-to-end in well under a minute
        cfg.update(budget_steps=3000, eval_every=500, report_seeds=2, tune_seeds=[1000, 1001],
                   alpha_grid=[0.1, 0.5], epsilons=[0.05, 0.1, 0.2])
    return cfg

def outdir(smoke, sub):
    d = os.path.join(ROOT, "results_smoke" if smoke else "results", sub)
    os.makedirs(d, exist_ok=True)
    return d


def run_kwargs(cfg):
    """Keyword arguments shared by every training run (single source: config/config.yaml)."""
    return dict(budget=cfg["budget_steps"], eval_every=cfg["eval_every"], gamma=cfg["gamma"], env_id=cfg["env_id"],
                max_episode_steps=cfg["max_episode_steps"])

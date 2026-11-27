"""Stage 3: regenerate every figure and table from raw per-seed results (no manual editing)."""
import argparse, os, pickle, json, itertools
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load_cfg, outdir, ROOT
from cliffrl import metrics as M, stats as S

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
if os.environ.get("ALSO_PNG"):  # optional raster previews (vector PDFs are the deliverable)
    from matplotlib.figure import Figure
    _sf = Figure.savefig
    Figure.savefig = lambda self, fn, *a, **k: (_sf(self, fn, *a, **k), _sf(self, str(fn).replace(".pdf", ".png"), *a, dpi=220, **k), _sf(self, str(fn).replace(".pdf", ".svg"), *a, **k))[0]
NAME = {"qlearning": "Q-learning", "sarsa": "SARSA", "expected_sarsa": "Expected SARSA"}
COL = {"qlearning": "#d95f02", "sarsa": "#1b9e77", "expected_sarsa": "#7570b3"}
MK = {"qlearning": "o", "sarsa": "s", "expected_sarsa": "^"}

def _light(c, f=0.65):
    import matplotlib.colors as mc
    r = np.array(mc.to_rgb(c)); return tuple(r + (1 - r) * f)

def curve_on_grid(res, budget, step, key="online"):
    edges = np.arange(0, budget + 1, step)
    if key == "eval":
        return res["ev_return"].astype(float)
    out = np.full(len(edges) - 1, np.nan)
    b = np.digitize(res["ep_end"], edges) - 1
    for i in range(len(out)):
        m = b == i
        if m.any(): out[i] = res["ep_return"][m].mean()
    # forward-fill empty bins (long episodes) so each seed contributes at every grid point
    for i in range(1, len(out)):
        if np.isnan(out[i]): out[i] = out[i - 1]
    return out

def mean_ci(mat, n=2000):
    mu = np.nanmean(mat, 0); ci = np.array([S.bootstrap_ci(mat[:, j][~np.isnan(mat[:, j])], n=n) for j in range(mat.shape[1])])
    return mu, ci[:, 0], ci[:, 1]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated subset of: tables,fig1,fig2,fig3,fig4,fig5,fig6,falls "
                    "(tables are always rebuilt because the figures read them; default: everything)")
    a = ap.parse_args(); only = {x.strip() for x in a.only.split(",") if x.strip()}
    want = lambda k: not only or k in only
    cfg = load_cfg(a.smoke); B = cfg["budget_steps"]
    raw = pickle.load(open(os.path.join(outdir(a.smoke, "raw"), "runs.pkl"), "rb"))
    runs, ref = raw["runs"], raw["ref"]
    FIG = os.path.join(ROOT, "figures_smoke" if a.smoke else "figures"); TAB = os.path.join(ROOT, "tables_smoke" if a.smoke else "tables")
    os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    opt = ref["optimal_return"]; rand_ret = np.mean([x[0] for x in ref["random"]]); rand_step = np.mean([x[1] for x in ref["random"]])
    thr = cfg["thresholds"]["safe_return"]
    # ---------- per-seed scalar table ----------
    rows = []
    for r in runs:
        g = M.final_greedy(r, cfg["final_eval_window"])
        rows.append(dict(method=r["method"], eps=r["eps"], alpha=r["alpha"], seed=r["seed"],
                         online_auc=M.online_auc(r, B), final_online=M.final_online_return(r, B, cfg["late_fraction"]),
                         greedy_return=g, opt_gap=opt - g, falls_per_1k=M.falls_per_1k(r, B),
                         steps_to_safe=M.steps_to_threshold(r, thr), cpu_s=r["cpu_s"],
                         episodes=len(r["ep_return"]),
                         goal_reached=float(r["ev_term"][-1]), optimal_path=float(r["ev_return"][-1] == opt), safe_path=float(r["ev_return"][-1] == thr)))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(TAB, "per_seed_metrics.csv"), index=False)
    methods, eps_l = cfg["methods"], cfg["epsilons"]
    # ---------- main results table (mean, 95% bootstrap CI) ----------
    mets = ["online_auc", "final_online", "opt_gap", "falls_per_1k", "steps_to_safe", "cpu_s"]
    out = []
    for e, m in itertools.product(eps_l, methods):
        x = df[(df.eps == e) & (df.method == m)]; row = dict(eps=e, method=NAME[m], alpha=x.alpha.iloc[0], n=len(x))
        for k in mets:
            lo, hi = S.bootstrap_ci(x[k].values, n=cfg["bootstrap_resamples"]); row[k] = f"{x[k].mean():.3f}"; row[k + "_ci"] = f"[{lo:.3f}, {hi:.3f}]"; row[k + "_mean"] = x[k].mean()
        row["frac_goal"] = x.goal_reached.mean(); row["frac_optimal_path"] = x.optimal_path.mean(); row["frac_safe_path"] = x.safe_path.mean()
        out.append(row)
    res_tab = pd.DataFrame(out); res_tab.to_csv(os.path.join(TAB, "main_results.csv"), index=False)
    # ---------- statistical tests ----------
    st = []
    for k in ["online_auc", "opt_gap", "falls_per_1k"]:
        for e in eps_l:
            grp = {m: df[(df.eps == e) & (df.method == m)][k].values for m in methods}
            pkw = S.kruskal(*grp.values())
            for m1, m2 in itertools.combinations(methods, 2):
                x, y = grp[m1], grp[m2]
                st.append(dict(metric=k, eps=e, pair=f"{NAME[m1]} vs {NAME[m2]}", mean_diff=x.mean() - y.mean(),
                               p_kw=pkw, p_raw=S.mwu(x, y), cliffs_delta=S.cliffs_delta(x, y), cohens_d=S.cohens_d(x, y)))
    st = pd.DataFrame(st)
    st["p_holm"] = np.nan
    for k in st.metric.unique():
        idx = st.index[st.metric == k]; st.loc[idx, "p_holm"] = S.holm(st.loc[idx, "p_raw"].values)
    st["significant"] = (st.p_holm < 0.05) if cfg["report_seeds"] >= 10 else "n/a (<10 seeds)"
    st.to_csv(os.path.join(TAB, "stat_tests.csv"), index=False)
    json.dump(dict(opt=opt, rand_return=rand_ret, rand_per_step=rand_step, seeds=cfg["report_seeds"], budget=B,
                   gymnasium=__import__("gymnasium").__version__), open(os.path.join(TAB, "reference.json"), "w"))
    # ---------- Fig 1: learning curves (eps = 0.1) ----------
    e0 = cfg["alpha_sensitivity_eps"] if cfg["alpha_sensitivity_eps"] in eps_l else eps_l[len(eps_l) // 2]
    step = cfg["eval_every"]; xs = np.arange(step, B + 1, step)
    if want("fig1"):
        fig, ax = plt.subplots(2, 1, figsize=(3.5, 4.1), sharex=True)
        for m in methods:
            sel = [r for r in runs if r["method"] == m and r["eps"] == e0]
            for j, key in enumerate(["online", "eval"]):
                mat = np.array([curve_on_grid(r, B, step, key) for r in sel]); mu, lo, hi = mean_ci(mat, cfg["curve_bootstrap_resamples"])
                ax[j].plot(xs, mu, color=COL[m], label=NAME[m], lw=1.2); ax[j].fill_between(xs, lo, hi, color=COL[m], alpha=0.2, lw=0)
        ax[0].set_ylim(-150, 0) if not a.smoke else None
        ax[0].set_title(f"(a) Online training return ($\\epsilon$={e0})"); ax[1].set_title(f"(b) Greedy evaluation return ($\\epsilon$={e0})")
        ax[1].axhline(opt, color="k", ls="--", lw=0.8, label=f"Optimal ({opt:.0f})"); ax[1].axhline(rand_ret, color="gray", ls=":", lw=0.8, label="Random policy")
        ax[1].set_ylim(-60, 0) if not a.smoke else None
        ax[0].set_xlabel(""); ax[1].set_xlabel("Environment steps")
        for x_ in ax: x_.set_ylabel("Return per episode")
        ax[1].legend(loc="lower right", frameon=False); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig1_learning_curves.pdf")); plt.close(fig)
    # ---------- Fig 2: final-performance distributions ----------
    if want("fig2"):
        fig, ax = plt.subplots(1, 2, figsize=(3.5, 2.3)); rng = np.random.default_rng(0)
        for j, (k, lab) in enumerate([("online_auc", "Online return per step"), ("falls_per_1k", "Cliff falls / 1k steps")]):
            data = [df[(df.eps == e0) & (df.method == m)][k].values for m in methods]
            ax[j].boxplot(data, widths=0.5, showfliers=False, medianprops=dict(color="k"))
            for i, (m, d) in enumerate(zip(methods, data)):
                ax[j].scatter(i + 1 + rng.uniform(-0.15, 0.15, len(d)), d, s=5, color=COL[m], alpha=0.8, zorder=3)
            ax[j].set_xticks(range(1, 4)); ax[j].set_xticklabels(["Q", "SARSA", "ESARSA"], fontsize=6); ax[j].set_ylabel(lab); ax[j].set_title(f"({'ab'[j]})")
            if k == "online_auc": ax[j].axhline(rand_step, color="gray", ls=":", lw=0.8)
        fig.suptitle(f"Per-seed values, $\\epsilon$={e0} (n={cfg['report_seeds']})", fontsize=7, y=1.0)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_final_distributions.pdf"), bbox_inches="tight"); plt.close(fig)
    # ---------- Fig 3: sensitivity to epsilon ----------
    if want("fig3"):
        fig, axs = plt.subplots(2, 2, figsize=(3.5, 3.6)); ax = axs.ravel()
        for j, (k, lab) in enumerate([("online_auc", "Online return per step"), ("opt_gap", "Optimality gap (greedy)"), ("falls_per_1k", "Cliff falls / 1k steps"), ("goal_reached", "Greedy policy reaches goal")]):
            for m in methods:
                mu, lo, hi = [], [], []
                for e in eps_l:
                    x = df[(df.eps == e) & (df.method == m)][k].values; l, h = S.bootstrap_ci(x, n=cfg["bootstrap_resamples"]); mu.append(x.mean()); lo.append(l); hi.append(h)
                mu, lo, hi = map(np.array, (mu, lo, hi))
                ax[j].errorbar(eps_l, mu, yerr=[mu - lo, hi - mu], color=COL[m], marker=MK[m], ms=3, lw=1, capsize=1.5, label=NAME[m])
            ax[j].set_xlabel("Exploration rate $\\epsilon$"); ax[j].set_ylabel(lab, fontsize=7); ax[j].set_title(f"({'abcd'[j]})", fontsize=8)
        ax[0].axhline(rand_step, color="gray", ls=":", lw=0.8, label="Random"); ax[0].legend(frameon=False, loc="lower left", fontsize=5.5)
        ax[1].set_yscale("symlog", linthresh=1)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_epsilon_sensitivity.pdf")); plt.close(fig)
    # ---------- Fig 4: behaviour (visit heat map + greedy policy) ----------
    if want("fig4"):
        arrows = {0: "↑", 1: "→", 2: "↓", 3: "←"}
        fig, ax = plt.subplots(3, 1, figsize=(3.5, 3.6))
        for j, m in enumerate(methods):
            sel = [r for r in runs if r["method"] == m and r["eps"] == e0]
            vis = np.mean([r["visits"] / r["visits"].sum() for r in sel], 0).reshape(4, 12)
            ax[j].imshow(np.log10(vis + 1e-6), cmap="Blues", vmin=-4, vmax=-0.5)
            ax[j].add_patch(plt.Rectangle((0.5, 2.5), 10, 1, color="k", alpha=0.85)); ax[j].text(5.5, 3, "cliff", color="w", ha="center", va="center", fontsize=6)
            Q = np.median([r["Q"] for r in sel], 0)  # median-Q policy across seeds
            for s in range(48):
                rr, cc = divmod(s, 12)
                if rr == 3 and 1 <= cc <= 10: continue
                ax[j].text(cc, rr, arrows[int(np.argmax(Q[s]))] if s != 47 else "G", ha="center", va="center", fontsize=7, color="#b30000")
            ax[j].text(0, 3, "S", ha="center", va="center", fontsize=7, color="#b30000")
            ax[j].set_xticks([]); ax[j].set_yticks([]); ax[j].set_title(f"{NAME[m]}", fontsize=8)
        fig.suptitle(f"Visitation (log$_{{10}}$, mean over seeds) and median-Q greedy policy, $\\epsilon$={e0}", fontsize=6.5, y=1.0)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig4_behaviour.pdf"), bbox_inches="tight"); plt.close(fig)
    # ---------- Fig 5: alpha sensitivity (tuning runs, 5 seeds) and path-type fractions ----------
    if want("fig5"):
        tune = pd.read_csv(os.path.join(outdir(a.smoke, "tune"), "tuning_raw.csv"))
        fig, ax = plt.subplots(2, 1, figsize=(3.5, 4.0))
        ee = e0 if e0 in set(tune.eps) else sorted(set(tune.eps))[0]
        for m in methods:
            t = tune[(tune.eps == ee) & (tune.method == m)].groupby("alpha").greedy_auc.agg(["mean", "std", "count"]).reset_index()
            ax[0].errorbar(t.alpha, t["mean"], yerr=t["std"], color=COL[m], marker=MK[m], ms=3.5, lw=1, capsize=2, label=NAME[m])
        ax[0].set_xscale("log"); ax[0].set_xlabel("Step size $\\alpha$"); ax[0].set_ylabel("Mean greedy return (tuning seeds)")
        ax[0].set_title(f"(a) Step-size sensitivity, $\\epsilon$={ee} (mean ± SD, n={len(cfg['tune_seeds'])})", fontsize=7); ax[0].legend(frameon=False)
        w = 0.27
        for i, m in enumerate(methods):
            fo = [res_tab[(res_tab.eps == e) & (res_tab.method == NAME[m])].frac_optimal_path.iloc[0] for e in eps_l]
            fs = [res_tab[(res_tab.eps == e) & (res_tab.method == NAME[m])].frac_safe_path.iloc[0] for e in eps_l]
            x = np.arange(len(eps_l)) + (i - 1) * w
            ax[1].bar(x, fo, w * 0.9, color=COL[m], label=f"{NAME[m]}: optimal (−13)"); ax[1].bar(x, fs, w * 0.9, bottom=fo, color=_light(COL[m]), edgecolor=COL[m], lw=0.6, label=f"{NAME[m]}: safe (−17)")
        ax[1].set_xticks(range(len(eps_l))); ax[1].set_xticklabels(eps_l); ax[1].set_xlabel("$\\epsilon$"); ax[1].set_ylabel("Fraction of seeds")
        ax[1].set_title("(b) Final greedy path type"); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig5_alpha_and_path_type.pdf")); plt.close(fig)
    # ---------- falls per episode in the last 20% of training vs first-order theory 11*eps/4 ----------
    if want("falls"):
        fe = []
        for r in runs:
            k = r["ep_end"] > (1 - cfg["late_fraction"]) * B
            if k.any(): fe.append(dict(method=r["method"], eps=r["eps"], falls_per_ep=r["ep_falls"][k].mean(), len_late=r["ep_len"][k].mean()))
        fe = pd.DataFrame(fe).groupby(["method", "eps"]).mean().reset_index(); fe["theory_11eps_over_4"] = 11 * fe.eps / 4
        fe.to_csv(os.path.join(TAB, "falls_per_episode_vs_theory.csv"), index=False)
    # ---------- Fig 6: online learning curves at the smallest and largest epsilon ----------
    if want("fig6"):
        fig, ax = plt.subplots(2, 1, figsize=(3.5, 3.5), sharex=True)
        for j, ee6 in enumerate([min(eps_l), max(eps_l)]):
            for m in methods:
                sel = [r for r in runs if r["method"] == m and r["eps"] == ee6]
                mat = np.array([curve_on_grid(r, B, step, "online") for r in sel]); mu, lo, hi = mean_ci(mat, cfg["curve_bootstrap_resamples"])
                ax[j].plot(xs, mu, color=COL[m], label=NAME[m], lw=1.1); ax[j].fill_between(xs, lo, hi, color=COL[m], alpha=0.2, lw=0)
            ax[j].set_ylabel("Online return / episode"); ax[j].set_title(f"({'ab'[j]}) $\\epsilon$={ee6}", fontsize=8)
            ax[j].set_ylim((-60, 0) if j == 0 else (-400, 0))
        ax[1].set_xlabel("Environment steps"); ax[0].legend(frameon=False, loc="lower right")
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig6_online_curves_extreme_eps.pdf")); plt.close(fig)
    print("analysis complete ->", FIG, TAB)

if __name__ == "__main__":
    main()

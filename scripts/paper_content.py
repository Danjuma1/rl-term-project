"""Paper text. Numbers in tables are read from tables/*.csv; narrative numbers quote those tables."""
import os, json, re
import pandas as pd
from common import ROOT

TITLE = "Safety versus Optimality in Tabular TD Control: Q-learning, SARSA and Expected SARSA on CliffWalking under Varying Exploration"
AUTHOR = "AKOREDE, Habeebullah Adewole (P25EGCP8046) — COEN874 Reinforcement Learning, Term Project 2026"
REPO = "<a href=\"https://github.com/Danjuma1/rl-term-project\" color=\"#1a4f9c\">https://github.com/Danjuma1/rl-term-project</a>"

ABSTRACT = ("Tabular temporal-difference (TD) control methods differ only in their bootstrap target, yet this single choice changes "
 "both what is learned and how safely it is learned. We compare Q-learning, SARSA and Expected SARSA on the Gymnasium CliffWalking-v0 task, "
 "with the constant exploration rate ε as the controlled factor (five levels, 0.01–0.30). All methods share a 50,000-step budget, "
 "an identical step-size grid tuned on disjoint seeds, and 30 evaluation seeds per configuration, with greedy evaluation on a separate environment instance and a dynamic-programming optimum (−13) as reference. "
 "Q-learning's greedy policy was optimal in 30/30 seeds at every ε, but its online return per step was 0.18–4.6 lower than that of the two on-policy methods (Cliff's δ = −1.0, Holm-adjusted p &lt; 0.001 at every ε), "
 "with up to 52 cliff falls per 1,000 steps at ε = 0.3 versus 5.8–7.0. Expected SARSA outperformed SARSA online at every ε (δ from −0.44 to −1.0) and reached a safe goal-reaching greedy policy in 100% of seeds, "
 "whereas SARSA's greedy policy failed to reach the goal in up to 20% of seeds. The results reproduce the classical safety–optimality trade-off quantitatively and show that its magnitude grows with ε.")

KEYWORDS = "reinforcement learning, temporal-difference control, exploration, CliffWalking, statistical evaluation"

# (key, IEEE reference text, link). All entries were checked against the publisher / DOI record (Crossref), jmlr.org,
# proceedings.neurips.cc, arXiv or the institutional page on 27 Nov 2026. Numbering follows order of first citation (IEEE).
REFS = [
 ("sutton2018", 'R. S. Sutton and A. G. Barto, <i>Reinforcement Learning: An Introduction</i>, 2nd ed. Cambridge, MA, USA: MIT Press, 2018.', "http://incompleteideas.net/book/the-book-2nd.html"),
 ("watkins1992", 'C. J. C. H. Watkins and P. Dayan, “Q-learning,” <i>Mach. Learn.</i>, vol. 8, no. 3–4, pp. 279–292, 1992.', "https://doi.org/10.1007/BF00992698"),
 ("rummery1994", 'G. A. Rummery and M. Niranjan, “On-line Q-learning using connectionist systems,” Cambridge Univ. Eng. Dept., Cambridge, U.K., Tech. Rep. CUED/F-INFENG/TR 166, Sep. 1994.', "https://mi.eng.cam.ac.uk/reports/abstracts/rummery_tr166.html"),
 ("vanseijen2009", 'H. van Seijen, H. van Hasselt, S. Whiteson, and M. Wiering, “A theoretical and empirical analysis of Expected Sarsa,” in <i>Proc. IEEE Symp. Adaptive Dyn. Program. Reinforcement Learn. (ADPRL)</i>, 2009, pp. 177–184.', "https://doi.org/10.1109/ADPRL.2009.4927542"),
 ("singh2000", 'S. Singh, T. Jaakkola, M. L. Littman, and C. Szepesvári, “Convergence results for single-step on-policy reinforcement-learning algorithms,” <i>Mach. Learn.</i>, vol. 38, no. 3, pp. 287–308, 2000.', "https://doi.org/10.1023/A:1007678930559"),
 ("towers2025", 'M. Towers <i>et al.</i>, “Gymnasium: A standard interface for reinforcement learning environments,” in <i>Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)</i>, vol. 38, 2025, pp. 163114–163129.', "https://doi.org/10.52202/085713-4916"),
 ("henderson2018", 'P. Henderson, R. Islam, P. Bachman, J. Pineau, D. Precup, and D. Meger, “Deep reinforcement learning that matters,” in <i>Proc. AAAI Conf. Artif. Intell.</i>, vol. 32, no. 1, 2018, pp. 3207–3214.', "https://doi.org/10.1609/aaai.v32i1.11694"),
 ("colas2018", 'C. Colas, O. Sigaud, and P.-Y. Oudeyer, “How many random seeds? Statistical power analysis in deep reinforcement learning experiments,” 2018, arXiv:1806.08295.', "https://arxiv.org/abs/1806.08295"),
 ("agarwal2021", 'R. Agarwal, M. Schwarzer, P. S. Castro, A. Courville, and M. G. Bellemare, “Deep reinforcement learning at the edge of the statistical precipice,” in <i>Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)</i>, vol. 34, 2021, pp. 29304–29320.', "https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html"),
 ("patterson2024", 'A. Patterson, S. Neumann, M. White, and A. White, “Empirical design in reinforcement learning,” <i>J. Mach. Learn. Res.</i>, vol. 25, no. 318, pp. 1–63, 2024.', "https://jmlr.org/papers/v25/23-0183.html"),
 ("sutton1988", 'R. S. Sutton, “Learning to predict by the methods of temporal differences,” <i>Mach. Learn.</i>, vol. 3, no. 1, pp. 9–44, 1988.', "https://doi.org/10.1007/BF00115009"),
 ("vanhasselt2010", 'H. van Hasselt, “Double Q-learning,” in <i>Proc. Adv. Neural Inf. Process. Syst. (NIPS)</i>, vol. 23, 2010, pp. 2613–2621.', "https://papers.nips.cc/paper_files/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html"),
 ("bellman1957", 'R. Bellman, <i>Dynamic Programming</i>. Princeton, NJ, USA: Princeton Univ. Press, 1957.', "https://press.princeton.edu/books/paperback/9780691146683/dynamic-programming"),
 ("efron1979", 'B. Efron, “Bootstrap methods: Another look at the jackknife,” <i>Ann. Statist.</i>, vol. 7, no. 1, pp. 1–26, 1979.', "https://doi.org/10.1214/aos/1176344552"),
 ("mann1947", 'H. B. Mann and D. R. Whitney, “On a test of whether one of two random variables is stochastically larger than the other,” <i>Ann. Math. Statist.</i>, vol. 18, no. 1, pp. 50–60, 1947.', "https://doi.org/10.1214/aoms/1177730491"),
 ("kruskal1952", 'W. H. Kruskal and W. A. Wallis, “Use of ranks in one-criterion variance analysis,” <i>J. Amer. Statist. Assoc.</i>, vol. 47, no. 260, pp. 583–621, 1952.', "https://doi.org/10.1080/01621459.1952.10483441"),
 ("holm1979", 'S. Holm, “A simple sequentially rejective multiple test procedure,” <i>Scand. J. Statist.</i>, vol. 6, no. 2, pp. 65–70, 1979.', "https://www.jstor.org/stable/4615733"),
 ("cliff1993", 'N. Cliff, “Dominance statistics: Ordinal analyses to answer ordinal questions,” <i>Psychol. Bull.</i>, vol. 114, no. 3, pp. 494–509, 1993.', "https://doi.org/10.1037/0033-2909.114.3.494"),
 ("harris2020", 'C. R. Harris <i>et al.</i>, “Array programming with NumPy,” <i>Nature</i>, vol. 585, no. 7825, pp. 357–362, 2020.', "https://doi.org/10.1038/s41586-020-2649-2"),
 ("virtanen2020", 'P. Virtanen <i>et al.</i>, “SciPy 1.0: Fundamental algorithms for scientific computing in Python,” <i>Nat. Methods</i>, vol. 17, no. 3, pp. 261–272, 2020.', "https://doi.org/10.1038/s41592-019-0686-2"),
 ("garcia2015", 'J. García and F. Fernández, “A comprehensive survey on safe reinforcement learning,” <i>J. Mach. Learn. Res.</i>, vol. 16, no. 42, pp. 1437–1480, 2015.', "https://jmlr.org/papers/v16/garcia15a.html"),
 ("deasis2018", 'K. De Asis, J. F. Hernandez-Garcia, G. Z. Holland, and R. S. Sutton, “Multi-step reinforcement learning: A unifying algorithm,” in <i>Proc. AAAI Conf. Artif. Intell.</i>, vol. 32, no. 1, 2018, pp. 2902–2909.', "https://doi.org/10.1609/aaai.v32i1.11631"),
 ("wang2013", 'Y.-H. Wang, T.-H. S. Li, and C.-J. Lin, “Backward Q-learning: The combination of Sarsa algorithm and Q-learning,” <i>Eng. Appl. Artif. Intell.</i>, vol. 26, no. 9, pp. 2184–2193, 2013.', "https://doi.org/10.1016/j.engappai.2013.06.016"),
 ("zhong2024", 'L. Zhong, “Comparison of Q-learning and SARSA reinforcement learning models on cliff walking problem,” in <i>Proc. Int. Conf. Data Sci., Adv. Algorithm Intell. Comput. (DAI 2023)</i>, Adv. Intell. Syst. Res. Paris, France: Atlantis Press, 2024, pp. 207–213.', "https://doi.org/10.2991/978-94-6463-370-2_23"),
 ("mihatsch2002", 'O. Mihatsch and R. Neuneier, “Risk-sensitive reinforcement learning,” <i>Mach. Learn.</i>, vol. 49, no. 2–3, pp. 267–290, 2002.', "https://doi.org/10.1023/A:1017940631555"),
 ("tokic2010", 'M. Tokic, “Adaptive ε-greedy exploration in reinforcement learning based on value differences,” in <i>KI 2010: Advances in Artificial Intelligence</i> (Lecture Notes in Computer Science, vol. 6359). Berlin, Germany: Springer, 2010, pp. 203–210.', "https://doi.org/10.1007/978-3-642-16111-7_23"),
]
REF = {k: (t, u) for k, t, u in REFS}
ORDER = []   # citation keys in order of first appearance; filled by resolve_citations()
CITE = re.compile(r"\[\[([a-z0-9,]+)(?:\|([^\]]+))?\]\]")

def _fmt(nums, note=None):
    nums = sorted(set(nums))
    if note: return f"[{nums[0]}, {note}]"
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1: j += 1
        out.append(f"[{nums[i]}]–[{nums[j]}]" if j - i >= 2 else ", ".join(f"[{n}]" for n in nums[i:j + 1]))
        i = j + 1
    return ", ".join(out)

def resolve_citations(B):
    """Replace [[key1,key2|note]] markers by IEEE numbers assigned in order of first citation."""
    ORDER.clear()
    def sub(m):
        keys = m.group(1).split(",")
        for k in keys:
            if k not in REF: raise KeyError(f"unknown citation key {k}")
            if k not in ORDER: ORDER.append(k)
        return _fmt([ORDER.index(k) + 1 for k in keys], m.group(2))
    for b in B:
        for f in ("x", "cap"):
            if f in b: b[f] = CITE.sub(sub, b[f])
        if "rows" in b: b["rows"] = [[CITE.sub(sub, str(c)) for c in r] for r in b["rows"]]
    missing = [k for k, _, _ in REFS if k not in ORDER]
    if missing: raise ValueError(f"references never cited: {missing}")
    return B

def ordered_refs():
    return [REF[k] for k in ORDER]

def load():
    T = os.path.join(ROOT, "tables"); F = os.path.join(ROOT, "figures")
    res = pd.read_csv(os.path.join(T, "main_results.csv")); st = pd.read_csv(os.path.join(T, "stat_tests.csv"))
    return res, st, T, F

def half(ci, mean):
    lo, hi = [float(v) for v in ci.strip("[]").split(",")]
    return (hi - lo) / 2

def fp(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"

def blocks():
    res, st, T, F = load()
    B = []
    H = lambda t: B.append(dict(t="h1", x=t)); P = lambda t: B.append(dict(t="p", x=t)); S = lambda t: B.append(dict(t="h2", x=t))
    # ------------------------------------------------ 1 Introduction
    H("I. Introduction")
    P("Exploration is unavoidable in reinforcement learning (RL), but its cost depends on what the learner believes about its own exploratory behaviour. "
      "Q-learning [[watkins1992]] bootstraps from the greedy action value and therefore estimates the optimal action-value function regardless of the behaviour policy, whereas SARSA [[rummery1994]] bootstraps from the action actually taken and estimates the value of the exploring policy itself. "
      "Expected SARSA [[vanseijen2009]] replaces the sampled next action by its expectation under the behaviour policy. In tasks where exploratory mistakes are costly, the classical Cliff Walking example [[sutton2018|Ex. 6.6]] shows that Q-learning follows the risky optimal path and is repeatedly penalised during training, while SARSA learns a safer path.")
    P("This claim is usually shown with a single curve at one exploration rate. We instead ask: <b>how does Q-learning compare with SARSA and Expected SARSA in terms of online return, greedy-policy optimality and cliff-fall frequency on CliffWalking-v0 when the exploration rate ε varies?</b> "
      "We state three falsifiable hypotheses. <b>H1:</b> for every ε, Q-learning has a lower online return per step than both SARSA and Expected SARSA (H0: no difference). "
      "<b>H2:</b> Q-learning's final greedy policy has a smaller optimality gap than SARSA's and Expected SARSA's for every ε (H0: equal gap). "
      "<b>H3:</b> Expected SARSA has a higher online return than SARSA for every ε, because it removes the variance of sampling the next action [[vanseijen2009]] (H0: no difference).")
    P("The remainder of the paper is organised as follows: Section II reviews the algorithms and prior comparisons, Section III defines the MDP and methods, Section IV the experimental protocol, Section V the results, and Sections VI–VII discuss and conclude. "
      "The study is deliberately tabular: with 48 states the optimum is known exactly from DP, so every deviation from optimality is attributable to the learning rule and exploration, not to approximation error.")
    P("<b>Contributions.</b> (i) A controlled, equal-budget comparison with per-cell step-size tuning on seeds disjoint from the 30 reporting seeds. "
      "(ii) A quantitative characterisation of how the safety gap scales with ε, including cliff-fall rates and a dynamic-programming (DP) optimality gap. "
      "(iii) Evidence that SARSA's <i>greedy</i> policy can be unreliable even when its online behaviour is good, which online curves alone hide. "
      "(iv) A fully scripted, seeded and tested codebase that regenerates every figure and table.")
    P("Formally, let μ<sub>A</sub>(ε) denote the expected per-seed online return per step of algorithm A at exploration rate ε. H1: H<sub>0</sub>: μ<sub>Q</sub>(ε) = μ<sub>S</sub>(ε) = μ<sub>E</sub>(ε) against H<sub>1</sub>: μ<sub>Q</sub>(ε) &lt; min(μ<sub>S</sub>(ε), μ<sub>E</sub>(ε)). "
      "H2: the same structure for the optimality gap, with H<sub>1</sub>: gap<sub>Q</sub> &lt; gap<sub>S</sub> and gap<sub>Q</sub> &lt; gap<sub>E</sub>. H3: H<sub>0</sub>: μ<sub>E</sub>(ε) = μ<sub>S</sub>(ε) against H<sub>1</sub>: μ<sub>E</sub>(ε) &gt; μ<sub>S</sub>(ε). "
      "For each hypothesis, H<sub>0</sub> is rejected (and H<sub>1</sub> supported) only if the predicted difference holds at every ε with Holm-adjusted p &lt; 0.05; two-sided tests are used, and the sign of the effect size is checked against the predicted direction.")
    P("<b>Objectives.</b> (O1) Measure the training-time cost of exploration (online return, cliff falls) for each method as ε varies. "
      "(O2) Measure the quality of the learned greedy policy against the DP optimum. "
      "(O3) Test H1–H3 with equal budgets, equal tuning effort, 30 seeds per configuration and corrected statistical tests, and relate the results to what each update rule estimates.")
    # ------------------------------------------------ 2 Related work
    H("II. Related Work")
    P("<b>Algorithms and theory.</b> Temporal-difference learning was formalised by Sutton [[sutton1988]]; Q-learning converges to the optimal action values under standard stochastic-approximation conditions [[watkins1992]], and SARSA converges to the optimal policy only if exploration vanishes in the limit (GLIE), otherwise to the value of the exploring policy [[singh2000]]. "
      "Expected SARSA, a special case of a general family, has the same expected update as SARSA with lower variance and can be run off-policy [[vanseijen2009]]. Double Q-learning [[vanhasselt2010]] addresses maximisation bias, a different failure of the max operator, and is not studied here.")
    P("<b>Prior comparative studies.</b> (a) The Cliff Walking example [[sutton2018|Ex. 6.6]] contrasts Q-learning and SARSA at a single ε = 0.1 and step size, showing lower online return for Q-learning but the optimal greedy path for it. "
      "(b) van Seijen <i>et al.</i> [[vanseijen2009]] analyse Expected SARSA theoretically and compare it empirically with SARSA and Q-learning over a range of step sizes, including on a cliff-walking task, reporting that it performs at least as well as SARSA. "
      "(c) Wang <i>et al.</i> [[wang2013]] compare Q-learning and SARSA with a hybrid “backward Q-learning” on cliff walking, mountain car and cart-pole, and (d) Zhong [[zhong2024]] compares Q-learning and SARSA directly on the cliff-walking problem. "
      "(e) De Asis <i>et al.</i> [[deasis2018]] unify SARSA, Expected SARSA and Tree-backup in the Q(σ) algorithm, treating the degree of sampling in the target as a tunable parameter. "
      "More broadly, methodology studies show that RL conclusions are fragile to seeds and tuning [[henderson2018]], that the number of seeds must be justified by power analysis [[colas2018]], that interval estimates and aggregate statistics are preferable to point estimates [[agarwal2021]], and that experiments should be designed so that algorithm differences are separable from hyper-parameter effects [[patterson2024]].")
    P("<b>Safety and exploration.</b> In the taxonomy of García and Fernández [[garcia2015]], learning a policy that avoids hazards <i>during</i> training is a safe-exploration problem, distinct from optimising the expected return of the final policy; risk-sensitive TD methods change the update itself, e.g. by weighting positive and negative TD errors asymmetrically [[mihatsch2002]]. "
      "On-policy targets give a simple form of this effect without any explicit risk criterion. The exploration rate is usually fixed by hand, although adaptive schedules exist [[tokic2010]]; how strongly the on-/off-policy contrast depends on that choice is rarely measured.")
    P("<b>Critical assessment.</b> These studies agree on the qualitative picture but differ in what they hold fixed. The textbook example [[sutton2018]] is an illustration at one ε and one step size, without variability estimates or tests; the Expected SARSA analysis [[vanseijen2009]] varies α but evaluates online performance, which conflates learning speed with the safety of the behaviour; "
      "the direct Q-learning/SARSA comparisons [[wang2013,zhong2024]] fix the exploration rate and do not relate the learned greedy policy to a known optimum; and convergence theory [[singh2000]] is asymptotic, whereas practitioners operate at a finite budget with constant ε. "
      "Methodological work [[henderson2018,colas2018,agarwal2021,patterson2024]] further warns that conclusions drawn from few seeds or untuned baselines can reverse, which motivates the equal-effort tuning and the seed counts used here. What is missing is a joint treatment of exploration level, tuning and statistical inference for these three closely related targets.")
    P("<b>Gap.</b> The classical comparisons fix ε, tune step sizes loosely or not at all, report mean curves without inference, and rarely separate <i>online</i> performance from the quality of the learned <i>greedy</i> policy or relate both to a DP optimum. "
      "We address this with a swept exploration factor, equal-effort tuning in every cell, 30 seeds, bootstrap confidence intervals, Holm-corrected non-parametric tests with effect sizes, and DP reference values.")
    # ------------------------------------------------ 3 Methods
    H("III. Methods")
    S("A. MDP")
    P("CliffWalking-v0 (Gymnasium 1.1.1 [[towers2025]]) is a finite episodic MDP (Table I). The agent moves on a 4×12 grid from the start cell (row 3, column 0) to the goal (row 3, column 11); "
      "stepping into any of the 10 cliff cells yields reward −100 and returns the agent to the start without terminating the episode. Every other step yields −1. Transitions are deterministic, γ = 1, "
      "and, because the registered environment has no time limit, we impose a 200-step truncation (treated as truncation: the TD target still bootstraps). Value iteration [[bellman1957]] gives V*(start) = −13, "
      "attained by walking along the cliff edge; the safest path (through the top row) has return −17.")
    S("B. Algorithms")
    P("All agents keep a table Q(s, a) initialised to 0 and use the same ε-greedy behaviour policy π<sub>ε</sub> with random tie-breaking, and the same update Q(s, a) ← Q(s, a) + α [y − Q(s, a)] with target y = r (terminal) or r + γ·u(s′): "
      "u<sub>Q</sub> = max<sub>a′</sub> Q(s′, a′); u<sub>SARSA</sub> = Q(s′, a′) with a′ ~ π<sub>ε</sub>; u<sub>ES</sub> = Σ<sub>a′</sub> π<sub>ε</sub>(a′|s′) Q(s′, a′). "
      "The three methods therefore share code, budget and exploration, and differ only in u. The exploration rate ε is constant (no decay) so that its effect is isolated.")
    P("<b>Expected behaviour.</b> With ε-greedy exploration along the cliff edge, each of the ≈11 edge states has probability ε/4 of selecting “down”, so the optimal path is completed without a fall with probability ≈ (1 − ε/4)<super>11</super> (≈ 0.76 at ε = 0.1). "
      "Q-learning's target ignores this risk and keeps the edge path; SARSA and Expected SARSA internalise it and prefer a longer, safer route as ε grows.")
    S("C. What each method estimates")
    P("Writing π<sub>ε</sub> for the ε-greedy policy with respect to the current table, Q-learning's fixed point satisfies Q*(s,a) = E[r + γ max<sub>a′</sub> Q*(s′,a′)], the Bellman optimality equation [[bellman1957]], so greedy actions are optimal irrespective of ε. "
      "SARSA and Expected SARSA (with π ≡ π<sub>ε</sub>) have the fixed point Q<super>π</super>(s,a) = E[r + γ Σ<sub>a′</sub> π<sub>ε</sub>(a′|s′) Q<super>π</super>(s′,a′)], the value of acting ε-greedily forever [[singh2000]]. "
      "SARSA's sampled target has additional variance from drawing a′; Expected SARSA's expectation removes it at a cost of |A| operations per update [[vanseijen2009]]. Because Q<super>π</super> charges the 100-point penalty to edge states in proportion to ε, "
      "the greedy policy with respect to it moves away from the cliff as ε increases (return −15 for small ε, −17 for large ε in our runs), while the greedy policy for Q* never does.")
    B.append(dict(t="alg"))
    B.append(dict(t="table", cap="TABLE I. Environment and MDP specification.", wide=False, fs=6.6,
        head=["Item", "Specification"],
        rows=[["Environment ID", "CliffWalking-v0, Gymnasium 1.1.1"], ["States S", "48 (4×12 grid); start 36, goal 47"], ["Actions A", "up, right, down, left (4)"],
              ["Transition P", "Deterministic; cliff → start"], ["Reward R", "−1 per step; −100 on cliff cell"], ["Discount γ", "1.0 (episodic)"],
              ["Termination", "Goal reached; truncation at 200 steps"], ["Optimal V*(start)", "−13 (DP); safe path −17; random ≈ −2109/ep"]],
        cw=[0.28, 0.72]))
    # ------------------------------------------------ 4 Setup
    H("IV. Experimental Setup")
    P("<b>Variables.</b> Independent: algorithm (3 levels) and the exploration rate ε (5 levels: 0.01, 0.05, 0.1, 0.2, 0.3). Dependent: the metrics below. Controlled: environment, budget, γ, Q-initialisation, evaluation protocol, seeds, tuning effort.")
    P("<b>Budget, seeds and tuning.</b> Every run uses exactly 50,000 environment steps. Final results use seeds 0–29 (30 per method–ε cell; &gt; 10 required for tabular tasks). "
      "For each (method, ε) the step size α was chosen from the same grid {0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0} using five tuning seeds (1000–1004) disjoint from the reporting seeds, "
      "i.e. 8 × 5 = 40 equal-budget runs per cell and method. The tuning objective is the mean greedy-evaluation return over the run (Section VI discusses this choice). Table II lists the selected values.")
    P("<b>Design rationale.</b> The ε levels span near-greedy (0.01) to heavily exploratory (0.3) behaviour; the commonly used 0.1 lies in the middle. With 30 seeds per group a two-sided Mann–Whitney test has, in a normal approximation, power ≈ 0.85 (before Holm correction) to detect Cliff's δ = 0.45, "
      "i.e. P(X &gt; Y) = 0.725, so the experiment can resolve medium effects and the large effects we observe are far above this threshold. Seeds are never discarded and every episode of every run is stored (<font name='Courier'>results/raw/runs.pkl</font>).")
    P("<b>Evaluation.</b> Every 500 steps the greedy policy (exploration off) is run for one episode on a separate environment instance; the environment is deterministic, so one episode is exact. Every training episode is logged. "
      "Ties in the greedy evaluation policy are broken by lowest action index. Reference points are a uniform-random policy (≈ −10.6 reward per step, 30 seeds × 50 episodes) and the DP optimum.")
    P("<b>Metrics (one score per seed).</b> (1) Online return per step, i.e. total training reward divided by the budget (area under the online learning curve; includes cliff penalties). "
      "(2) Optimality gap V*(start) − G, where G is the mean greedy return over the last five evaluations (0 = optimal; failing to reach the goal gives −200). "
      "(3) Cliff falls per 1,000 training steps (risk). (4) Steps to the first greedy policy with return ≥ −17 (censored at budget+1). (5) CPU time per run (computational cost). "
      "We also report the fraction of seeds whose greedy policy reaches the goal and the final path type.")
    P("<b>Statistics.</b> Mean and 95% percentile-bootstrap confidence interval (10,000 resamples [[efron1979]]) over seeds. For each metric and ε, a Kruskal–Wallis test [[kruskal1952]] across the three methods, "
      "then pairwise two-sided Mann–Whitney U tests [[mann1947]] with Holm–Bonferroni correction [[holm1979]] across the 15 pairwise comparisons per metric. Effect sizes: Cliff's δ [[cliff1993]] and Cohen's d (undefined when a group has zero variance). "
      "All settings, including the 200-step limit, the 5-evaluation final window and the bootstrap size, are in <font name='Courier'>config/config.yaml</font>. Software: Python 3.9.6, NumPy 2.0.2 [[harris2020]], SciPy 1.13.1 [[virtanen2020]], Gymnasium 1.1.1 [[towers2025]]; no deep-learning libraries are needed for this tabular study.")
    P("<b>Implementation validation.</b> The code (Python package <font name='Courier'>cliffrl</font>) is covered by unit tests that check: the three bootstrap targets against hand-computed values (including terminal states), the Expected SARSA limits (ε = 0 gives the max, ε = 1 the mean), ε-greedy extremes, exact budget consumption and seed determinism, "
      "that value iteration returns V*(start) = −13, and that Q-learning learns the optimal greedy path. Agents are our own implementations (no library agents are used), and all random number generators (NumPy generator, environment reset seed) are seeded per run.")
    # hyperparameter table
    eps_l = sorted(res.eps.unique()); meths = ["Q-learning", "SARSA", "Expected SARSA"]
    rows = []
    for m in meths:
        rows.append([m] + [f"{res[(res.eps == e) & (res.method == m)].alpha.iloc[0]:g}" for e in eps_l])
    rows += [["Budget / eval", "50k steps", "every 500", "", "", ""], ["γ, Q<sub>0</sub>", "1.0", "0", "", "", ""], ["Seeds", "tune 5", "report 30", "", "", ""]]
    B.append(dict(t="table", cap="TABLE II. Tuned step size α per method and exploration rate ε; fixed settings.", wide=False, fs=6.6,
        head=["Method"] + [f"ε={e:g}" for e in eps_l], rows=rows, cw=[0.28, 0.144, 0.144, 0.144, 0.144, 0.144]))
    # ------------------------------------------------ 5 Results
    H("V. Results")
    P("<b>Learning curves.</b> Fig. 1 shows that all three methods reach a good greedy policy within ≈ 2–7k steps at ε = 0.1, but their online returns settle at very different levels: "
      "Q-learning ≈ −51 per episode versus ≈ −23 (SARSA) and ≈ −21 (Expected SARSA) over the last 20% of training. The greedy curve of Q-learning is stable at the optimum (−13), Expected SARSA is stable at −15, and SARSA oscillates between −17 and failing policies.")
    B.append(dict(t="fig", path="fig1_learning_curves", cap="Fig. 1. Learning curves at ε = 0.1 (mean ± 95% bootstrap CI over 30 seeds). (a) Online training return per episode; (b) greedy evaluation return. Dashed line: DP optimum."))
    # main results table
    rows = []
    for e in eps_l:
        for m in meths:
            x = res[(res.eps == e) & (res.method == m)].iloc[0]
            rows.append([f"{e:g}" if m == "Q-learning" else "", {"Q-learning": "Q", "SARSA": "SARSA", "Expected SARSA": "ESARSA"}[m],
                         f"{x.online_auc_mean:.2f}±{half(x.online_auc_ci, x.online_auc_mean):.2f}", f"{x.falls_per_1k_mean:.1f}±{half(x.falls_per_1k_ci, 0):.1f}",
                         f"{x.opt_gap_mean:.1f}", f"{x.frac_goal:.2f}", f"{x.steps_to_safe_mean / 1000:.1f}k", f"{x.cpu_s_mean:.2f}"])
    B.append(dict(t="table", cap="TABLE III. Main results (mean ± 95% CI half-width, n = 30 seeds). Online = return per step; falls per 1k steps; gap = optimality gap of greedy policy; goal = fraction of seeds whose greedy policy reaches the goal; steps to greedy return ≥ −17; CPU seconds per run.",
                  wide=False, fs=6.0, head=["ε", "Alg.", "Online", "Falls/1k", "Gap", "Goal", "Steps", "CPU"], rows=rows, cw=[0.07, 0.14, 0.2, 0.17, 0.1, 0.09, 0.11, 0.09]))
    q = lambda e, m, k: res[(res.eps == e) & (res.method == m)][k].iloc[0]
    P("<b>Online performance (H1, H3).</b> Q-learning's online return per step was lower than both on-policy methods at every ε (Table III; Cliff's δ = −1.0 for all ten comparisons, Holm-adjusted p &lt; 0.001; Table IV), "
      f"with the deficit growing from {abs(q(0.01,'Q-learning','online_auc_mean') - q(0.01,'SARSA','online_auc_mean')):.2f} per step at ε = 0.01 to {abs(q(0.3,'Q-learning','online_auc_mean') - q(0.3,'SARSA','online_auc_mean')):.2f} at ε = 0.3. "
      f"At ε = 0.3 Q-learning fell off the cliff {q(0.3,'Q-learning','falls_per_1k_mean'):.1f} times per 1,000 steps versus {q(0.3,'SARSA','falls_per_1k_mean'):.1f} (SARSA) and {q(0.3,'Expected SARSA','falls_per_1k_mean'):.1f} (Expected SARSA); its online return per step ({q(0.3,'Q-learning','online_auc_mean'):.2f}) approached the random policy's (−10.6) more than that of the others. "
      "Expected SARSA exceeded SARSA at every ε (Holm p &lt; 0.05; δ between −0.44 and −1.00; Cohen's d between −0.80 and −4.0), but the absolute difference was small at low ε (0.009 per step at ε = 0.01) and large only at ε ≥ 0.2.")
    # stats table (online)
    sub = st[st.metric == "online_auc"]; rows = []
    for e in eps_l:
        for pair, ab in [("Q-learning vs SARSA", "Q–S"), ("Q-learning vs Expected SARSA", "Q–E"), ("SARSA vs Expected SARSA", "S–E")]:
            x = sub[(sub.eps == e) & (sub.pair == pair)].iloc[0]
            rows.append([f"{e:g}" if ab == "Q–S" else "", ab, f"{x.mean_diff:.3f}", fp(x.p_holm), f"{x.cliffs_delta:.2f}", f"{x.cohens_d:.1f}"])
    B.append(dict(t="table", cap="TABLE IV. Statistical tests for online return per step (Mann–Whitney U, Holm-adjusted over 15 comparisons; Kruskal–Wallis p &lt; 0.001 for every ε). Q = Q-learning, S = SARSA, E = Expected SARSA. Full tables for all metrics in the appendix.",
                  wide=False, fs=6.4, head=["ε", "Pair", "Δ mean", "p (Holm)", "Cliff's δ", "Cohen's d"], rows=rows, cw=[0.1, 0.14, 0.2, 0.22, 0.17, 0.17]))
    B.append(dict(t="fig", path="fig2_final_distributions", cap="Fig. 2. Per-seed distributions at ε = 0.1 (30 seeds; dotted line: random policy). (a) Online return per step; (b) cliff falls per 1,000 steps."))
    P("<b>Greedy-policy quality (H2).</b> Q-learning's final greedy policy was exactly optimal (gap 0) in 30/30 seeds at every ε, so H2 holds against both methods (δ = −1.0, p &lt; 0.001 for all ε; Fig. 3b). "
      "Expected SARSA's greedy policy always reached the goal but took a safer, longer path (gap 2 at ε ≤ 0.1, gap 4 at ε ≥ 0.2); this is the correct greedy policy for its target, the value of the ε-greedy policy. "
      f"SARSA's gap was substantially larger and variable (mean {res[res.method=='SARSA'].opt_gap_mean.min():.1f}–{res[res.method=='SARSA'].opt_gap_mean.max():.1f} across ε) because its greedy policy failed to reach the goal in 0–20% of seeds ({q(0.01,'SARSA','frac_goal'):.2f}, {q(0.05,'SARSA','frac_goal'):.2f}, {q(0.1,'SARSA','frac_goal'):.2f}, {q(0.2,'SARSA','frac_goal'):.2f}, {q(0.3,'SARSA','frac_goal'):.2f} of seeds reached it at ε = 0.01, …, 0.3): states that are rarely visited keep optimistic zero values and the greedy policy can loop there. "
      "Q-learning and Expected SARSA reached a goal-reaching greedy policy in 100% of seeds.")
    P("<b>Check against first-order theory.</b> If the edge path is followed greedily, the expected number of cliff falls per episode is ≈ 11ε/4, because each of ≈11 edge states selects “down” with probability ε/4. "
      "Late in training (last 20% of steps) Q-learning averaged 0.030, 0.152, 0.341, 0.872 and 1.779 falls per episode at ε = 0.01, 0.05, 0.1, 0.2, 0.3, against predictions of 0.028, 0.138, 0.275, 0.55 and 0.83. "
      "The theory is accurate at small ε and underestimates at large ε, where a fall returns the agent to the start, lengthens the episode (13 to 33 steps) and exposes it to the edge again. SARSA and Expected SARSA fell 0.004–0.15 times per episode, an order of magnitude less, as predicted by their safer path.")
    B.append(dict(t="fig", path="fig3_epsilon_sensitivity", cap="Fig. 3. Sensitivity to the exploration rate ε (mean ± 95% CI, 30 seeds): (a) online return per step, (b) optimality gap of the greedy policy (symlog axis), (c) cliff falls per 1,000 steps, (d) fraction of seeds whose greedy policy reaches the goal."))
    P("<b>Final path types and robustness.</b> Final greedy paths fall into three classes (Fig. 5b). Q-learning always ended on the optimal edge path (return −13, 30/30 seeds at every ε). Expected SARSA ended on a path of return −15 for ε ≤ 0.1 (30/30) and on the safe path (−17) for ε ≥ 0.2 (30/30). "
      "SARSA reached the safe path in 60% (ε = 0.01), 87%, 87%, 100% and 77% (ε = 0.3) of seeds; the remaining seeds ended on other goal-reaching paths or, in the cases counted in Fig. 3d, on non-goal-reaching policies. "
      "In terms of reliability, the across-seed spread of the greedy return is zero for Q-learning and Expected SARSA at ε ≤ 0.1 and large for SARSA (Fig. 1b, Fig. 3b), so Expected SARSA is the only on-policy method whose learned policy is reproducible across seeds in this task.")
    P("<b>Speed and cost.</b> Steps to a greedy policy with return ≥ −17 were similar for Q-learning (1.6–2.0k) and Expected SARSA (1.7–2.1k) and 1.5–3.5× longer for SARSA (2.4–7.0k), whose tuned α was lower (0.2–0.7). "
      f"Expected SARSA used ≈ 1.5× the CPU time of the others (≈ {res[res.method=='Expected SARSA'].cpu_s_mean.mean():.1f} s versus {res[res.method!='Expected SARSA'].cpu_s_mean.min():.2f}–{res[res.method!='Expected SARSA'].cpu_s_mean.max():.2f} s per 50k steps) because it computes an expectation over four actions at every step.")
    P("<b>Behaviour.</b> Fig. 4 visualises state visitation and the median-Q greedy policy at ε = 0.1. Q-learning walks along the cliff edge (middle row) and has the highest visitation there; SARSA and Expected SARSA route through the upper rows. "
      "Fig. 6 shows that the online ranking is already present at ε = 0.01 but small, while at ε = 0.3 Q-learning's training return stays below −150 per episode whereas the on-policy methods stay near −40 to −50. "
      "Fig. 5a shows step-size sensitivity (tuning seeds, n = 5, descriptive only): Q-learning and Expected SARSA are flat or improving up to α = 1 in this deterministic task, whereas SARSA degrades sharply at α = 1; Fig. 5b shows the path types of the final greedy policies.")
    B.append(dict(t="fig", path="fig4_behaviour", cap="Fig. 4. Behaviour at ε = 0.1: training-visit frequency (shading) and median-Q greedy policy arrows (S = start, G = goal)."))
    B.append(dict(t="fig", path="fig6_online_curves_extreme_eps", cap="Fig. 6. Online training return per episode at the smallest (a) and largest (b) exploration rate (mean ± 95% CI, 30 seeds)."))
    B.append(dict(t="fig", path="fig5_alpha_and_path_type", cap="Fig. 5. (a) Step-size sensitivity (mean greedy return over training, tuning seeds, mean ± SD, n = 5; y-axis clipped). (b) Fraction of reporting seeds whose final greedy path was optimal (−13) or safe (−17)."))
    B.append(dict(t="table", cap="TABLE V. Summary of hypothesis tests (all comparisons Holm-adjusted; n = 30 seeds per cell).", wide=False, fs=6.4,
        head=["Hyp.", "Prediction", "Evidence", "Verdict"],
        rows=[["H1", "Online return: Q-learning < SARSA, Expected SARSA at every ε", "δ = −1.0, p<sub>Holm</sub> &lt; 0.001 in 10/10 comparisons; deficit 0.18 → 4.6 per step", "Supported"],
              ["H2", "Greedy gap: Q-learning smallest at every ε", "Gap 0 in 30/30 seeds at all ε; δ = −1.0, p<sub>Holm</sub> &lt; 0.001", "Supported"],
              ["H3", "Online return: Expected SARSA &gt; SARSA at every ε", "p<sub>Holm</sub> ≤ 0.004; δ −0.44 to −1.0; practical size small at ε ≤ 0.05", "Supported (large only at ε ≥ 0.2)"]],
        cw=[0.09, 0.3, 0.4, 0.21]))
    P("<b>Sensitivity to the step size.</b> On the tuning seeds (n = 5, descriptive only), the grid minimum α = 0.01 is too slow for every method within 50,000 steps (mean greedy return ≈ −200, i.e. goal not reached), performance improves monotonically up to α ≈ 0.4–0.7 for all three methods, "
      "and only SARSA degrades at α = 1 (Fig. 5a). Because the optimum for Q-learning and Expected SARSA lies at or near the upper end of the admissible range (α ≤ 1) and the task is deterministic, the tuned step sizes are not a source of unfairness towards these two methods; they are, however, an advantage that would shrink in stochastic environments.")
    # ------------------------------------------------ 6 Discussion
    H("VI. Discussion")
    P("<b>Hypotheses.</b> H1 is supported: Q-learning's online return was lower at all five ε with maximal effect size. H2 is supported: Q-learning's greedy policy was optimal in every seed. "
      "H3 is supported statistically at all five ε, but practically only for ε ≥ 0.2; at ε = 0.01 the 0.9% difference in return per step is of little practical importance even though d &gt; 1. "
      "Since each hypothesis is tested at several ε, we report the Holm-adjusted p-values; every H1 and H3 test remained significant.")
    P("<b>Interpretation.</b> The results follow from the bootstrap targets. Q-learning estimates Q*, so its greedy policy is optimal, but its behaviour policy is ε-greedy, so it executes the cliff-edge path with ≈ (1 − ε/4)<super>11</super> survival probability per episode, producing a falls rate that scales almost linearly with ε (Fig. 3c). "
      "SARSA and Expected SARSA estimate Q<super>π</super>, whose maximiser avoids the edge because the model of risk is built into the target. They are therefore “safe learners” but their greedy policies are suboptimal for the greedy objective (gap 2–4 for Expected SARSA). "
      "The trade-off is thus not an artefact of tuning but a property of what each method estimates; it would vanish only if ε decayed to zero [[singh2000]]. Expected SARSA's advantage over SARSA is consistent with variance reduction [[vanseijen2009]]: at α = 1 it can use a large step size, which sampled-target SARSA cannot (Fig. 5a), and it learned a safe greedy policy faster and more reliably.")
    P("<b>Relation to prior work.</b> The ordering Q-learning &lt; SARSA online but Q-learning optimal greedy reproduces the Cliff Walking example [[sutton2018]], and the advantage of Expected SARSA over SARSA agrees with the variance argument in [[vanseijen2009]]. "
      "Our additional findings are quantitative: the deficit scales approximately linearly in ε (Fig. 3a,c); the first-order fall model predicts the small-ε behaviour; and the on-policy methods' greedy policy is a <i>different</i> object from the optimal one (gap 2–4 for Expected SARSA), so “which method is better” depends on whether training-time cost or deployed-policy quality is the objective. "
      "That SARSA's greedy policy is sometimes not even goal-reaching is a caution against evaluating on-policy methods only with their exploratory behaviour, or only greedily on a single seed [[henderson2018,agarwal2021]].")
    P("<b>Practical trade-offs.</b> If online cost matters (e.g. a physical robot), Expected SARSA is preferable at modest extra compute; if only the final deployed greedy policy matters and exploration risk is free, Q-learning is optimal; plain SARSA offers no advantage over Expected SARSA here, and its greedy policy is the least reliable.")
    P("<b>Implications for evaluation protocols.</b> Two practical lessons follow. First, reporting only online return would rank SARSA and Expected SARSA above Q-learning, while reporting only greedy return would rank Q-learning first and SARSA last; the three-metric view (online return, greedy optimality gap, risk) is needed to describe the trade-off faithfully. "
      "Second, the tuning objective is itself an experimental factor (Section VI-limitations (iii)); equal tuning effort is necessary but not sufficient for a fair comparison, and the objective should be stated and, ideally, varied.")
    P("<b>Limitations and threats to validity.</b> (i) A single small deterministic environment: the large step sizes and reliable Expected SARSA behaviour need not carry over to stochastic or function-approximation settings. "
      "(ii) Q is initialised at 0, which is optimistic given negative rewards and drives exploration; it likely explains SARSA's rarely-visited-state loops. "
      "(iii) The tuning objective matters: in an exploratory, non-archived preliminary run that tuned α on <i>online</i> return, Q-learning selected α = 0.01 (the grid minimum), a near non-learning regime whose greedy policy never reached the goal, illustrating that tuning on a performance metric can reward not learning; we therefore tuned on greedy-evaluation return, which favours learning and may be less favourable to the online metric of the on-policy methods than an online-objective tuning would be. "
      "(iv) α for Q-learning and Expected SARSA was the grid maximum (α = 1) in most cells, so larger values were not possible in this task. "
      "(v) Tuning used 5 seeds, and greedy evaluation is a single deterministic episode. (vi) ε is held constant; decaying schedules, discount γ &lt; 1 and the slippery variant were not studied. "
      "(vii) CPU time was measured on a shared multi-process machine and is indicative only. Multiple-testing correction covers the 15 comparisons per metric, not all metrics jointly.")
    # ------------------------------------------------ 7 Conclusion
    H("VII. Conclusion")
    P("<b>Answer to the research question.</b> As the exploration rate ε grows from 0.01 to 0.3, Q-learning's online return per step falls from −1.23 to −6.17 while that of SARSA and Expected SARSA falls only from −1.05/−1.04 to −1.69/−1.58, "
      "yet Q-learning is the only method whose greedy policy is optimal in every seed. The comparison is therefore not a ranking but a trade-off whose price, measured in cliff falls and return, scales with ε.")
    P("On CliffWalking-v0 with 30 seeds per cell, Q-learning learns an optimal greedy policy but pays a training-time penalty that grows with ε (up to 52 cliff falls per 1,000 steps at ε = 0.3, versus 5.8–7.0 for the on-policy methods); "
      "Expected SARSA is consistently at least as good as SARSA online and yields a reliable safe greedy policy; SARSA's greedy policy is the least reliable. All three hypotheses were supported. "
      "Future work: decaying or adaptive ε [[tokic2010]], stochastic (slippery) variants with a second factor, tuning on alternative objectives, and extension to function approximation (DQN versus on-policy actor–critic).")
    B.append(dict(t="h1u", x="Reproducibility Statement"))
    P(f"Code, configuration, per-seed raw results, scripts regenerating all figures and tables, unit tests and a smoke test (<font name='Courier'>scripts/smoke_test.sh</font>) are available at {REPO}. All seeds (Python, NumPy, environment) are fixed; pinned versions are in <font name='Courier'>requirements.txt</font>.")
    B.append(dict(t="h1u", x="AI-Use Disclosure"))
    P("The author used Claude (Anthropic), an AI assistant, as a tool during this project: to help write and debug the Python code and experiment scripts, to produce figures and tables from the logged results, "
      "to help locate and check the references, and to help draft and edit the text of this paper. The author reviewed all of the code and made adjustments where necessary, ran the experiments, unit tests and smoke test, "
      "and reviewed the results and the report, checking that every number in the paper matches the generated tables. The AI was used to improve accuracy and speed and to obtain better results; "
      "the author takes full responsibility for the experimental design, the results and the conclusions presented here.")
    B.append(dict(t="refs"))
    # ------------------------------------------------ Appendix
    B.append(dict(t="h1u", x="Appendix A: Full Statistical Tests"))
    rows = []
    for _, x in st.iterrows():
        rows.append([{"online_auc": "online", "opt_gap": "gap", "falls_per_1k": "falls"}[x.metric], f"{x.eps:g}", {"Q-learning vs SARSA": "Q–S", "Q-learning vs Expected SARSA": "Q–E", "SARSA vs Expected SARSA": "S–E"}[x.pair],
                     f"{x.mean_diff:.3f}", fp(x.p_kw), fp(x.p_holm), f"{x.cliffs_delta:.2f}", "undef." if pd.isna(x.cohens_d) else f"{x.cohens_d:.2f}"])
    B.append(dict(t="table", cap="TABLE A1. All tests (Kruskal–Wallis p; Mann–Whitney U with Holm adjustment; undef. = zero variance in a group).", wide=False, fs=5.6,
                  head=["Metric", "ε", "Pair", "Δ mean", "p KW", "p Holm", "δ", "d"], rows=rows, cw=[0.12, 0.08, 0.1, 0.17, 0.13, 0.15, 0.12, 0.13]))
    return resolve_citations(B)

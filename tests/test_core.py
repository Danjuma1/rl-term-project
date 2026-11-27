import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cliffrl.agents import td_target, expected_value, eps_greedy
from cliffrl.dp import value_iteration
from cliffrl.runner import run, make_env
from cliffrl.stats import holm, cliffs_delta, bootstrap_ci, cohens_d

def test_targets():
    Q = np.zeros((3, 4)); Q[2] = [1.0, 3.0, 2.0, 0.0]
    assert td_target("qlearning", Q, -1, 2, 2, False, 0.2, 1.0) == -1 + 3.0
    assert td_target("sarsa", Q, -1, 2, 2, False, 0.2, 1.0) == -1 + 2.0
    ev = 0.8 * 3.0 + 0.2 / 4 * (1 + 3 + 2 + 0)
    assert abs(td_target("expected_sarsa", Q, -1, 2, 0, False, 0.2, 1.0) - (-1 + ev)) < 1e-12
    for m in ("qlearning", "sarsa", "expected_sarsa"):
        assert td_target(m, Q, -5, 2, 1, True, 0.2, 1.0) == -5   # terminal: no bootstrap

def test_expected_equals_max_when_eps0_and_mean_when_eps1():
    q = np.array([1.0, 3.0, 2.0, 0.0])
    assert expected_value(q, 0.0) == 3.0 and abs(expected_value(q, 1.0) - q.mean()) < 1e-12

def test_eps_greedy_extremes():
    rng = np.random.default_rng(0); q = np.array([0., 5., 1., 0.])
    assert all(eps_greedy(q, 0.0, rng) == 1 for _ in range(50))
    assert len({eps_greedy(q, 1.0, rng) for _ in range(200)}) == 4

def test_value_iteration_cliffwalking_optimum():
    V, Q = value_iteration(make_env("CliffWalking-v0"), 1.0)
    assert V[36] == -13.0   # shortest path along the cliff edge

def test_exact_budget_and_determinism():
    r1 = run("qlearning", 0.5, 0.1, 3, 2000, 500); r2 = run("qlearning", 0.5, 0.1, 3, 2000, 500)
    assert np.array_equal(r1["Q"], r2["Q"]) and len(r1["ev_step"]) == 4
    assert r1["ep_len"].sum() <= 2000 and r1["visits"].sum() == 2000

def test_learns_optimal_greedy_path():
    r = run("qlearning", 0.5, 0.1, 0, 30000, 1000)
    assert r["ev_return"][-1] == -13.0

def test_stats_helpers():
    p = holm([0.01, 0.04, 0.03]); assert np.allclose(p, [0.03, 0.06, 0.06])
    assert cliffs_delta([3, 4, 5], [0, 1, 2]) == 1.0
    lo, hi = bootstrap_ci(np.arange(100.0)); assert lo < 49.5 < hi
    assert cohens_d([1, 2, 3], [1, 2, 3]) == 0.0

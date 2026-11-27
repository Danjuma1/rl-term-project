"""Tabular TD control agents (Q-learning, SARSA, Expected SARSA) with epsilon-greedy behaviour.

All three share the same behaviour policy and differ only in the bootstrap target:
  Q-learning     : max_a' Q(s',a')                      (off-policy)
  SARSA          : Q(s',a'),  a' ~ eps-greedy            (on-policy, sampled)
  Expected SARSA : sum_a' pi(a'|s') Q(s',a')             (on-policy, expectation)
"""
import numpy as np

METHODS = ("qlearning", "sarsa", "expected_sarsa")


def greedy_action(q_row):
    """Argmax with deterministic lowest-index tie-breaking."""
    return int(np.argmax(q_row))


def eps_greedy(q_row, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(len(q_row)))
    # random tie-breaking among maximisers during exploitation (important with Q0 = 0)
    m = q_row.max()
    ties = np.flatnonzero(q_row == m)
    return int(ties[0]) if len(ties) == 1 else int(rng.choice(ties))


def expected_value(q_row, eps):
    """E_{a~eps-greedy}[Q(s,a)] with uniform tie-splitting among maximisers."""
    n = len(q_row)
    m = q_row.max()
    ties = q_row == m
    pi = np.full(n, eps / n)
    pi[ties] += (1.0 - eps) / ties.sum()
    return float(pi @ q_row)


def td_target(method, Q, r, s2, a2, terminal, eps, gamma):
    """Bootstrap target. `terminal` = true termination (truncation still bootstraps)."""
    if terminal:
        return r
    if method == "qlearning":
        return r + gamma * Q[s2].max()
    if method == "sarsa":
        return r + gamma * Q[s2, a2]
    if method == "expected_sarsa":
        return r + gamma * expected_value(Q[s2], eps)
    raise ValueError(method)

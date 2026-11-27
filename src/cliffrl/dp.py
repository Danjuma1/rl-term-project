"""Dynamic-programming reference (value iteration) on a Gymnasium toy-text environment."""
import numpy as np


def value_iteration(env, gamma=1.0, tol=1e-10, max_iter=10000):
    P = env.unwrapped.P
    nS, nA = env.unwrapped.nS, env.unwrapped.nA
    V = np.zeros(nS)
    for _ in range(max_iter):
        Q = np.zeros((nS, nA))
        for s in range(nS):
            for a in range(nA):
                for p, s2, r, done in P[s][a]:
                    Q[s, a] += p * (r + gamma * V[s2] * (not done))
        V2 = Q.max(1)
        if np.max(np.abs(V2 - V)) < tol:
            V = V2
            break
        V = V2
    return V, Q

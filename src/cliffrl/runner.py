"""Single-run training loop with fixed step budget, full episode logging and separate greedy evaluation."""
import random
import time
import numpy as np
import gymnasium as gym
from .agents import eps_greedy, greedy_action, td_target

CLIFF_REWARD = -100
MAX_EP_STEPS = 200  # default; overridden by config key `max_episode_steps`


def make_env(env_id, max_episode_steps=MAX_EP_STEPS):
    return gym.make(env_id, max_episode_steps=max_episode_steps)  # registry default has no time limit


def greedy_eval(env, Q, seed):
    """One greedy episode on a *separate* env instance (env is deterministic; ties -> lowest index)."""
    s, _ = env.reset(seed=seed)
    ret, steps, falls, done = 0.0, 0, 0, False
    while not done:
        s, r, term, trunc, _ = env.step(greedy_action(Q[s]))
        ret += r; steps += 1; falls += int(r == CLIFF_REWARD)
        done = term or trunc
    return ret, steps, falls, bool(term)


def run(method, alpha, eps, seed, budget, eval_every, gamma=1.0, env_id="CliffWalking-v0", max_episode_steps=MAX_EP_STEPS):
    """Train for exactly `budget` environment steps. Returns dict of per-episode and eval logs.
    Seeding: Python `random` and NumPy (global and the run's Generator) are seeded with `seed`; the training
    environment is reset with `seed` and the evaluation environment with `seed + 10**6`."""
    random.seed(seed); np.random.seed(seed)   # not used by the agents, seeded for completeness
    rng = np.random.default_rng(seed)
    env, eval_env = make_env(env_id, max_episode_steps), make_env(env_id, max_episode_steps)
    nS, nA = env.observation_space.n, env.action_space.n
    Q = np.zeros((nS, nA))
    visits = np.zeros(nS, dtype=np.int64)
    ep_ret, ep_len, ep_falls, ep_end = [], [], [], []
    ev_step, ev_ret, ev_term = [], [], []
    t0 = time.process_time()
    s, _ = env.reset(seed=seed)
    a = eps_greedy(Q[s], eps, rng)
    R = L = F = 0
    for t in range(1, budget + 1):
        s2, r, term, trunc, _ = env.step(a)
        visits[s2] += 1
        a2 = eps_greedy(Q[s2], eps, rng)   # drawn before update; used by SARSA, else next action
        Q[s, a] += alpha * (td_target(method, Q, r, s2, a2, term, eps, gamma) - Q[s, a])
        R += r; L += 1; F += int(r == CLIFF_REWARD)
        if term or trunc:
            ep_ret.append(R); ep_len.append(L); ep_falls.append(F); ep_end.append(t)
            R = L = F = 0
            s, _ = env.reset()
            a = eps_greedy(Q[s], eps, rng)
        else:
            s, a = s2, a2
        if t % eval_every == 0:
            er, _, _, et = greedy_eval(eval_env, Q, seed + 10**6)
            ev_step.append(t); ev_ret.append(er); ev_term.append(et)
    return dict(method=method, alpha=alpha, eps=eps, seed=seed,
                ep_return=np.array(ep_ret), ep_len=np.array(ep_len), ep_falls=np.array(ep_falls),
                ep_end=np.array(ep_end), ev_step=np.array(ev_step), ev_return=np.array(ev_ret),
                ev_term=np.array(ev_term), Q=Q, visits=visits, cpu_s=time.process_time() - t0)


def random_policy_return(seed, env_id="CliffWalking-v0", episodes=50, max_episode_steps=MAX_EP_STEPS):
    """Uniform-random reference policy: (mean episode return, mean reward per step)."""
    rng = np.random.default_rng(seed)
    env = make_env(env_id, max_episode_steps)
    tot, steps = 0.0, 0
    for i in range(episodes):
        s, _ = env.reset(seed=seed * 1000 + i)
        done = False
        while not done:
            s, r, term, trunc, _ = env.step(int(rng.integers(4)))
            tot += r; steps += 1; done = term or trunc
    return tot / episodes, tot / steps

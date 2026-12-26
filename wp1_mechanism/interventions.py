"""The scan's update with the two interventions of WP1 added.

Counterfactual updates give the action that was not chosen its own Q update with probability p.
A held patch must defect for a set number of rounds and learns from it as usual.
With p = 0 and no patch, the update and its random draws are those of
``learning_parameter_effects/scan.py``, bit for bit (tests/test_wp1_mechanism.py).
"""

from pathlib import Path
import sys

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "learning_parameter_effects"))
from scan import (  # noqa: E402
    COST, DELTA, EPSILON, R_MAX, R_MIN, THETA, init_neighbor, initial, seed_numba,
)

NONE = np.empty(0, dtype=np.int64)
# With n = 1, own cooperation adds r_max / 5 - 1 to a player's payoff whatever the others do.
GAIN = R_MAX / 5 - COST
REST_COOPERATION = 1 - EPSILON / 2
REST_PAYOFF = R_MAX * (0.2 + 0.8 * REST_COOPERATION) - COST


@njit
def level(n):
    """Index of the environmental state of n."""
    return int(n >= 1.0 / 3.0) + int(n >= 2.0 / 3.0)


@njit
def advance(q, action, state, env, neighbors, alpha, gamma, rounds,
            p=0.0, patch=NONE, counts=NONE):
    """Advance all fields in place and return the cooperation rate of every round.

    ``counts``, when given, gains each site's number of cooperative actions.
    Sites in ``patch`` defect throughout the call. Their random draws are still made, so a run
    with a patch and its control without one share the same exploration events.
    """
    size = len(action)
    threshold = 1.0 / (1.0 + THETA)
    keep = 1.0 - alpha
    share = np.empty(size, dtype=np.float64)
    rate = np.empty(size, dtype=np.float64)
    before = np.empty(size, dtype=np.float64)
    trace = np.empty(rounds, dtype=np.float64)

    for t in range(rounds):
        for i in range(size):
            if np.random.random() < EPSILON:
                action[i] = np.random.randint(0, 2)
            else:
                s = state[i]
                action[i] = int(q[i, s, 1] > q[i, s, 0])
        for i in patch:
            action[i] = 0

        for i in range(size):
            count = (action[i] + action[neighbors[i, 0]] + action[neighbors[i, 1]]
                     + action[neighbors[i, 2]] + action[neighbors[i, 3]])
            x = 0.2 * count
            before[i] = env[i]
            rate[i] = (R_MIN + (R_MAX - R_MIN) * env[i]) * COST
            share[i] = rate[i] * x
            env[i] = min(1.0, max(0.0, env[i] + DELTA * (x - threshold)))

        cooperators = 0
        for i in range(size):
            a, b, c, d = neighbors[i, 0], neighbors[i, 1], neighbors[i, 2], neighbors[i, 3]
            s, chosen = state[i], action[i]
            reward = 0.2 * (share[i] + share[a] + share[b] + share[c] + share[d]) - COST * chosen
            sn = level(env[i])
            best_next = max(q[i, sn, 0], q[i, sn, 1])
            if p > 0.0 and np.random.random() < p:
                # Payoff and next state had only player i acted differently this round.
                other = 1 - chosen
                change = other - chosen
                gross = 0.04 * (rate[i] + rate[a] + rate[b] + rate[c] + rate[d])
                other_reward = reward + change * (gross - COST)
                x = 0.2 * (action[i] + action[a] + action[b] + action[c] + action[d] + change)
                other_sn = level(min(1.0, max(0.0, before[i] + DELTA * (x - threshold))))
                other_next = max(q[i, other_sn, 0], q[i, other_sn, 1])
                q[i, s, other] = keep * q[i, s, other] + alpha * (other_reward + gamma * other_next)
            q[i, s, chosen] = keep * q[i, s, chosen] + alpha * (reward + gamma * best_next)
            state[i] = sn
            cooperators += chosen
            if len(counts):
                counts[i] += chosen
        trace[t] = cooperators / size
    return trace


@njit
def values(q, state):
    """Q_C and Q_D of every agent in its current state."""
    cooperate, defect = np.empty(len(state)), np.empty(len(state))
    for i in range(len(state)):
        cooperate[i], defect[i] = q[i, state[i], 1], q[i, state[i], 0]
    return cooperate, defect


def random_start(side, seed):
    """The scan's random start, with the random stream it uses from round 0."""
    neighbors = init_neighbor(side * side, side)
    fields = initial(neighbors, int(seed))
    seed_numba(int(seed) + 50_000)
    return fields, neighbors


def cooperative_start(side, seed, gamma):
    """Everyone cooperates with n = 1 and both Q values at rest, Q_C - Q_D = payoff gain."""
    fields, neighbors = random_start(side, seed)
    q, action, state, env = fields
    action[:], state[:], env[:] = 1, 2, 1.0
    q[:, :, 1] = REST_PAYOFF / (1.0 - gamma)
    q[:, :, 0] = q[:, :, 1] - GAIN
    return fields, neighbors


def window_of(alpha):
    """Averaging window in rounds, a fixed number of learning times 1 / alpha."""
    return round(25 / alpha)


def cooperation_map(fields, neighbors, alpha, gamma, rounds, p=0.0, patch=NONE):
    """Advance and return each site's cooperation rate over these rounds."""
    counts = np.zeros(len(neighbors), dtype=np.int64)
    advance(*fields, neighbors, alpha, gamma, rounds, p, patch, counts)
    side = round(len(neighbors) ** 0.5)
    return counts.reshape(side, side) / rounds


def plus_mean(field):
    """Mean over each site and its four neighbors, on the last two axes."""
    return (field + np.roll(field, 1, -1) + np.roll(field, -1, -1)
            + np.roll(field, 1, -2) + np.roll(field, -1, -2)) / 5

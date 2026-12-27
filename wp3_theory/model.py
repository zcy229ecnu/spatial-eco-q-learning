"""Reduced theory of the cooperation waves: two variables per site and no fitted parameter.

The environment is saturated (n = 1), so every agent has one state and two Q values. Scaled time is
tau = alpha t. The two variables of a site are the value level v = (1 - gamma) max(Q_C, Q_D), in
units of payoff, and the gap d = Q_C - Q_D. derivation.md derives the equations.

Four levels of description are implemented here:

* closed formulas for a homogeneous lattice,
* ``reduced``  the deterministic equations on a lattice (mean action instead of drawn actions),
* ``micro``    the original stochastic learning rule at n = 1, for comparison,
* ``frozen``   the fast alternation of actions at a fixed level v (the limit alpha -> 0),

and ``crossings``, the original rule linearized around full cooperation.
"""

import math
from pathlib import Path

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parent.parent
R_MAX, COST = 8.0, 1.0           # As in learning_parameter_effects/scan.py.
LINK = R_MAX / 25                # Payoff per unit of interaction weight.
PULL = 20 * LINK                 # Payoff received when all other agents cooperate (6.4).
EDGE = 5 * LINK - COST           # Payoff of cooperating minus that of defecting (0.6).


# ---------------------------------------------------------------- homogeneous lattice

def rest_level(epsilon):
    """Level v of the calm state, in which every agent prefers to cooperate."""
    return EDGE + PULL * (1 - epsilon / 2)


def sliding_cooperation(level):
    """Cooperation rate f while Q_C = Q_D slide down together. NaN once that is impossible.

    f (v - P_C) = (1 - f) (v - P_D) with P_C = EDGE + PULL f and P_D = PULL f.
    """
    level = np.asarray(level, dtype=np.float64)
    linear = PULL + 2 * level - EDGE
    root = linear ** 2 - 8 * PULL * level
    return np.where(root >= 0, (linear - np.sqrt(np.maximum(root, 0))) / (4 * PULL), np.nan)


def saddle_node():
    """Level at which the sliding state of a homogeneous lattice ceases to exist."""
    # (PULL - EDGE + 2 v)^2 = 8 PULL v
    base = PULL - EDGE
    return (2 * PULL - base + math.sqrt((2 * PULL - base) ** 2 - base ** 2)) / 2


def collapse_time(gamma, epsilon, end):
    """Scaled time for the level to slide from rest to ``end``."""
    level = np.linspace(end, rest_level(epsilon), 2001)
    f = sliding_cooperation(level)
    return float(np.trapezoid(1 / ((1 - gamma) * f * (level - EDGE - PULL * f)), level))


def gap_after_recovery(s, gamma, epsilon, start):
    """Mean gap d a scaled time s after recovery from v = ``start``, d = 0. Solves

    u' = -(1 - gamma)(1 - epsilon/2) u,   d' = (1 - epsilon) u + (epsilon/2)(EDGE - d),
    where u is the distance of v from its rest level.
    """
    value_rate, stale_rate = (1 - gamma) * (1 - epsilon / 2), epsilon / 2
    growth = (1 - epsilon) * (rest_level(epsilon) - start) / (stale_rate - value_rate)
    return EDGE * (1 - np.exp(-stale_rate * s)) + growth * (
        np.exp(-value_rate * s) - np.exp(-stale_rate * s))


# ---------------------------------------------------------------- lattice kernels

@njit(nogil=True)
def received(action, rows, cols, five, out):
    """out = payoff each site receives from the cooperation of the other agents."""
    for r in range(rows):
        up, down = ((r - 1) % rows) * cols, ((r + 1) % rows) * cols
        here = r * cols
        for c in range(cols):
            left = c - 1 if c else cols - 1
            right = c + 1 if c + 1 < cols else 0
            five[here + c] = (action[here + c] + action[here + left] + action[here + right]
                              + action[up + c] + action[down + c])
    for r in range(rows):
        up, down = ((r - 1) % rows) * cols, ((r + 1) % rows) * cols
        here = r * cols
        for c in range(cols):
            left = c - 1 if c else cols - 1
            right = c + 1 if c + 1 < cols else 0
            out[here + c] = LINK * (five[here + c] + five[here + left] + five[here + right]
                                    + five[up + c] + five[down + c] - 5 * action[here + c])


@njit(nogil=True)
def reduced(value_c, gap, mean, rows, cols, gamma, epsilon, recovery, dt, frames, block, held, hold):
    """Integrate the reduced equations in place. Returns the mean action in ``frames`` blocks.

    value_c is Q_C, gap is d, mean is the mean action. The action is an implicit unknown: it is
    1 - epsilon/2 or epsilon/2 if the gap keeps its sign, and otherwise the value that holds the
    gap at zero. This is the sharp limit of a threshold rule and needs no smoothing width.

    ``recovery``: sites that slide below this level return to cooperation. 0 leaves only the
    recovery contained in the deterministic equations. Sites with held = True defect for the first
    ``hold`` steps.
    """
    size = rows * cols
    low, high = epsilon / 2, 1 - epsilon / 2
    five, pull = np.empty(size), np.empty(size)
    record = np.zeros((frames, size), dtype=np.float32)
    step = 0
    for frame in range(frames):
        total = np.zeros(size)
        for _ in range(block):
            received(mean, rows, cols, five, pull)
            for i in range(size):
                q_c = value_c[i]
                q_d = q_c - gap[i]
                best = q_c if gap[i] > 0 else q_d
                to_c = pull[i] + EDGE + gamma * best - q_c
                to_d = pull[i] + gamma * best - q_d
                if_c = gap[i] + dt * (high * to_c - low * to_d)
                if_d = gap[i] + dt * (low * to_c - high * to_d)
                if step < hold and held[i]:
                    action, new = 0.0, gap[i] - dt * to_d
                elif if_c > 0:
                    action, new = high, if_c
                elif if_d < 0:
                    action, new = low, if_d
                elif best * (1 - gamma) < recovery:
                    action, new = high, 0.0
                else:
                    action, new = (to_d - gap[i] / dt) / (to_c + to_d), 0.0
                value_c[i] = q_c + dt * action * to_c
                gap[i] = new
                mean[i] = action
                total[i] += action
            step += 1
        for i in range(size):
            record[frame, i] = total[i] / block
    return record


@njit(nogil=True)
def seed_numba(seed):
    np.random.seed(seed)


@njit(nogil=True)
def micro(q_c, q_d, rows, cols, alpha, gamma, epsilon, frames, block):
    """The original learning rule at n = 1, with the random draws in the order of scan.py.

    Returns per frame and column the cooperation rate, the level v and the gap d.
    """
    size = rows * cols
    action, five, pull = np.empty(size), np.empty(size), np.empty(size)
    record = np.zeros((frames, cols, 3))
    for frame in range(frames):
        for _ in range(block):
            for i in range(size):
                if np.random.random() < epsilon:
                    action[i] = np.random.randint(0, 2)
                else:
                    action[i] = 1.0 if q_c[i] > q_d[i] else 0.0
            received(action, rows, cols, five, pull)
            for i in range(size):
                best = max(q_c[i], q_d[i])
                if action[i] > 0.5:
                    q_c[i] += alpha * (pull[i] + EDGE + gamma * best - q_c[i])
                else:
                    q_d[i] += alpha * (pull[i] + gamma * best - q_d[i])
                cell = record[frame, i % cols]
                cell[0] += action[i]
                cell[1] += best * (1 - gamma)
                cell[2] += q_c[i] - q_d[i]
    return record / (rows * block)


@njit(nogil=True)
def frozen(rows, cols, level, epsilon, rounds, settled_cols, seed):
    """The alternation of actions at a fixed level v. The gap is y = d / alpha, so alpha drops out.

    Sites of the first ``settled_cols`` columns have already recovered (y is large). The others
    slide. Returns the cooperation rate of the others and the number of recovered sites, per round.
    """
    np.random.seed(seed)
    size = rows * cols
    y = np.empty(size)
    for i in range(size):
        y[i] = 1e9 if i % cols < settled_cols else 3 * (np.random.random() - 0.45)
    action, five, pull = np.empty(size), np.empty(size), np.empty(size)
    sliding, recovered = np.zeros(rounds), np.zeros(rounds, dtype=np.int64)
    for t in range(rounds):
        for i in range(size):
            if np.random.random() < epsilon:
                action[i] = np.random.randint(0, 2)
            else:
                action[i] = 1.0 if y[i] > 0 else 0.0
        received(action, rows, cols, five, pull)
        total = 0.0
        for i in range(size):
            if y[i] > 50:
                recovered[t] += 1
            else:
                total += action[i]
            if action[i] > 0.5:
                y[i] += pull[i] + EDGE - level
            else:
                y[i] += level - pull[i]
        sliding[t] = total / max(1, size - recovered[t])
    return sliding, recovered


@njit(nogil=True)
def crossings(side, alpha, gamma, epsilon, start, rounds, bins, skip, seed):
    """Zero crossings of the gap per bin when agents never act on a negative gap.

    All agents start from v = ``start``, d = 0 and cooperate except when they explore. The only
    noise is exploration: it moves Q_C of the neighbours and refreshes Q_D of the explorer. This is
    the learning rule linearized around full cooperation. Crossings in the first ``skip`` rounds,
    while the gap opens, are left out.
    """
    np.random.seed(seed)
    size = side * side
    q_c, q_d = np.full(size, start / (1 - gamma)), np.full(size, start / (1 - gamma) - 1e-9)
    below = np.zeros(size, dtype=np.bool_)
    action, five, pull = np.empty(size), np.empty(size), np.empty(size)
    count = np.zeros(bins)
    for t in range(rounds):
        for i in range(size):
            action[i] = 0.0 if np.random.random() < epsilon / 2 else 1.0
        received(action, side, side, five, pull)
        for i in range(size):
            best = max(q_c[i], q_d[i])
            if action[i] > 0.5:
                q_c[i] += alpha * (pull[i] + EDGE + gamma * best - q_c[i])
            else:
                q_d[i] += alpha * (pull[i] + gamma * best - q_d[i])
            now = q_c[i] <= q_d[i]
            if now and not below[i] and t >= skip:
                count[t * bins // rounds] += 1
            below[i] = now
    return count

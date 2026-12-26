"""Fast update of the scan's model on a periodic rows x cols lattice.

The deterministic part of a round matches ``learning_parameter_effects/scan.py`` bit for bit.
Exploring agents are drawn by geometric skips instead of one test per agent, which gives the
same distribution from a different random stream. Q values are stored as q[state, action, site]
so that the update can be vectorized for agents in the highest environmental state.
tests/test_wp2_waves.py checks both statements.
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
THIRD, TWO_THIRDS = 1.0 / 3.0, 2.0 / 3.0


@njit(nogil=True)
def sum_row(values, row, rows, cols, out):
    """out = own value plus right, left, down and up neighbors, added in this order."""
    here = values[row * cols:(row + 1) * cols]
    below, above = (row + 1) % rows, (row - 1) % rows
    down = values[below * cols:(below + 1) * cols]
    up = values[above * cols:(above + 1) * cols]
    last = cols - 1
    # Shifted views keep every index non-negative, which the vectorizer needs.
    middle, right, left = here[1:last], here[2:], here[:last - 1]
    inner_down, inner_up, inner = down[1:last], up[1:last], out[1:last]
    for i in range(len(inner)):
        inner[i] = middle[i] + right[i] + left[i] + inner_down[i] + inner_up[i]
    out[0] = here[0] + here[1] + here[last] + down[0] + up[0]
    out[last] = here[last] + here[0] + here[last - 1] + down[last] + up[last]


@njit(nogil=True)
def greedy_top(cooperate, defect, action):
    for i in range(len(action)):
        action[i] = 1.0 if cooperate[i] > defect[i] else 0.0


@njit(nogil=True)
def update_top(cooperate, defect, action, gross, alpha, gamma):
    """Q update for agents that are in the top state before and after the round."""
    keep = 1.0 - alpha
    for i in range(len(action)):
        c, d, chosen = cooperate[i], defect[i], action[i]
        best = c if c > d else d
        value = c if chosen > 0.5 else d
        value = keep * value + alpha * ((0.2 * gross[i] - COST * chosen) + gamma * best)
        cooperate[i] = value if chosen > 0.5 else c
        defect[i] = d if chosen > 0.5 else value


@njit(nogil=True)
def update_env(env, counts, share):
    """Shares from the old environment, then the new environment. Returns sites below 2/3."""
    threshold = 1.0 / (1.0 + THETA)
    below = 0
    for i in range(len(env)):
        x = 0.2 * counts[i]
        share[i] = (R_MIN + (R_MAX - R_MIN) * env[i]) * COST * x
        n = env[i] + DELTA * (x - threshold)
        n = n if n > 0.0 else 0.0
        n = n if n < 1.0 else 1.0
        env[i] = n
        below += n < TWO_THIRDS
    return below


@njit(nogil=True)
def add_actions(target, action):
    for i in range(len(action)):
        target[i] += np.uint16(action[i])


@njit(nogil=True)
def advance(q, action, state, env, rows, alpha, gamma, epsilon, blocks, block, held=NONE):
    """Advance in place and return each site's number of cooperative actions in every block.

    Sites in ``held`` defect throughout the call and learn from it as usual.
    """
    size = len(action)
    cols = size // rows
    # Rows are handled in groups of about 2,000 agents, which stay in the first-level cache.
    group = max(1, 2_000 // cols)
    counts = np.empty(group * cols, dtype=np.float64)
    share = np.empty(size, dtype=np.float64)
    record = np.zeros((blocks, size), dtype=np.uint16)
    log_stay = np.log1p(-epsilon) if epsilon > 0 else 0.0
    # One-dimensional views keep the contiguous layout that row slices need to be vectorized.
    cooperate, defect = q[2, 1], q[2, 0]
    # Agents outside the top state are few. They are listed in ``low`` and updated one by one
    # after the vectorized pass, which must not change their top-state values.
    low, special = np.empty(size, dtype=np.int64), np.empty(size, dtype=np.int64)
    saved = np.empty((size, 2), dtype=np.float64)
    lows = 0
    for i in range(size):
        if state[i] != 2:
            low[lows] = i
            lows += 1

    for index in range(blocks):
        tally = record[index]
        for _ in range(block):
            for first in range(0, rows, group):
                a, b = first * cols, min(first + group, rows) * cols
                greedy_top(cooperate[a:b], defect[a:b], action[a:b])
            for k in range(lows):
                i = low[k]
                action[i] = 1.0 if q[state[i], 1, i] > q[state[i], 0, i] else 0.0
            if epsilon > 0:
                i = int(np.log(1.0 - np.random.random()) / log_stay)
                while i < size:
                    action[i] = 1.0 if np.random.random() < 0.5 else 0.0
                    i += 1 + int(np.log(1.0 - np.random.random()) / log_stay)
            for i in held:
                action[i] = 0.0

            # special: agents below the top state before or after this round.
            specials = lows
            special[:lows] = low[:lows]
            for first in range(0, rows, group):
                a, b = first * cols, min(first + group, rows) * cols
                add_actions(tally[a:b], action[a:b])
                for row in range(first, min(first + group, rows)):
                    sum_row(action, row, rows, cols, counts[(row - first) * cols:])
                if update_env(env[a:b], counts, share[a:b]):
                    for i in range(a, b):
                        if env[i] < TWO_THIRDS and state[i] == 2:
                            special[specials] = i
                            specials += 1
            for k in range(specials):
                saved[k, 0], saved[k, 1] = defect[special[k]], cooperate[special[k]]

            for first in range(0, rows, group):
                a, b = first * cols, min(first + group, rows) * cols
                for row in range(first, min(first + group, rows)):
                    sum_row(share, row, rows, cols, counts[(row - first) * cols:])
                update_top(cooperate[a:b], defect[a:b], action[a:b], counts, alpha, gamma)

            lows = 0
            for k in range(specials):
                i = special[k]
                defect[i], cooperate[i] = saved[k, 0], saved[k, 1]
                row, col = i // cols, i % cols
                gross = (share[i] + share[row * cols + (col + 1) % cols]
                         + share[row * cols + (col - 1) % cols]
                         + share[(row + 1) % rows * cols + col] + share[(row - 1) % rows * cols + col])
                s, chosen = state[i], int(action[i])
                sn = int(env[i] >= THIRD) + int(env[i] >= TWO_THIRDS)
                best = max(q[sn, 0, i], q[sn, 1, i])
                q[s, chosen, i] = ((1.0 - alpha) * q[s, chosen, i]
                                   + alpha * ((0.2 * gross - COST * chosen) + gamma * best))
                state[i] = sn
                if sn != 2:
                    low[lows] = i
                    lows += 1
    return record.reshape(blocks, rows, cols)


def random_start(side, seed):
    """The scan's random start in this kernel's layout."""
    q, action, state, env = initial(init_neighbor(side * side, side), int(seed))
    seed_numba(int(seed) + 50_000)
    return (np.ascontiguousarray(np.moveaxis(q, 0, 2)), action.astype(np.float64),
            state.astype(np.int64), env)

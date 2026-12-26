"""Fast version of the scan kernel that also records coarse local cooperation.

Update order and random draws are those of ``learning_parameter_effects/scan.py``. The
Mersenne Twister stream is generated in batches so that the compiler can vectorize it.
Final arrays match the scan bit for bit, which tests/test_wp0_baseline.py checks.
"""

from pathlib import Path
import sys

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "learning_parameter_effects"))
from scan import (  # noqa: E402
    BLOCK, COST, DELTA, EPSILON, R_MAX, R_MIN, THETA, init_neighbor, initial,
)

PATCH = 2  # Sites per side of a recorded patch. 2 * 2 * 50 actions fit in uint8.
MT_N, MT_M = 624, 397


def start(side, seed, fixed_environment=False):
    """The scan's random start. The control sets n = 1 and keeps the same Q table and actions."""
    q, action, state, env = initial(init_neighbor(side * side, side), int(seed))
    if fixed_environment:
        env[:] = 1.0
        state[:] = 2
    return q, action, state, env


@njit(nogil=True)
def seed_stream(seed):
    """State of np.random.seed(seed) inside Numba: init_genrand of MT19937."""
    mt = np.empty(MT_N, dtype=np.uint32)
    value = np.uint64(seed) & np.uint64(0xFFFFFFFF)
    for i in range(MT_N):
        mt[i] = np.uint32(value)
        value = (np.uint64(1812433253) * (value ^ (value >> np.uint64(30))) + np.uint64(i + 1)) \
            & np.uint64(0xFFFFFFFF)
    return mt


@njit(nogil=True)
def twist(mt, new):
    """Write the next 624 words of the recurrence to new, without tempering."""
    upper, lower, matrix = np.uint32(0x80000000), np.uint32(0x7FFFFFFF), np.uint32(0x9908B0DF)
    one, zero = np.uint32(1), np.uint32(0)
    split = MT_N - MT_M
    for k in range(split):
        y = (mt[k] & upper) | (mt[k + 1] & lower)
        new[k] = mt[k + MT_M] ^ (y >> one) ^ (matrix if y & one else zero)
    for first in (split, 2 * split):
        for k in range(first, min(first + split, MT_N - 1)):
            y = (mt[k] & upper) | (mt[k + 1] & lower)
            new[k] = new[k - split] ^ (y >> one) ^ (matrix if y & one else zero)
    y = (mt[MT_N - 1] & upper) | (new[0] & lower)
    new[MT_N - 1] = new[MT_M - 1] ^ (y >> one) ^ (matrix if y & one else zero)


@njit(nogil=True)
def temper(new, out):
    for k in range(MT_N):
        y = new[k]
        y ^= y >> np.uint32(11)
        y ^= np.uint32(y << np.uint32(7)) & np.uint32(0x9D2C5680)
        y ^= np.uint32(y << np.uint32(15)) & np.uint32(0xEFC60000)
        out[k] = y ^ (y >> np.uint32(18))


@njit(nogil=True, fastmath=True)
def total(values):
    result = 0.0
    for value in values:
        result += value
    return result


@njit(nogil=True)
def fill_words(mt, words, filled, needed):
    """Append tempered words until at least needed are available."""
    new = np.empty(MT_N, dtype=np.uint32)
    while filled < needed:
        twist(mt, new)
        mt[:] = new
        temper(new, words[filled:filled + MT_N])
        filled += MT_N
    return filled


@njit(nogil=True)
def sum_groups(values, side, out):
    """out[i] = own value plus right, left, down and up neighbors, added in this order."""
    for row in range(side):
        here = values[row * side:(row + 1) * side]
        below = (row + 1) % side
        above = (row - 1) % side
        down = values[below * side:(below + 1) * side]
        up = values[above * side:(above + 1) * side]
        target = out[row * side:(row + 1) * side]
        for col in range(1, side - 1):
            target[col] = here[col] + here[col + 1] + here[col - 1] + down[col] + up[col]
        last = side - 1
        target[0] = here[0] + here[1] + here[last] + down[0] + up[0]
        target[last] = here[last] + here[0] + here[last - 1] + down[last] + up[last]


@njit(nogil=True)
def advance(q, action, state, env, side, alpha, gamma, delta, rounds, stream_seed, record):
    """Advance one trajectory in place.

    Returns block means of cooperation and environment, and the cooperation counts of
    PATCH x PATCH patches for each block (an empty array when record is False).
    delta = 0 freezes the environment.
    """
    size = side * side
    threshold = 1.0 / (1.0 + THETA)
    old_weight = 1.0 - alpha
    counts = np.empty(size, dtype=np.int32)
    next_state = np.empty(size, dtype=np.int32)
    share = np.empty(size, dtype=np.float64)
    gross = np.empty(size, dtype=np.float64)
    site_counts = np.empty(size, dtype=np.int32)
    blocks = rounds // BLOCK
    trace = np.empty((blocks, 2), dtype=np.float64)
    coarse = side // PATCH
    fields = np.zeros((blocks if record else 0, coarse, coarse), dtype=np.uint8)

    mt = seed_stream(stream_seed)
    most = 3 * size  # Two words for each exploration test and one for each random action.
    words = np.empty(most + 2 * MT_N, dtype=np.uint32)
    filled = 0
    highest_exploring = np.uint32((int(EPSILON * 2.0**27) << 5) + 31)

    for block in range(blocks):
        site_counts[:] = 0
        environment_total = 0.0
        for _ in range(BLOCK):
            filled = fill_words(mt, words, filled, most)
            for i in range(size):
                s = state[i]
                action[i] = q[i, s, 1] > q[i, s, 0]
            used = 0
            for i in range(size):
                # The leading 27 bits rule out exploration without forming the 53-bit uniform.
                if words[used] <= highest_exploring:
                    uniform = ((words[used] >> np.uint32(5)) * 67108864.0
                               + (words[used + 1] >> np.uint32(6))) * (1.0 / 9007199254740992.0)
                    if uniform < EPSILON:
                        action[i] = words[used + 2] & np.uint32(1)
                        used += 1
                used += 2
            filled -= used
            for k in range(filled):
                words[k] = words[used + k]

            sum_groups(action, side, counts)
            for i in range(size):
                local_cooperation = 0.2 * counts[i]
                share[i] = (R_MIN + (R_MAX - R_MIN) * env[i]) * COST * local_cooperation
                n_next = env[i] + delta * (local_cooperation - threshold)
                n_next = n_next if n_next > 0.0 else 0.0
                env[i] = n_next if n_next < 1.0 else 1.0
            sum_groups(share, side, gross)

            for i in range(size):
                site_counts[i] += action[i]
                next_state[i] = int(env[i] >= 1.0 / 3.0) + int(env[i] >= 2.0 / 3.0)
            for i in range(size):
                s, sn, chosen = state[i], next_state[i], action[i]
                reward = 0.2 * gross[i] - COST * chosen
                best_next = max(q[i, sn, 0], q[i, sn, 1])
                q[i, s, chosen] = old_weight * q[i, s, chosen] + alpha * (reward + gamma * best_next)
            state[:] = next_state
            environment_total += total(env)

        trace[block, 0] = site_counts.sum() / (size * BLOCK)
        trace[block, 1] = environment_total / (size * BLOCK)
        if record:
            for row in range(coarse * PATCH):
                for col in range(coarse * PATCH):
                    fields[block, row // PATCH, col // PATCH] += site_counts[row * side + col]
    return trace, fields

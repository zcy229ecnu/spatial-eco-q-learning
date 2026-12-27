"""Python side of kernel.cpp: parameters, starts and block-wise advance."""

import ctypes
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = HERE / "checkpoints"
PAD, BLOCK, PATCH = 8, 50, 2
TRACE = ("cooperation", "environment", "state0", "state2", "switches")


@dataclass(frozen=True)
class Parameters:
    """Defaults are the settings of plot_spatial_patterns.py."""
    alpha: float = 0.1
    gamma: float = 0.996
    epsilon: float = 0.01
    theta: float = 1.0
    delta: float = 0.1
    D: float = 0.0
    r_min: float = 4.0
    r_max: float = 8.0
    c: float = 1.0
    L: int = 50
    fc0: float = 0.5
    states: int = 3        # 1: control in which learners do not see the environment


def library():
    CACHE.mkdir(exist_ok=True)
    source, built = HERE / "kernel.cpp", CACHE / "kernel.so"
    if not built.exists() or built.stat().st_mtime < source.stat().st_mtime:
        temporary = CACHE / f"kernel_{np.random.default_rng().integers(1 << 40)}.so"
        # Contraction to fused multiply-add would change the rounding of the notebook update.
        subprocess.run(["g++", "-O3", "-march=native", "-ffp-contract=off", "-shared", "-fPIC",
                        "-o", str(temporary), str(source), "-lm"], check=True)
        temporary.replace(built)
    lib = ctypes.CDLL(str(built))
    d, i, n, p = ctypes.c_double, ctypes.c_int, ctypes.c_int64, ctypes.c_void_p
    lib.advance.argtypes = [p, p, p, i, i, i] + [d] * 11 + [n, i, p, p, p]
    lib.advance.restype = None
    lib.seed_kernel.argtypes = [ctypes.c_uint64]
    lib.seed_kernel.restype = None
    return lib


LIB = library()


def aligned(shape):
    size = int(np.prod(shape))
    raw = np.zeros(size + 8)
    first = (-raw.ctypes.data % 64) // 8
    return raw[first:first + size].reshape(shape)


class Lattice:
    """State of one run. q has shape (6, rows, stride), ordered by state and then action D, C."""

    def __init__(self, parameters, q, env, seed):
        self.p, side = parameters, parameters.L
        if side % PATCH:
            raise ValueError("L must be even.")
        self.stride = PAD + (side + 8) // 8 * 8 + 8
        self.q, self.env, self.action = (aligned((6, side, self.stride)), aligned((side, self.stride)),
                                         aligned((side, self.stride)))
        self.q[..., PAD:PAD + side] = q.reshape(side, side, 6).transpose(2, 0, 1)
        self.env[:, PAD:PAD + side] = env.reshape(side, side)
        self.seed, self.rounds = int(seed), 0

    def view(self, array):
        return array[..., PAD:PAD + self.p.L]

    def advance(self, blocks, block=BLOCK, fields=True, environment=False):
        """Returns the block trace and the 2 x 2 patch fields of cooperation and environment (or None)."""
        p, half = self.p, self.p.L // PATCH
        LIB.seed_kernel(self.seed * 1_000_003 + self.rounds)
        trace = np.empty((blocks, len(TRACE)))
        patch = np.empty((blocks, half, half), np.uint8) if fields else None
        env = np.empty((blocks, half, half), np.uint8) if environment else None
        LIB.advance(self.q.ctypes.data, self.env.ctypes.data, self.action.ctypes.data, p.L, p.L,
                    self.stride, p.alpha, p.gamma, p.epsilon, p.theta, p.delta, p.D, p.r_min, p.r_max,
                    p.c, *((1 / 3, 2 / 3) if p.states == 3 else (-1.0, -1.0)), blocks, block, trace.ctypes.data,
                    patch.ctypes.data if fields else None, env.ctypes.data if environment else None)
        self.rounds += blocks * block
        return trace, patch, env


def start(parameters, seed, kind="random"):
    """random: the notebook's start. cooperative / defective: the same draws with the preferred
    action of every state fixed and the environment full / empty.

    The initial actions (share fc0) are overwritten in the first round before anything reads
    them, so fc0 enters only through ``kind``.
    """
    sites = parameters.L ** 2
    q = np.random.RandomState(seed).randn(sites, 3, 2)
    env = np.random.default_rng(seed).random(sites)
    if kind != "random":
        q.sort(axis=-1)                      # Q_D < Q_C
        if kind == "defective":
            q = q[..., ::-1].copy()
        env = np.full(sites, float(kind == "cooperative"))
    return Lattice(parameters, q, env, seed)

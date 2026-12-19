"""
Grid SLAM exploration  --  Elements of Robotics, Chapter 9 (Sect. 9.5 and Algorithm 9.2)
========================================================================================
Default world: 20 x 20 grid.

The robot explores the grid on its own (nearest-frontier exploration, Sect. 9.3) while
running the book's SLAM algorithm at every move:

  1. MOVE      Odometry gives the INTENDED pose.  The real robot ends up somewhere slightly
               different (random 10-20 % chance per move of a position slip and/or a heading
               error).  The injected error is HIDDEN from the robot.
  2. SENSE     Range sensor (radius 5 cells) -> perception map p in the robot frame
               (-1 free, +1 obstacle, 0 unknown).  Optional sensor noise.
  3. COMPARE   GLOBAL search (default): EVERY cell the robot's map knows to be free x 24 headings
               (15 deg steps) is a candidate pose - not just 15 poses around odometry.  For each,
               the expected perception from the robot's own map m gives S = sum m*p.
               (--search local = the book's 5 positions x 3 headings, Table 9.1.)
  4. CORRECT   Highest S = new pose estimate (ties -> the candidate closest to odometry).  Similar-looking
               places / unknown cells / sensor noise can make a WRONG pose win, so the estimate
               can differ from the true pose, and wrong estimates corrupt the map.
  5. UPDATE    The map is updated from p at the corrected pose.

Why the result is NOT "cheating"
--------------------------------
The estimator (SlamExplorer.localise) only receives: odometry pose, perception p, its own map.
It never receives the injected error or the true pose.  The true pose is used only to
(a) generate the sensor readings (a sensor measures from where the robot really is) and
(b) score the result.

Evaluation now focuses on POSE quality (what depends on the robot), not only map accuracy:
  * position RMSE / mean / max / final drift (cells)
  * heading mean / RMSE error (deg)
  * % of steps with exact pose, % within 1 cell
  * map accuracy vs ground truth, AND map disagreement vs a REFERENCE map built with the
    true poses (separates map error caused by localisation from map error caused by sensing)

Modes
-----
  python slam_grid_book_20x20.py                          # live view, 20 x 20
  python slam_grid_book_20x20.py -n 50                    # any other size
  python slam_grid_book_20x20.py --no-live                # run to the end, show result only
  python slam_grid_book_20x20.py --no-show --save out.png # headless
  python slam_grid_book_20x20.py --no-correction          # odometry only (pose drifts)
  python slam_grid_book_20x20.py --search local           # the book's 15-pose search instead of the full grid
  python slam_grid_book_20x20.py --search-radius 15       # global search limited to +-15 cells (faster)
  python slam_grid_book_20x20.py --sweep                  # comparison table over error levels/seeds
  python slam_grid_book_20x20.py --sweep --sweep-size 40 --sweep-seeds 5 --csv sweep.csv

Keys (live): SPACE pause/resume | n single step | + / - speed | p save PNG | q quit
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, Patch
from matplotlib.lines import Line2D

# Encoding used in the book (Fig. 9.21): -1 = empty, +1 = obstacle, 0 = unknown
FREE, UNKNOWN, OCC = -1, 0, 1

# Headings in degrees, clockwise from "up" (north).  Grid coordinates are (row, col).
HEADING_OF = {(-1, 0): 0, (0, 1): 90, (1, 0): 180, (0, -1): 270}
HEAD_NAME = {0: "NORTH", 90: "EAST", 180: "SOUTH", 270: "WEST"}
MOVES4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]

# The 5 x 3 = 15 test poses of Fig. 9.19  /  the layout of Table 9.1
POS_OFFS = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
POS_NAMES = ["Intended position", "Up one cell", "Down one cell", "Left one cell", "Right one cell"]
HEAD_OFFS = [0, 15, -15]
HEAD_NAMES = ["Intended\norientation", "15\u00b0 CW", "15\u00b0 CCW"]


def wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


# =========================================================================== #
# Configuration
# =========================================================================== #
@dataclass
class Config:
    size: int = 20
    density: float = 0.18          # fraction of interior cells that are obstacles
    sensor_range: int = 2          # book: walls sensed up to 5 cell sizes away
    err_min: float = 0.40          # per-move probability of a pose error is drawn
    err_max: float = 0.40          #   uniformly from [err_min, err_max]
    sensor_noise: float = 0.02     # prob. that a sensed cell is reported wrongly (free<->obstacle)
    head_err: int = 15             # heading error unit (deg)
    big_frac: float = 0.10         # chance that an error grows by one more unit (cell / 15 deg)
    slip_max: int = 2              # a position error moves the robot 1..slip_max cells off
    head_max: int = 45             # a heading error is 15, 30 ... up to head_max degrees
    correct: bool = True           # False = odometry only (no SLAM correction)
    search: str = "global"         # "global" = every known-free cell x all headings, "local" = book's 15 poses
    heading_step: int = 15         # heading resolution of the global search (deg)
    search_radius: int = 0         # global search: 0 = whole grid, k = only cells within k of odometry
    prior_weight: float = 1.0      # global search: score penalty per cell (and 0.5 per 15 deg) away from odometry
    seed: int = 7
    max_steps: Optional[int] = None


# =========================================================================== #
# Ground-truth world (outer ring of cells = walls)
# =========================================================================== #
class World:
    def __init__(self, cfg: Config, rng: np.random.Generator):
        n = cfg.size
        g = np.zeros((n, n), dtype=bool)
        g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = True
        inner = np.array([(r, c) for r in range(1, n - 1) for c in range(1, n - 1)])
        k = int(round(cfg.density * len(inner)))
        for i in rng.choice(len(inner), size=k, replace=False):
            g[inner[i][0], inner[i][1]] = True
        self.grid, self.n = g, n
        # start in the largest connected free region, so exploration is meaningful
        comp = self._largest_component()
        cells = np.argwhere(comp)
        self.start = tuple(int(v) for v in cells[rng.integers(len(cells))])
        self.reachable = self._flood(self.start)

    def in_bounds(self, r, c) -> bool:
        return 0 <= r < self.n and 0 <= c < self.n

    def is_obstacle(self, r, c) -> bool:
        return (not self.in_bounds(r, c)) or bool(self.grid[r, c])

    def _flood(self, start) -> np.ndarray:
        seen = np.zeros_like(self.grid)
        q = deque([start]); seen[start] = True
        while q:
            r, c = q.popleft()
            for dr, dc in MOVES4:
                nr, nc = r + dr, c + dc
                if not self.is_obstacle(nr, nc) and not seen[nr, nc]:
                    seen[nr, nc] = True; q.append((nr, nc))
        return seen

    def _largest_component(self) -> np.ndarray:
        label = np.zeros(self.grid.shape, dtype=bool)
        best = None
        for r, c in np.argwhere(~self.grid):
            if label[r, c]:
                continue
            comp = self._flood((int(r), int(c)))
            label |= comp
            if best is None or comp.sum() > best.sum():
                best = comp
        return best


# =========================================================================== #
# Noisy motion: random 10-20 % pose error (unknown to the robot)
# =========================================================================== #
def actuate(world: World, true_pos, step, cmd_heading, cfg: Config, rng):
    """Execute the move. Returns new true pose and the error that was injected."""
    p_err = float(rng.uniform(cfg.err_min, cfg.err_max))
    dpos, dh = (0, 0), 0
    if rng.random() < p_err:                       # position slip along movement axis only (no diagonals)
        axis_moves = [step, (-step[0], -step[1])]
        d = axis_moves[int(rng.integers(2))]
        k = 1
        while k < cfg.slip_max and rng.random() < cfg.big_frac:
            k += 1
        dpos = (d[0] * k, d[1] * k)
    if rng.random() < p_err:                       # heading error (multiples of 15 deg)
        u = 1
        while u < cfg.head_max // cfg.head_err and rng.random() < cfg.big_frac:
            u += 1
        dh = int(rng.choice([-1, 1])) * cfg.head_err * u
    r, c = true_pos
    path = [(r + step[0], c + step[1])]
    for _ in range(abs(dpos[0]) + abs(dpos[1])):
        d = (int(np.sign(dpos[0])), int(np.sign(dpos[1])))
        path.append((path[-1][0] + d[0], path[-1][1] + d[1]))
    target, bumped = true_pos, False
    for cell in path:
        if world.is_obstacle(*cell):
            bumped = True
            break
        target = cell
    err_pos = (target[0] - (r + step[0]), target[1] - (c + step[1]))
    return target, (cmd_heading + dh) % 360, err_pos, dh, p_err, bumped


# =========================================================================== #
# Perception model
# =========================================================================== #
def make_window(R: int):
    """Cells of the sensor disc in the robot frame: a = forward, b = right."""
    a = np.arange(-R, R + 1)
    A, B = np.meshgrid(a, a, indexing="ij")
    m = A ** 2 + B ** 2 <= R * R
    return A[m].astype(float), B[m].astype(float)


class Perception:
    def __init__(self, world: World, R: int, noise: float = 0.0, rng=None):
        self.world, self.R, self.noise, self.rng = world, R, noise, rng
        self.A, self.B = make_window(R)

    def points(self, pos, heading):
        th = np.radians(heading)
        c, s = np.cos(th), np.sin(th)
        return pos[0] + self.A * (-c) + self.B * s, pos[1] + self.A * s + self.B * c

    def cells(self, pos, heading):
        pr, pc = self.points(pos, heading)
        return np.rint(pr).astype(int), np.rint(pc).astype(int)

    def cells_many(self, r0, c0, heading):
        """Window cells for MANY candidate positions at one heading -> two (K, W) int arrays.
        Same arithmetic order as points(), so it agrees exactly with expected()."""
        th = np.radians(heading)
        c, s = np.cos(th), np.sin(th)
        pr = r0[:, None] + (self.A * (-c))[None, :]
        pr = pr + (self.B * s)[None, :]
        pc = c0[:, None] + (self.A * s)[None, :]
        pc = pc + (self.B * c)[None, :]
        return np.rint(pr).astype(int), np.rint(pc).astype(int)

    def sense(self, pos, heading) -> np.ndarray:
        """Perception map p in the robot frame (1-D over the window): -1 / +1 / 0."""
        w = self.world
        pr, pc = self.points(pos, heading)
        p = np.zeros(len(pr), dtype=np.int8)
        for k in range(len(pr)):
            tr, tc = int(np.rint(pr[k])), int(np.rint(pc[k]))
            if not w.in_bounds(tr, tc):
                continue
            dr, dc = pr[k] - pos[0], pc[k] - pos[1]
            K = max(1, int(np.hypot(dr, dc) / 0.2))
            blocked = False
            for t in range(1, K):                  # line of sight from robot centre to cell
                cr = int(np.rint(pos[0] + dr * t / K))
                cc = int(np.rint(pos[1] + dc * t / K))
                if (cr, cc) == (tr, tc):
                    break
                if w.is_obstacle(cr, cc):
                    blocked = True
                    break
            if not blocked:
                p[k] = OCC if w.grid[tr, tc] else FREE
        if self.noise > 0:                         # imperfect sensor: flip some readings
            flip = (self.rng.random(len(p)) < self.noise) & (p != 0)
            p[flip] = -p[flip]
        return p


# =========================================================================== #
# Occupancy votes -> map   (used for the robot's map AND the true-pose reference map)
# =========================================================================== #
class VoteMap:
    def __init__(self, n: int):
        self.n = n
        self.occ = np.zeros((n, n), dtype=np.int32)
        self.free = np.zeros((n, n), dtype=np.int32)
        self.m = np.zeros((n, n), dtype=np.int8)

    def integrate(self, rr, cc, p) -> None:
        n = self.n
        ok = (rr >= 0) & (rr < n) & (cc >= 0) & (cc < n)
        occ, fr = ok & (p == OCC), ok & (p == FREE)
        np.add.at(self.occ, (rr[occ], cc[occ]), 1)
        np.add.at(self.free, (rr[fr], cc[fr]), 1)
        r, c = rr[ok], cc[ok]                       # only recompute the touched cells
        o, f = self.occ[r, c], self.free[r, c]
        val = np.where(f > o, FREE, OCC).astype(np.int8)   # tie -> obstacle (safe)
        val[(o == 0) & (f == 0)] = UNKNOWN
        self.m[r, c] = val


# =========================================================================== #
# SLAM explorer
# =========================================================================== #
@dataclass
class StepInfo:
    k: int = 0
    move: str = "start"
    p_err: float = 0.0
    odo_pos: tuple = (0, 0)
    odo_h: int = 0
    err_pos: tuple = (0, 0)
    err_h: int = 0
    bumped: bool = False
    true_pos: tuple = (0, 0)
    true_h: int = 0
    table: np.ndarray = field(default_factory=lambda: np.full((5, 3), np.nan))
    best: Optional[tuple] = None
    est_pos: tuple = (0, 0)
    est_h: int = 0
    corr_pos: tuple = (0, 0)
    corr_h: int = 0
    pos_err: float = 0.0
    head_err: float = 0.0
    prev_map: Optional[np.ndarray] = None
    p: Optional[np.ndarray] = None
    far: bool = False              # correction lies outside the book's 15-pose window
    n_cand: int = 15               # number of candidate poses compared this step


class SlamExplorer:
    def __init__(self, cfg: Config, world: World):
        self.cfg, self.world, n = cfg, world, cfg.size
        self.rng = np.random.default_rng(cfg.seed + 1000)
        self.sensor = Perception(world, cfg.sensor_range, cfg.sensor_noise, self.rng)
        self.vm = VoteMap(n)                                   # the robot's map (estimated poses)
        self.ref = VoteMap(n)                                  # reference map (TRUE poses, scoring only)
        self.true_pos, self.true_h = world.start, 0
        self.est_pos, self.est_h = world.start, 0
        self.blacklist = np.zeros((n, n), dtype=bool)
        self.attempts: dict = {}
        self.true_path = [world.start]
        self.est_path = [world.start]
        self.steps = self.wrong = self.bumps = 0
        self.pos_errors, self.head_errors, self.err_events = [], [], 0
        self.far_corr = 0
        self.done, self.reason = False, ""
        self.max_steps = cfg.max_steps or 3 * n * n
        # initial scan: the start pose is known exactly
        p = self.sensor.sense(self.true_pos, self.true_h)
        prev = self.vm.m.copy()
        self.integrate(self.est_pos, self.est_h, p)
        self.info = StepInfo(true_pos=self.true_pos, est_pos=self.est_pos,
                             odo_pos=self.est_pos, prev_map=prev, p=p)

    @property
    def m(self) -> np.ndarray:
        return self.vm.m

    # ---- map update (Alg. 9.2 line 10) ------------------------------------ #
    def integrate(self, pos, heading, p) -> None:
        rr, cc = self.sensor.cells(pos, heading)
        self.vm.integrate(rr, cc, p)
        # reference map: same readings, but placed at the TRUE pose (never used by the robot)
        tr, tc = self.sensor.cells(self.true_pos, self.true_h)
        self.ref.integrate(tr, tc, p)

    # ---- expected perception + similarity (Alg. 9.2 lines 5-8, Fig. 9.20/9.21)
    def expected(self, pos, heading) -> np.ndarray:
        rr, cc = self.sensor.cells(pos, heading)
        n = self.cfg.size
        ok = (rr >= 0) & (rr < n) & (cc >= 0) & (cc < n)
        e = np.zeros(len(rr), dtype=np.int8)
        e[ok] = self.m[rr[ok], cc[ok]]
        return e

    def localise(self, odo_pos, odo_h, p):
        """Fill Table 9.1 and return (table, best=(S, row_idx, col_idx)).
        Inputs: odometry pose, perception p, own map.  Nothing else."""
        n = self.cfg.size
        table = np.full((5, 3), np.nan)
        best = None
        for i, (dr, dc) in enumerate(POS_OFFS):
            pos = (odo_pos[0] + dr, odo_pos[1] + dc)
            if not (0 <= pos[0] < n and 0 <= pos[1] < n) or self.m[pos] == OCC:
                continue                                        # robot cannot be inside a known wall
            if pos[0] != self.est_pos[0] and pos[1] != self.est_pos[1]:
                continue                                        # no diagonal jump from previous estimate
            for j, dh in enumerate(HEAD_OFFS):
                e = self.expected(pos, (odo_h + dh) % 360)
                S = int(np.sum(e.astype(int) * p.astype(int)))  # S = sum m(i,j) * p(i,j)
                table[i, j] = S
                if best is None or S > best[0]:                 # ties keep the pose nearest to odometry
                    best = (S, i, j)
        return table, best

    def localise_global(self, odo_pos, odo_h, p):
        """Full-grid search: S for every known-free cell x every heading (vectorised).
        Uses only odometry pose (for tie-breaking), perception p and the robot's own map.
        Returns (S, pos, heading, n_candidates) or None."""
        n, R = self.cfg.size, self.cfg.sensor_range
        cand = np.argwhere(self.m == FREE)
        cand = cand[(cand[:, 0] == self.est_pos[0]) | (cand[:, 1] == self.est_pos[1])]  # no diagonal jump
        if self.cfg.search_radius > 0:
            k = self.cfg.search_radius
            near = (np.abs(cand[:, 0] - odo_pos[0]) <= k) & (np.abs(cand[:, 1] - odo_pos[1]) <= k)
            cand = cand[near]
        if len(cand) == 0:
            return None
        r0, c0 = cand[:, 0], cand[:, 1]
        mp = np.pad(self.m, R).astype(np.float32)               # zeros outside the grid
        pf = p.astype(np.float32)
        dist = np.hypot(r0 - odo_pos[0], c0 - odo_pos[1])
        step, w = self.cfg.heading_step, self.cfg.prior_weight
        best_key, best = -np.inf, None
        for h in range(0, 360, step):
            rr, cc = self.sensor.cells_many(r0, c0, h)
            S = mp[rr + R, cc + R] @ pf                          # S = sum m(i,j) * p(i,j), all cells at once
            hd = abs(wrap180(h - odo_h)) / step
            key = S - w * (dist + 0.5 * hd) - 1e-4 * (dist + hd)   # odometry prior + tie-break
            k = int(np.argmax(key))
            if key[k] > best_key:
                best_key, best = float(key[k]), (int(round(float(S[k]))), (int(r0[k]), int(c0[k])), h)
        return best + (len(cand) * (360 // step),)

    # ---- frontier exploration (Sect. 9.3) ---------------------------------- #
    def frontiers(self):
        unk = np.pad((self.m == UNKNOWN).astype(np.int8), 1)
        cnt = unk[:-2, 1:-1] + unk[2:, 1:-1] + unk[1:-1, :-2] + unk[1:-1, 2:]
        return (self.m == FREE) & (cnt > 0), cnt

    def plan(self):
        """BFS over known-free cells; stops at the nearest frontier layer."""
        n = self.cfg.size
        for _ in range(50):
            fmask, cnt = self.frontiers()
            fmask &= ~self.blacklist
            start = self.est_pos
            dist = np.full((n, n), -1, dtype=np.int32)
            parent = {}
            dist[start] = 0
            q = deque([start])
            best_d, cands = None, []
            while q:
                r, c = q.popleft()
                d = int(dist[r, c])
                if best_d is not None and d > best_d:
                    break
                if d > 0 and fmask[r, c]:
                    best_d = d
                    cands.append((r, c))
                for dr, dc in MOVES4:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < n and 0 <= nc < n and dist[nr, nc] < 0 and self.m[nr, nc] == FREE:
                        dist[nr, nc] = d + 1
                        parent[(nr, nc)] = (r, c)
                        q.append((nr, nc))
            if not cands:
                return None, None
            goal = max(cands, key=lambda x: int(cnt[x]))        # nearest frontier, more unknown wins ties
            self.attempts[goal] = self.attempts.get(goal, 0) + 1
            if self.attempts[goal] > 15:
                self.blacklist[goal] = True
                continue
            path, cur = [], goal
            while cur != start:
                path.append(cur); cur = parent[cur]
            return goal, path[::-1]
        return None, None

    # ---- one full SLAM iteration (Alg. 9.2 lines 1-11) --------------------- #
    def step(self) -> bool:
        if self.done:
            return False
        if self.steps >= self.max_steps:
            self.done, self.reason = True, "step limit reached"
            return False
        goal, path = self.plan()
        if goal is None:
            self.done, self.reason = True, "robot sees no frontier left (its own map is complete)"
            return False
        nxt = path[0]
        step = (nxt[0] - self.est_pos[0], nxt[1] - self.est_pos[1])
        cmd_h = HEADING_OF[step]

        # 1. move: odometry says "nxt"; reality differs (hidden from the robot)
        new_true, new_h, err_pos, dh, p_err, bumped = actuate(
            self.world, self.true_pos, step, cmd_h, self.cfg, self.rng)
        self.true_pos, self.true_h = new_true, new_h
        odo_pos, odo_h = nxt, cmd_h

        # 2. sense (from where the robot REALLY is)
        p = self.sensor.sense(self.true_pos, self.true_h)

        # 3. compare candidate poses,  4. take the best
        table, best = self.localise(odo_pos, odo_h, p)     # the book's 15 poses (always computed for Table 9.1)
        n_cand, est_pos, est_h = 15, None, None
        if not self.cfg.correct:                   # odometry-only: trust the intended pose
            best = (int(table[0, 0]) if not np.isnan(table[0, 0]) else 0, 0, 0)
        elif self.cfg.search == "global":          # every known-free cell x every heading
            g = self.localise_global(odo_pos, odo_h, p)
            if g is not None:
                S, est_pos, est_h, n_cand = g
                off = (est_pos[0] - odo_pos[0], est_pos[1] - odo_pos[1])
                hoff = int(wrap180(est_h - odo_h))
                i = POS_OFFS.index(off) if off in POS_OFFS else -1
                j = HEAD_OFFS.index(hoff) if hoff in HEAD_OFFS else -1
                best = (S, i, j) if (i >= 0 and j >= 0) else (S, -1, -1)
        if est_pos is None:
            if best is None:
                best = (0, 0, 0)
            S, i, j = best
            est_pos = (odo_pos[0] + POS_OFFS[i][0], odo_pos[1] + POS_OFFS[i][1])
            est_h = (odo_h + HEAD_OFFS[j]) % 360
        far = (max(abs(est_pos[0] - odo_pos[0]), abs(est_pos[1] - odo_pos[1])) > 1
               or abs(wrap180(est_h - odo_h)) > 15)
        self.far_corr += int(far)

        # 5. update the map at the corrected pose
        prev_map = self.m.copy()
        self.integrate(est_pos, est_h, p)

        self.steps += 1
        self.bumps += int(bumped)
        self.est_pos, self.est_h = est_pos, est_h
        self.true_path.append(self.true_pos)
        self.est_path.append(self.est_pos)
        pos_err = float(np.hypot(self.true_pos[0] - est_pos[0], self.true_pos[1] - est_pos[1]))
        head_err = abs(wrap180(self.true_h - est_h))
        self.pos_errors.append(pos_err)
        self.head_errors.append(head_err)
        self.wrong += int(pos_err > 0 or head_err > 0)
        self.err_events += int(err_pos != (0, 0) or dh != 0 or bumped)
        self.info = StepInfo(
            k=self.steps, move=HEAD_NAME[cmd_h], p_err=p_err, odo_pos=odo_pos, odo_h=odo_h,
            err_pos=err_pos, err_h=dh, bumped=bumped, true_pos=self.true_pos, true_h=self.true_h,
            table=table, best=best, est_pos=est_pos, est_h=est_h,
            corr_pos=(est_pos[0] - odo_pos[0], est_pos[1] - odo_pos[1]),
            corr_h=int(wrap180(est_h - odo_h)), pos_err=pos_err, head_err=head_err,
            prev_map=prev_map, p=p, far=far, n_cand=n_cand)
        return True

    # ---- evaluation --------------------------------------------------------- #
    def metrics(self):
        """(coverage %, map accuracy % on known cells) -- used by the live title."""
        m = self.m
        known = m != UNKNOWN
        correct = (m == OCC) == self.world.grid
        acc = 100.0 * np.count_nonzero(known & correct) / max(1, known.sum())
        free_reach = self.world.reachable & ~self.world.grid
        cov = 100.0 * np.count_nonzero((m == FREE) & free_reach) / max(1, free_reach.sum())
        return cov, acc

    def summary(self) -> dict:
        pe = np.array(self.pos_errors) if self.pos_errors else np.zeros(1)
        he = np.array(self.head_errors) if self.head_errors else np.zeros(1)
        cov, acc = self.metrics()
        m, ref = self.m, self.ref.m
        both = (m != UNKNOWN) & (ref != UNKNOWN)
        disagree = 100.0 * np.count_nonzero(both & (m != ref)) / max(1, both.sum())
        ref_known = ref != UNKNOWN
        ref_acc = 100.0 * np.count_nonzero(ref_known & ((ref == OCC) == self.world.grid)) / max(1, ref_known.sum())
        return dict(
            steps=self.steps, err_events=self.err_events, bumps=self.bumps, far_corr=self.far_corr,
            pos_rmse=float(np.sqrt(np.mean(pe ** 2))), pos_mean=float(pe.mean()), pos_max=float(pe.max()),
            pos_final=float(pe[-1]), head_mean=float(he.mean()), head_rmse=float(np.sqrt(np.mean(he ** 2))),
            pose_exact=100.0 * (1 - self.wrong / max(1, self.steps)),
            within1=100.0 * float(np.mean(pe <= 1.0)),
            coverage=cov, map_acc=acc, ref_map_acc=ref_acc, map_vs_ref=disagree,
            wrong_cells=int(np.count_nonzero((m != UNKNOWN) & ((m == OCC) != self.world.grid))))


# =========================================================================== #
# Visualisation
# =========================================================================== #
CMAP_TRUTH = ListedColormap(["white", "black"])
CMAP_EST = ListedColormap(["white", "#b5b5b5", "black"])      # -1 free, 0 unknown, +1 obstacle


def overlay(n, cells, rgba):
    img = np.zeros((n, n, 4))
    cells = np.asarray(list(cells), dtype=int).reshape(-1, 2)
    if len(cells):
        ok = (cells[:, 0] >= 0) & (cells[:, 0] < n) & (cells[:, 1] >= 0) & (cells[:, 1] < n)
        cells = cells[ok]
        img[cells[:, 0], cells[:, 1]] = rgba
    return img


def style(ax, n):
    ax.set_xlim(-.5, n - .5); ax.set_ylim(n - .5, -.5)
    step = max(1, n // 10)
    ax.tick_params(which="both", length=0, labelsize=7)
    ax.set_xticks(range(0, n, step)); ax.set_yticks(range(0, n, step))
    if n <= 40:                                    # grid lines only when cells are big enough
        ax.set_xticks(np.arange(-.5, n, 1), minor=True)
        ax.set_yticks(np.arange(-.5, n, 1), minor=True)
        ax.grid(which="minor", color="lightgray", lw=.4)


def arrow(ax, pos, heading, color, length=0.85):
    th = np.radians(heading)
    ax.annotate("", xy=(pos[1] + length * np.sin(th), pos[0] - length * np.cos(th)),
                xytext=(pos[1], pos[0]),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2, shrinkA=0, shrinkB=0))


def make_figure():
    fig = plt.figure(figsize=(19.5, 9.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.95],
                          left=0.03, right=0.995, top=0.92, bottom=0.08, wspace=0.10)
    sub = gs[0, 2].subgridspec(3, 1, height_ratios=[0.85, 1.0, 0.95], hspace=0.28)
    axes = (fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(sub[0]),
            fig.add_subplot(sub[1]), fig.add_subplot(sub[2]))
    return fig, axes


def draw(fig, axes, ex: SlamExplorer, status: str = ""):
    ax_t, ax_e, ax_tab, ax_per, ax_inf = axes
    for a in axes:
        a.clear()
    w, n, R, info = ex.world, ex.cfg.size, ex.cfg.sensor_range, ex.info
    p = info.p
    seen = p != 0
    big = n > 40                                   # scale marker sizes for large grids
    ms = 7 if big else 13
    arrow_len = 0.85 * (3 if big else 1)

    # ---------------- left: ACTUAL map ---------------- #
    tr, tc = ex.sensor.cells(info.true_pos, info.true_h)
    ax_t.imshow(w.grid.astype(int), cmap=CMAP_TRUTH, vmin=0, vmax=1, interpolation="nearest")
    ax_t.imshow(overlay(n, zip(tr[seen], tc[seen]), (1, .85, 0, .55)), interpolation="nearest")
    tp = np.array(ex.true_path, float)
    ax_t.plot(tp[:, 1], tp[:, 0], color="tab:blue", lw=0.8 if big else 1.3, alpha=.8)
    ax_t.add_patch(Circle((info.true_pos[1], info.true_pos[0]), R, fill=False, ls="--", ec="orange", lw=1.2))
    ax_t.plot(w.start[1], w.start[0], "go", ms=6 if big else 8)
    ax_t.plot(info.true_pos[1], info.true_pos[0], "o", mfc="tab:blue", mec="white", ms=ms, mew=1.2)
    arrow(ax_t, info.true_pos, info.true_h, "tab:blue", arrow_len)
    ax_t.set_title("ACTUAL map (ground truth)\nblue = true robot & path, yellow = what the sensor sees now", fontsize=10)
    ax_t.legend(handles=[Line2D([], [], marker="o", color="g", ls="", label="start"),
                         Line2D([], [], marker="o", color="tab:blue", ls="", label="true robot + heading"),
                         Patch(fc=(1, .85, 0, .55), label="sensor coverage")],
                loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=8, frameon=False)
    style(ax_t, n)

    # ---------------- middle: ESTIMATED map ---------------- #
    ax_e.imshow(ex.m, cmap=CMAP_EST, vmin=-1, vmax=1, interpolation="nearest")
    er, ec = ex.sensor.cells(info.est_pos, info.est_h)
    ax_e.imshow(overlay(n, zip(er[seen], ec[seen]), (1, .85, 0, .45)), interpolation="nearest")
    prev = info.prev_map if info.prev_map is not None else np.zeros_like(ex.m)
    new = np.argwhere((prev == UNKNOWN) & (ex.m != UNKNOWN))
    chg = np.argwhere((prev != UNKNOWN) & (prev != ex.m))
    ax_e.imshow(overlay(n, new, (0.1, .85, 0.1, .60)), interpolation="nearest")
    ax_e.imshow(overlay(n, chg, (1, 0.1, 0.1, .75)), interpolation="nearest")
    ep = np.array(ex.est_path, float)
    ax_e.plot(ep[:, 1], ep[:, 0], color="crimson", lw=0.7 if big else 1.1, ls="--", alpha=.7)
    ax_e.add_patch(Circle((info.est_pos[1], info.est_pos[0]), R, fill=False, ls="--", ec="orange", lw=1.2))
    ax_e.plot(w.start[1], w.start[0], "go", ms=6 if big else 8)
    ax_e.plot(info.true_pos[1], info.true_pos[0], "o", mfc="none", mec="tab:cyan", mew=2.0, ms=ms + 4)
    ax_e.plot(info.odo_pos[1], info.odo_pos[0], "x", color="darkorange", ms=8 if big else 11, mew=2.5)
    ax_e.plot(info.est_pos[1], info.est_pos[0], "*", color="red", mec="white", ms=ms + 4)
    arrow(ax_e, info.est_pos, info.est_h, "red", arrow_len)
    cov, acc = ex.metrics()
    ax_e.set_title(f"ESTIMATED map built by the robot (grey = unknown)\n"
                   f"step {info.k} | coverage {cov:.0f}% | map accuracy {acc:.0f}% | "
                   f"pose exact {100 * (1 - ex.wrong / max(1, ex.steps)):.0f}%", fontsize=10)
    ax_e.legend(handles=[Line2D([], [], marker="*", color="red", ls="", ms=11, label="estimated pose"),
                         Line2D([], [], marker="o", mfc="none", mec="tab:cyan", ls="", ms=10, label="true pose"),
                         Line2D([], [], marker="x", color="darkorange", ls="", label="odometry pose"),
                         Patch(fc=(0.1, .85, 0.1, .6), label="newly discovered"),
                         Patch(fc=(1, .1, .1, .75), label="cell changed"),
                         Patch(fc=(1, .85, 0, .45), label="sensed now")],
                loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=8, frameon=False)
    style(ax_e, n)

    # ---------------- right top: Table 9.1 ---------------- #
    ax_tab.axis("off")
    ax_tab.set_title(f"Table 9.1  Similarity S of the sensor-based map with the current map  (step {info.k})",
                     fontsize=10)
    tab = info.table
    ti = tj = None
    doff = (info.true_pos[0] - info.odo_pos[0], info.true_pos[1] - info.odo_pos[1])
    if doff in POS_OFFS:
        ti = POS_OFFS.index(doff)
    hoff = int(wrap180(info.true_h - info.odo_h))
    if hoff in HEAD_OFFS:
        tj = HEAD_OFFS.index(hoff)
    text, colours = [], []
    for i in range(5):
        rt, rc = [], []
        for j in range(3):
            v = tab[i, j]
            is_best = info.best is not None and (info.best[1], info.best[2]) == (i, j)
            is_true = ti == i and tj == j
            if np.isnan(v):
                rt.append("n/a"); rc.append("#e0e0e0")
                continue
            lab = f"{int(v)}"
            if is_best:
                lab += "  \u2714"
            rt.append(lab)
            rc.append("#a5d6a7" if is_best else ("#90caf9" if is_true else "white"))
        text.append(rt); colours.append(rc)
    t = ax_tab.table(cellText=text, cellColours=colours, rowLabels=POS_NAMES, colLabels=HEAD_NAMES,
                     cellLoc="center", bbox=[0.30, 0.16, 0.70, 0.74])
    t.auto_set_font_size(False); t.set_fontsize(10)
    for (r, c), cell in t.get_celld().items():
        if r == 0 or c == -1:
            cell.set_text_props(fontweight="bold")
        if r > 0 and c >= 0 and text[r - 1][c].endswith("\u2714"):
            cell.set_text_props(fontweight="bold")
    outside = info.k > 0 and info.best is not None and info.best[1] < 0
    ax_tab.text(0.0, 0.02, "green \u2714 = pose chosen by the robot (max S)   |   blue = true pose (hidden from the robot)\n"
                           "S = \u03a3 m(i,j)\u00b7p(i,j):  +1 same, \u22121 different, 0 if either cell unknown"
                + ("\nGLOBAL search chose a pose OUTSIDE these 15 poses" if outside else ""),
                fontsize=8, va="bottom", transform=ax_tab.transAxes)

    # ---------------- right middle: PERCEPTION map (field of view only) ---------------- #
    Rr = ex.cfg.sensor_range
    Z = np.full((2 * Rr + 1, 2 * Rr + 1), np.nan)
    Z[Rr - ex.sensor.A.astype(int), Rr + ex.sensor.B.astype(int)] = p
    cm = ListedColormap(["white", "#b5b5b5", "black"]); cm.set_bad("#e3e6f3")
    ax_per.imshow(np.ma.masked_invalid(Z), cmap=cm, vmin=-1, vmax=1)
    ax_per.plot(Rr, Rr, "*", color="red", mec="white", ms=15)
    ax_per.annotate("", xy=(Rr, Rr - 1.6), xytext=(Rr, Rr),
                    arrowprops=dict(arrowstyle="-|>", color="red", lw=2, shrinkA=0, shrinkB=0))
    ax_per.set_xticks(np.arange(-.5, 2 * Rr + 1, 1), minor=True)
    ax_per.set_yticks(np.arange(-.5, 2 * Rr + 1, 1), minor=True)
    ax_per.grid(which="minor", color="lightgray", lw=.4)
    ax_per.set_xticks([]); ax_per.set_yticks([])
    ax_per.set_title(f"PERCEPTION map p = sensor field of view only (robot frame, forward = up)\n"
                     f"{int(np.count_nonzero(p))} cells seen now (grey = not visible)", fontsize=9)

    # ---------------- right bottom: pose bookkeeping ---------------- #
    ax_inf.axis("off")
    ok = info.pos_err == 0 and info.head_err == 0
    fmt = lambda pos, h: f"row {pos[0]:>3}, col {pos[1]:>3}, heading {h:>3}\u00b0"
    if info.k == 0:
        txt = ("START  (pose known exactly)\n"
               f"pose : {fmt(info.true_pos, info.true_h)}\n\n"
               "Press SPACE to run / pause, n = one step.")
    else:
        S = info.best[0] if info.best else 0
        sep = "-" * 62
        srch = (f"GLOBAL {info.n_cand} poses" if ex.cfg.correct and ex.cfg.search == "global"
                else ("local 15 poses" if ex.cfg.correct else "no correction"))
        rm = np.sqrt(np.mean(np.square(ex.pos_errors)))
        txt = (
            f"STEP {info.k}   move {info.move}   error prob. this move {100 * info.p_err:.1f}%\n{sep}\n"
            f"Odometry (intended) pose: {fmt(info.odo_pos, info.odo_h)}\n"
            f"Injected error (hidden) : drow {info.err_pos[0]:+d}, dcol {info.err_pos[1]:+d}, "
            f"dhead {info.err_h:+d}\u00b0" + (" (bump)" if info.bumped else "") + "\n"
            f"True pose (hidden)      : {fmt(info.true_pos, info.true_h)}\n{sep}\n"
            f"Best pose S = {S:>3} [{srch}] -> calculated correction:\n"
            f"                          drow {info.corr_pos[0]:+d}, dcol {info.corr_pos[1]:+d}, "
            f"dhead {info.corr_h:+d}\u00b0\n"
            f"ESTIMATED pose          : {fmt(info.est_pos, info.est_h)}\n"
            f"Estimation error        : {info.pos_err:.2f} cells, {info.head_err:.0f}\u00b0  "
            + ("exact \u2714" if ok else "residual \u2718") + f"\n{sep}\n"
            f"Moves {ex.steps} | with pose error {ex.err_events} | "
            f"pose exact {100 * (1 - ex.wrong / max(1, ex.steps)):.0f}%\n"
            f"Pos RMSE {rm:.3f} cells | mean heading err {np.mean(ex.head_errors):.2f}\u00b0")
    ax_inf.text(0.0, 0.98, txt, va="top", ha="left", family="monospace", fontsize=8.4,
                transform=ax_inf.transAxes)
    if status:
        ax_inf.text(0.0, 0.0, status, va="bottom", fontsize=9.5, fontweight="bold", color="darkgreen",
                    transform=ax_inf.transAxes)

    fig.suptitle(f"Grid SLAM {n}x{n} \u2013 Elements of Robotics, Ch. 9: test 15 poses, pick max similarity, "
                 "correct pose, update map", fontsize=12, fontweight="bold")
    fig.canvas.draw_idle()


def print_table(info: StepInfo) -> None:
    print(f"\nTable 9.1 - step {info.k}")
    print(f"{'':<20}" + "".join(f"{h.replace(chr(10), ' '):>22}" for h in HEAD_NAMES))
    for i, name in enumerate(POS_NAMES):
        row = "".join(f"{('n/a' if np.isnan(v) else int(v)):>22}" for v in info.table[i])
        print(f"{name:<20}{row}")
    if info.best and info.best[1] >= 0:
        print(f"-> best: {POS_NAMES[info.best[1]]}, {HEAD_NAMES[info.best[2]].replace(chr(10), ' ')}  (S = {info.best[0]})")
    elif info.best:
        print(f"-> best pose found by the global search lies outside this table (S = {info.best[0]}, "
              f"correction {info.corr_pos}, {info.corr_h:+d} deg)")


# =========================================================================== #
# Sweep: odometry-only vs SLAM correction over error levels and seeds
# =========================================================================== #
def run_once(cfg: Config) -> dict:
    world = World(cfg, np.random.default_rng(cfg.seed))
    ex = SlamExplorer(cfg, world)
    while ex.step():
        pass
    return ex.summary()


def sweep(a) -> None:
    levels = [0.10, 0.20, 0.40]
    keys = ["pos_rmse", "head_mean", "pose_exact", "within1", "map_acc", "map_vs_ref", "coverage", "steps"]
    rows = []
    print(f"Sweep on {a.sweep_size}x{a.sweep_size}, {a.sweep_seeds} seeds per row, "
          f"slip<={a.slip_max}, head<={a.head_max}, big_frac={a.big_frac}, sensor noise={a.sensor_noise}\n")
    hdr = (f"{'correction':<11}{'err<=':>6}{'posRMSE':>9}{'headErr':>9}{'exact%':>8}{'<=1cell%':>10}"
           f"{'mapAcc%':>9}{'map-vs-ref%':>13}{'cov%':>7}{'steps':>8}")
    print(hdr); print("-" * len(hdr))
    for mode in ("odometry", "local", "global"):
        correct = mode != "odometry"
        for emax in levels:
            res = []
            for s in range(a.sweep_seeds):
                cfg = Config(size=a.sweep_size, density=a.density, sensor_range=a.rng_,
                             err_min=emax / 2, err_max=emax, sensor_noise=a.sensor_noise,
                             slip_max=a.slip_max, head_max=a.head_max, big_frac=a.big_frac,
                             correct=correct, search="local" if mode == "odometry" else mode,
                             heading_step=a.heading_step, search_radius=a.search_radius,
                             prior_weight=a.prior_weight, seed=s, max_steps=a.max_steps)
                res.append(run_once(cfg))
            mean = {k: float(np.mean([r[k] for r in res])) for k in keys}
            print(f"{mode:<11}{emax:>6.2f}{mean['pos_rmse']:>9.2f}"
                  f"{mean['head_mean']:>9.1f}{mean['pose_exact']:>8.1f}{mean['within1']:>10.1f}"
                  f"{mean['map_acc']:>9.1f}{mean['map_vs_ref']:>13.1f}{mean['coverage']:>7.1f}{mean['steps']:>8.0f}")
            rows.append(dict(correction=mode, err_max=emax, **mean))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader(); wr.writerows(rows)
        print(f"\nsaved {a.csv}")


# =========================================================================== #
# Entry point
# =========================================================================== #
def main():
    ap = argparse.ArgumentParser(description="Grid SLAM exploration (Elements of Robotics, Ch. 9)")
    ap.add_argument("-n", "--size", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--density", type=float, default=0.18, help="obstacle fraction of interior cells")
    ap.add_argument("--range", type=int, default=3, dest="rng_", help="sensor range in cells (book: 5)")
    ap.add_argument("--sensor-noise", type=float, default=0.02, help="prob. a sensed cell is wrong")
    ap.add_argument("--slip-max", type=int, default=2, help="max position slip in cells (1 = book-size errors)")
    ap.add_argument("--head-max", type=int, default=45, help="max heading error in deg (15 = book-size errors)")
    ap.add_argument("--big-frac", type=float, default=0.10, help="how often an error is larger than book size")
    ap.add_argument("--no-correction", action="store_true", help="odometry only, no SLAM correction")
    ap.add_argument("--search", choices=["global", "local"], default="global",
                    help="global = compare every known-free cell x all headings, local = book's 15 poses")
    ap.add_argument("--heading-step", type=int, default=15, help="heading resolution of the global search (deg)")
    ap.add_argument("--prior-weight", type=float, default=1.0,
                    help="global search: S penalty per cell / per 30 deg away from odometry (0 = pure similarity)")
    ap.add_argument("--search-radius", type=int, default=0,
                    help="global search only: 0 = whole grid, k = cells within k of odometry (faster)")
    ap.add_argument("--err-min", type=float, default=0.10)
    ap.add_argument("--err-max", type=float, default=0.20)
    ap.add_argument("--delay", type=float, default=0.15, help="seconds between redraws (live)")
    ap.add_argument("--draw-every", type=int, default=1, help="live mode: redraw every k steps")
    ap.add_argument("--print-every", type=int, default=10, help="console log every k steps")
    ap.add_argument("--paused", action="store_true", help="start paused (use 'n' to step)")
    ap.add_argument("--no-live", action="store_true", help="run to the end, show only the result")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--verbose", action="store_true", help="print Table 9.1 and every step")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--save", default="slam_result.png")
    ap.add_argument("--sweep", action="store_true", help="odometry-only vs SLAM comparison table")
    ap.add_argument("--sweep-size", type=int, default=30, help="grid size used for the sweep")
    ap.add_argument("--sweep-seeds", type=int, default=5)
    ap.add_argument("--csv", default=None, help="save sweep results to this csv")
    a = ap.parse_args()

    if a.sweep:
        sweep(a)
        return

    cfg = Config(size=a.size, density=a.density, sensor_range=a.rng_, err_min=a.err_min,
                 err_max=a.err_max, sensor_noise=a.sensor_noise, slip_max=a.slip_max,
                 head_max=a.head_max, correct=not a.no_correction, big_frac=a.big_frac,
                 search=a.search, heading_step=a.heading_step, search_radius=a.search_radius,
                 prior_weight=a.prior_weight, seed=a.seed, max_steps=a.max_steps)
    world = World(cfg, np.random.default_rng(cfg.seed))
    ex = SlamExplorer(cfg, world)
    print(f"World {cfg.size}x{cfg.size} | obstacles {world.grid.sum()} cells | start {world.start} | "
          f"sensor radius {cfg.sensor_range} | noise {cfg.sensor_noise:.0%} | pose error prob. "
          f"{cfg.err_min:.0%}-{cfg.err_max:.0%} per move, up to {cfg.slip_max} cells / {cfg.head_max} deg | "
          f"SLAM correction {('ON, ' + cfg.search + ' search') if cfg.correct else 'OFF'}")

    live = not (a.no_live or a.no_show)
    fig = axes = None
    if not a.no_show or a.save:
        if a.no_show:
            plt.switch_backend("Agg")
        fig, axes = make_figure()

    def report(force=False):
        i = ex.info
        if not (force or a.verbose or i.k % a.print_every == 0):
            return
        print(f"step {i.k:>5} {i.move:<5} err(inj) d=({i.err_pos[0]:+d},{i.err_pos[1]:+d}) "
              f"h={i.err_h:+3d} | odo {i.odo_pos} -> est {i.est_pos} h={i.est_h:>3} | "
              f"true {i.true_pos} h={i.true_h:>3} | S={i.best[0] if i.best else 0}")
        if a.verbose:
            print_table(i)

    t0 = time.time()
    if live:
        state = dict(paused=a.paused, once=False, delay=a.delay)
        for k in ("keymap.save", "keymap.back", "keymap.forward", "keymap.all_axes", "keymap.fullscreen",
                  "keymap.grid", "keymap.xscale", "keymap.yscale", "keymap.pan", "keymap.zoom"):
            if k in plt.rcParams:
                plt.rcParams[k] = []

        def on_key(ev):
            if ev.key == " ":
                state["paused"] = not state["paused"]
            elif ev.key == "n":
                state["once"] = True
            elif ev.key in ("+", "="):
                state["delay"] = max(0.001, state["delay"] / 1.5)
            elif ev.key in ("-", "_"):
                state["delay"] = min(3.0, state["delay"] * 1.5)
            elif ev.key == "p":
                fig.savefig(a.save, dpi=120); print(f"saved {a.save}")

        fig.canvas.mpl_connect("key_press_event", on_key)
        plt.ion()
        draw(fig, axes, ex)
        plt.show(block=False)
        while plt.fignum_exists(fig.number) and not ex.done:
            if state["paused"] and not state["once"]:
                plt.pause(0.05)
                continue
            batch = 1 if state["once"] else max(1, a.draw_every)
            state["once"] = False
            for _ in range(batch):
                if not ex.step():
                    break
                report()
            draw(fig, axes, ex)
            plt.pause(state["delay"])
    else:
        while ex.step():
            report()

    s = ex.summary()
    print(f"\nFinished: {ex.reason or 'window closed'}  ({time.time() - t0:.1f} s)")
    print(f"moves {s['steps']} | moves with pose error {s['err_events']} | bumps {s['bumps']}")
    print("--- POSE quality (what SLAM correction controls) ---")
    print(f"position error: RMSE {s['pos_rmse']:.3f} | mean {s['pos_mean']:.3f} | max {s['pos_max']:.1f} | "
          f"final drift {s['pos_final']:.2f} cells")
    print(f"heading error : mean {s['head_mean']:.2f} deg | RMSE {s['head_rmse']:.2f} deg")
    print(f"pose exactly right {s['pose_exact']:.1f}% of steps | within 1 cell {s['within1']:.1f}%")
    print(f"corrections outside the book's 15-pose window: {s['far_corr']} of {s['steps']} steps")
    print("--- MAP quality ---")
    print(f"coverage {s['coverage']:.1f}% | map accuracy vs ground truth {s['map_acc']:.1f}% "
          f"({s['wrong_cells']} wrong cells)")
    print(f"reference map (true poses, same sensor) accuracy {s['ref_map_acc']:.1f}% | "
          f"robot map differs from reference in {s['map_vs_ref']:.1f}% of shared known cells "
          f"(= error caused by localisation)")

    if fig is not None and (not live or plt.fignum_exists(fig.number)):
        draw(fig, axes, ex, status=f"DONE - {ex.reason}\ncoverage {s['coverage']:.0f}% | "
                                   f"map accuracy {s['map_acc']:.0f}% | pos RMSE {s['pos_rmse']:.2f}")
        fig.savefig(a.save, dpi=120)
        print(f"saved {a.save}")
        if not a.no_show:
            plt.ioff()
            plt.show()


if __name__ == "__main__":
    main()
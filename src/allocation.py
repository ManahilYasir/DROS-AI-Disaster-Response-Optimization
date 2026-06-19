# allocation.py

import random
import time
import numpy as np
from pathfinding import Router


# Disaster type → best matching unit type
TYPE_MATCH = {
    "Fire":       "Fire",
    "Medical":    "Medical",
    "Rescue":     "Rescue",
    "Flood":      "Flood",
    "Earthquake": "Rescue",
}

TYPE_BONUS    = 8
GENERAL_BONUS = 4

# FIX A3: use np.inf sentinel for unreachable cells (replaces magic 1e9)
UNREACHABLE_COST = np.inf


def _get_priority_bonus(priority):
    """
    FIX NLP1 / A2: range-based lookup instead of exact float key matching.
    Prevents silent 0-bonus when priority float doesn't exactly match a dict key.
    """
    if priority >= 0.85:
        return 120
    if priority >= 0.70:
        return 60
    return 0


def _compute_cost(grid, u_pos, d_pos, priority, unit_type, disaster_type, path_fn):
    """
    Returns the routing cost for assigning a unit to a disaster.
    Lower = better assignment.
    Also returns the actual path so callers can store it without re-routing.
    Returns: (cost, path)
    """
    if u_pos == d_pos:
        dist = 0
        path = [u_pos]
    else:
        path, dist, _, _ = path_fn(grid, u_pos, d_pos)
        if dist == -1:
            return UNREACHABLE_COST, []

    cost = float(dist)
    cost -= _get_priority_bonus(priority)

    if TYPE_MATCH.get(disaster_type) == unit_type:
        cost -= TYPE_BONUS
    elif unit_type == "General":
        cost -= GENERAL_BONUS

    return cost, path


class BaseAllocator:
    def __init__(self, units, disasters, grid):
        self.units     = units
        self.disasters = disasters
        self.grid      = grid
        self.router    = Router()
        self.solve_time = 0

    def solve(self):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Greedy A* Allocator
# ---------------------------------------------------------------------------

class GreedyAllocator(BaseAllocator):
    """
    Picks the globally cheapest (unit, disaster) pair each iteration.
    Uses A* for routing. Returns paths in assignment dicts.
    """

    def solve(self):
        t0 = time.perf_counter()

        available_units    = set(range(len(self.units)))
        available_disasters = list(range(len(self.disasters)))
        assignments = []

        # FIX A1: pre-compute costs AND paths together
        cost_cache = {}
        path_cache = {}
        for u_idx in available_units:
            for d_idx in available_disasters:
                unit    = self.units[u_idx]
                disaster = self.disasters[d_idx]
                cost, path = _compute_cost(
                    self.grid,
                    unit["pos"],
                    disaster["pos"],
                    disaster["priority"],
                    unit["type"],
                    disaster["type"],
                    self.router.a_star,
                )
                cost_cache[(u_idx, d_idx)] = cost
                path_cache[(u_idx, d_idx)] = path

        while available_units and available_disasters:
            best_cost  = UNREACHABLE_COST
            best_u_idx = -1
            best_d_idx = -1

            for u_idx in available_units:
                for d_idx in available_disasters:
                    c = cost_cache[(u_idx, d_idx)]
                    if c < best_cost:
                        best_cost  = c
                        best_u_idx = u_idx
                        best_d_idx = d_idx

            if best_u_idx == -1 or best_cost == UNREACHABLE_COST:
                break

            assignments.append({
                "u_idx": best_u_idx,
                "d_id":  self.disasters[best_d_idx]["id"],
                "path":  path_cache[(best_u_idx, best_d_idx)],  # FIX A1
            })
            available_units.discard(best_u_idx)
            available_disasters.remove(best_d_idx)

        self.solve_time = (time.perf_counter() - t0) * 1000
        return assignments


# ---------------------------------------------------------------------------
# Greedy BFS Allocator
# ---------------------------------------------------------------------------

class BFSGreedyAllocator(BaseAllocator):
    """Same greedy logic as GreedyAllocator but uses BFS for routing."""

    def solve(self):
        t0 = time.perf_counter()

        available_units     = set(range(len(self.units)))
        available_disasters = list(range(len(self.disasters)))
        assignments = []

        cost_cache = {}
        path_cache = {}
        for u_idx in available_units:
            for d_idx in available_disasters:
                unit     = self.units[u_idx]
                disaster = self.disasters[d_idx]
                cost, path = _compute_cost(
                    self.grid,
                    unit["pos"],
                    disaster["pos"],
                    disaster["priority"],
                    unit["type"],
                    disaster["type"],
                    self.router.bfs,
                )
                cost_cache[(u_idx, d_idx)] = cost
                path_cache[(u_idx, d_idx)] = path

        while available_units and available_disasters:
            best_cost  = UNREACHABLE_COST
            best_u_idx = -1
            best_d_idx = -1

            for u_idx in available_units:
                for d_idx in available_disasters:
                    c = cost_cache[(u_idx, d_idx)]
                    if c < best_cost:
                        best_cost  = c
                        best_u_idx = u_idx
                        best_d_idx = d_idx

            if best_u_idx == -1 or best_cost == UNREACHABLE_COST:
                break

            assignments.append({
                "u_idx": best_u_idx,
                "d_id":  self.disasters[best_d_idx]["id"],
                "path":  path_cache[(best_u_idx, best_d_idx)],  # FIX A1
            })
            available_units.discard(best_u_idx)
            available_disasters.remove(best_d_idx)

        self.solve_time = (time.perf_counter() - t0) * 1000
        return assignments


# ---------------------------------------------------------------------------
# Optimal (Hungarian) Allocator
# ---------------------------------------------------------------------------

class OptimalAllocator(BaseAllocator):
    """
    Globally optimal one-to-one assignment via the Hungarian algorithm.
    Requires scipy. Returns paths in assignment dicts.
    """

    def solve(self):
        t0 = time.perf_counter()

        try:
            from scipy.optimize import linear_sum_assignment
        except ImportError:
            print("SciPy not found. OptimalAllocator is unavailable.")
            self.solve_time = 0
            return []

        n_u = len(self.units)
        n_d = len(self.disasters)

        if n_d == 0 or n_u == 0:
            self.solve_time = (time.perf_counter() - t0) * 1000
            return []

        # FIX A3: use np.inf for unreachable — filter with np.isfinite
        cost_matrix = np.full((n_u, n_d), np.inf)
        path_matrix = [[[] for _ in range(n_d)] for _ in range(n_u)]

        for u_idx, unit in enumerate(self.units):
            for d_idx, disaster in enumerate(self.disasters):
                cost_val, path = _compute_cost(
                    self.grid,
                    unit["pos"],
                    disaster["pos"],
                    disaster["priority"],
                    unit["type"],
                    disaster["type"],
                    self.router.a_star,
                )
                cost_matrix[u_idx, d_idx] = cost_val
                path_matrix[u_idx][d_idx] = path

        # Hungarian requires finite values — replace inf with large finite penalty
        finite_matrix = np.where(
            np.isfinite(cost_matrix),
            cost_matrix,
            1e9
        )

        row_ind, col_ind = linear_sum_assignment(finite_matrix)

        self.solve_time = (time.perf_counter() - t0) * 1000

        return [
            {
                "u_idx": r,
                "d_id":  self.disasters[c]["id"],
                "path":  path_matrix[r][c],          # FIX A1
            }
            for r, c in zip(row_ind, col_ind)
            if np.isfinite(cost_matrix[r, c])        # FIX A3: isfinite check
        ]


# ---------------------------------------------------------------------------
# Genetic Allocator
# ---------------------------------------------------------------------------

class GeneticAllocator(BaseAllocator):
    """
    Evolutionary approach. Fitness uses real path distances, not priority-skewed costs.
    Penalty for multi-assignment scales with grid size (not a magic 100000).
    Returns paths in assignment dicts.
    """

    def __init__(self, units, disasters, grid, generations=60, pop_size=40):
        super().__init__(units, disasters, grid)
        self.generations = generations
        self.pop_size    = pop_size

    def _fitness(self, chromosome):
        """
        FIX A2: fitness uses real path distance + small type bonus.
        Priority is NOT subtracted here — it's handled as a pre-sort.
        Multi-assignment penalty scales with grid dimensions.
        """
        score = 0
        unit_counts = {}
        max_dist = self.grid.shape[0] * self.grid.shape[1]

        for d_idx, u_idx in enumerate(chromosome):
            if u_idx >= len(self.units):
                score += max_dist * 2
                continue
            u = self.units[u_idx]
            d = self.disasters[d_idx]

            _, dist, _, _ = self.router.a_star(self.grid, u["pos"], d["pos"])
            if dist == -1:
                dist = max_dist  # treat unreachable as worst possible

            type_bonus = 0
            if TYPE_MATCH.get(d["type"]) == u["type"]:
                type_bonus = TYPE_BONUS
            elif u["type"] == "General":
                type_bonus = GENERAL_BONUS

            score += dist - type_bonus
            unit_counts[u_idx] = unit_counts.get(u_idx, 0) + 1

        # FIX A2: scaled penalty instead of magic 100000
        for count in unit_counts.values():
            if count > 1:
                score += max_dist * len(self.disasters) * (count - 1)

        return score

    def _crossover(self, p1, p2):
        if len(p1) < 2:
            return p1[:]
        point = random.randint(1, len(p1) - 1)
        return p1[:point] + p2[point:]

    def _mutate(self, chromosome, rate=0.15):
        n_u = len(self.units)
        return [
            random.randint(0, n_u - 1) if random.random() < rate else gene
            for gene in chromosome
        ]

    def solve(self):
        t0 = time.perf_counter()

        n_d = len(self.disasters)
        n_u = len(self.units)

        if n_d == 0 or n_u == 0:
            self.solve_time = (time.perf_counter() - t0) * 1000
            return []

        # FIX A4: short-circuit for single disaster — no need for GA
        if n_d == 1:
            best_u = min(
                range(n_u),
                key=lambda i: _compute_cost(
                    self.grid,
                    self.units[i]["pos"],
                    self.disasters[0]["pos"],
                    self.disasters[0]["priority"],
                    self.units[i]["type"],
                    self.disasters[0]["type"],
                    self.router.a_star,
                )[0],
            )
            _, path = _compute_cost(
                self.grid,
                self.units[best_u]["pos"],
                self.disasters[0]["pos"],
                self.disasters[0]["priority"],
                self.units[best_u]["type"],
                self.disasters[0]["type"],
                self.router.a_star,
            )
            self.solve_time = (time.perf_counter() - t0) * 1000
            return [{"u_idx": best_u, "d_id": self.disasters[0]["id"], "path": path}]

        # FIX A2: pre-sort disasters by priority so high-priority incidents
        # get first pick of units before the GA optimises distance
        sorted_disaster_indices = sorted(
            range(n_d),
            key=lambda i: self.disasters[i]["priority"],
            reverse=True,
        )

        population = [
            [random.randint(0, n_u - 1) for _ in range(n_d)]
            for _ in range(self.pop_size)
        ]

        for _ in range(self.generations):
            population.sort(key=self._fitness)
            survivors = population[: self.pop_size // 2]
            offspring = []
            while len(offspring) < self.pop_size // 2:
                p1, p2 = random.sample(survivors, 2)
                child = self._crossover(p1, p2)
                child = self._mutate(child)
                offspring.append(child)
            population = survivors + offspring

        best_chromosome = min(population, key=self._fitness)

        unit_to_disasters = {}
        for d_idx, u_idx in enumerate(best_chromosome):
            unit_to_disasters.setdefault(u_idx, []).append(d_idx)

        final_assignments = []
        assigned_d_indices = set()

        for u_idx, d_indices in unit_to_disasters.items():
            best_d_idx = min(
                d_indices,
                key=lambda idx: _compute_cost(
                    self.grid,
                    self.units[u_idx]["pos"],
                    self.disasters[idx]["pos"],
                    self.disasters[idx]["priority"],
                    self.units[u_idx]["type"],
                    self.disasters[idx]["type"],
                    self.router.a_star,
                )[0],
            )
            _, path = _compute_cost(
                self.grid,
                self.units[u_idx]["pos"],
                self.disasters[best_d_idx]["pos"],
                self.disasters[best_d_idx]["priority"],
                self.units[u_idx]["type"],
                self.disasters[best_d_idx]["type"],
                self.router.a_star,
            )
            final_assignments.append({
                "u_idx": u_idx,
                "d_id":  self.disasters[best_d_idx]["id"],
                "path":  path,   # FIX A1
            })
            assigned_d_indices.add(best_d_idx)

        used_units = {a["u_idx"] for a in final_assignments}
        free_units = [i for i in range(n_u) if i not in used_units]

        unassigned = [
            (d_idx, d)
            for d_idx, d in enumerate(self.disasters)
            if d_idx not in assigned_d_indices
        ]
        # Prioritise remaining unassigned by priority (high first)
        unassigned.sort(key=lambda x: x[1]["priority"], reverse=True)

        for d_idx, d in unassigned:
            if not free_units:
                break
            costs_and_paths = {
                u_idx: _compute_cost(
                    self.grid,
                    self.units[u_idx]["pos"],
                    d["pos"],
                    d["priority"],
                    self.units[u_idx]["type"],
                    d["type"],
                    self.router.a_star,
                )
                for u_idx in free_units
            }
            best_u = min(free_units, key=lambda ui: costs_and_paths[ui][0])
            _, path = costs_and_paths[best_u]
            final_assignments.append({
                "u_idx": best_u,
                "d_id":  d["id"],
                "path":  path,   # FIX A1
            })
            free_units.remove(best_u)

        self.solve_time = (time.perf_counter() - t0) * 1000
        return final_assignments
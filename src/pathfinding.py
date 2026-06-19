import heapq
import time
from collections import deque

class Router:
    @staticmethod
    def bfs(grid, start, goal):
        rows, cols = grid.shape
        if not (0 <= start[0] < rows and 0 <= start[1] < cols and 0 <= goal[0] < rows and 0 <= goal[1] < cols and grid[start[0], start[1]] == 0 and grid[goal[0], goal[1]] == 0):
            return [], -1, 0.0, 0
        t0 = time.perf_counter()
        if start == goal:
            return [start], 0, (time.perf_counter() - t0) * 1000, 0
        queue = deque([start])
        came_from = {start: None}
        expansions = 0
        while queue:
            curr = queue.popleft()
            expansions += 1
            for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nxt = (curr[0] + dr, curr[1] + dc)
                if (0 <= nxt[0] < rows and 0 <= nxt[1] < cols and grid[nxt[0], nxt[1]] == 0 and nxt not in came_from):
                    came_from[nxt] = curr
                    if nxt == goal:
                        path = []
                        node = goal
                        while node is not None:
                            path.append(node)
                            node = came_from[node]
                        path.reverse()
                        elapsed = (time.perf_counter() - t0) * 1000
                        return path, len(path) - 1, elapsed, expansions
                    queue.append(nxt)
        elapsed = (time.perf_counter() - t0) * 1000
        return [], -1, elapsed, expansions

    @staticmethod
    def a_star(grid, start, goal):
        rows, cols = grid.shape
        if not (0 <= start[0] < rows and 0 <= start[1] < cols and 0 <= goal[0] < rows and 0 <= goal[1] < cols and grid[start[0], start[1]] == 0 and grid[goal[0], goal[1]] == 0):
            return [], -1, 0.0, 0
        t0 = time.perf_counter()
        if start == goal:
            return [start], 0, (time.perf_counter() - t0) * 1000, 0
        pq = [(0, start)]
        came_from = {start: None}
        g_score = {start: 0}
        closed = set()
        expansions = 0
        while pq:
            _, curr = heapq.heappop(pq)
            if curr in closed:
                continue
            closed.add(curr)
            expansions += 1
            if curr == goal:
                path = []
                node = curr
                while node is not None:
                    path.append(node)
                    node = came_from[node]
                path.reverse()
                elapsed = (time.perf_counter() - t0) * 1000
                return path, len(path) - 1, elapsed, expansions
            for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nxt = (curr[0] + dr, curr[1] + dc)
                if (0 <= nxt[0] < rows and 0 <= nxt[1] < cols and grid[nxt[0], nxt[1]] == 0 and nxt not in closed):
                    new_g = g_score[curr] + 1
                    if nxt not in g_score or new_g < g_score[nxt]:
                        g_score[nxt] = new_g
                        h = abs(nxt[0] - goal[0]) + abs(nxt[1] - goal[1])
                        heapq.heappush(pq, (new_g + h, nxt))
                        came_from[nxt] = curr
        elapsed = (time.perf_counter() - t0) * 1000
        return [], -1, elapsed, expansions

#!/usr/bin/env python3
"""
Crazyflie Autonomous Grid Navigation using A* Path Planning

This script demonstrates autonomous navigation of a Crazyflie drone
using a grid-based A* path planning algorithm.

Features:
- A* path planning on a predefined grid
- Grid-to-world coordinate conversion
- Step-by-step waypoint following
- Dry-run mode for testing without hardware
"""

from __future__ import annotations
import time
import math
import heapq
import argparse
import logging
from typing import Tuple, List, Dict, Set
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================
GRID_SIZE = 16
GRID_CELL_SIZE = 0.10   # meters
FLIGHT_HEIGHT = 0.20
CELL_TOLERANCE = 0.05

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ============================================================
# A* PATHFINDER
# ============================================================
class AStarPathfinder:
    """
    Implements A* path planning on a 2D grid.
    """

    def __init__(self, grid_size: int):
        self.grid_size = grid_size
        self.obstacles: Set[Tuple[int, int]] = set()

    def set_obstacles(self, obstacles: List[Tuple[int, int]]):
        self.obstacles = set(obstacles)

    def heuristic(self, a: Tuple[int, int], b: Tuple[int, int]) -> int:
        """Manhattan distance heuristic"""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def neighbors(self, node: Tuple[int, int]) -> List[Tuple[int, int]]:
        r, c = node
        result = []
        for dr, dc in [(1,0), (-1,0), (0,1), (0,-1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                if (nr, nc) not in self.obstacles:
                    result.append((nr, nc))
        return result

    def find_path(self, start: Tuple[int,int], goal: Tuple[int,int]) -> List[Tuple[int,int]]:
        open_set = []
        heapq.heappush(open_set, (0, start))
        came_from: Dict[Tuple[int,int], Tuple[int,int]] = {}
        g_score = {start: 0}

        while open_set:
            _, current = heapq.heappop(open_set)

            if current == goal:
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                return path[::-1]

            for nxt in self.neighbors(current):
                tentative = g_score[current] + 1
                if nxt not in g_score or tentative < g_score[nxt]:
                    came_from[nxt] = current
                    g_score[nxt] = tentative
                    f = tentative + self.heuristic(nxt, goal)
                    heapq.heappush(open_set, (f, nxt))

        return []

# ============================================================
# MAP DEFINITION
# ============================================================
def scenario_default(grid_size=16) -> np.ndarray:
    """
    Grid definition:
    0 = free cell
    1 = obstacle
    """
    m = np.ones((grid_size, grid_size), dtype=np.uint8)

    # Vertical corridors
    m[1:14, 1] = 0
    m[1:14, 14] = 0

    # Horizontal corridors (connected)
    m[1, 2:14] = 0
    m[7, 2:13] = 0
    m[11, 2:13] = 0
    m[14, 2:13] = 0

    return m

def build_map():
    grid = scenario_default(GRID_SIZE)
    obstacles = [(r, c) for r in range(GRID_SIZE)
                         for c in range(GRID_SIZE)
                         if grid[r, c] == 1]

    return {
        "grid": grid,
        "obstacles": obstacles,
        "start": (1, 1),
        "goal": (1, 14)
    }

# ============================================================
# ASCII MAP DISPLAY (FOR REPORT / DEBUGGING)
# ============================================================
def print_ascii_map(grid, path=None):
    """
    Prints the grid to the terminal.
    # = free path
    . = obstacle
    """
    path = set(path) if path else set()

    print("\nMAP LEGEND: # = free, . = obstacle, * = path\n")
    for r in range(grid.shape[0]):
        row_str = ""
        for c in range(grid.shape[1]):
            if (r, c) in path:
                row_str += "*"
            elif grid[r, c] == 0:
                row_str += "#"
            else:
                row_str += "."
        print(row_str)
    print()

# ============================================================
# DRY-RUN CONTROLLER
# ============================================================
class CrazyflieController:
    """
    Dry-run controller that simulates movement.
    """

    def connect_and_takeoff(self):
        logger.info("DRY MODE: No hardware connection")

    def move_to_cell(self, cell: Tuple[int,int]):
        x = cell[1] * GRID_CELL_SIZE
        y = cell[0] * GRID_CELL_SIZE
        logger.info(f"DRY → Move to {cell} -> ({x:.2f}, {y:.2f})")
        time.sleep(0.1)
        return True

    def land(self):
        logger.info("DRY MODE: Landing")

# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry", action="store_true", help="Run without drone")
    args = parser.parse_args()

    data = build_map()

    planner = AStarPathfinder(GRID_SIZE)
    planner.set_obstacles(data["obstacles"])
    path = planner.find_path(data["start"], data["goal"])

    if not path:
        logger.error("No path found")
        return

    logger.info(f"Path found with {len(path)} steps")

    # Show map and path
    print_ascii_map(data["grid"], path)

    # Execute (dry-run)
    cf = CrazyflieController()
    cf.connect_and_takeoff()

    for cell in path:
        cf.move_to_cell(cell)

    cf.land()
    logger.info("Mission complete")

if __name__ == "__main__":
    main()

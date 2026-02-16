#!/usr/bin/env python3
"""
FINAL CRAZYFLIE GRID EXPLORER + A* PATH FOLLOWING

Pipeline:
1. Take off from starting position 
2. Explore grid cell-by-cell with DFS
   - Move to cell
   - Read shutter
   - Mark WHITE/BLACK
3. Use FIXED GOAL from assignment map
4. Run A* on *discovered* grid
5. Fly the optimal path from start → GOAL
6. Land

Designed for:
- Lighthouse positioning
- Flow Deck shutter-based black/white detection
"""

import time
import math
import heapq
import logging
import argparse
import numpy as np
from threading import Lock

# -------------------------
# Crazyflie imports
# -------------------------
try:
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from cflib.crazyflie.log import LogConfig
    from cflib.positioning.position_hl_commander import PositionHlCommander
    from cflib.utils import uri_helper
    HW = True
except:
    HW = False
    class uri_helper:
        @staticmethod
        def uri_from_env(default=None): return default

# -------------------------
# Settings
# -------------------------
DEFAULT_URI = uri_helper.uri_from_env("radio://0/30/2M/EE5C21CF29")

GRID_SIZE = 0.10
FLIGHT_HEIGHT = 0.15
SHUTTER_THRESHOLD = 2300      # threshold used to determine black/white
CELL_REACH_TOL = 0.08
MOVE_TIMEOUT = 5.0

WHITE = "white"
BLACK = "black"
UNKNOWN = "unknown"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("FINAL")

# -------------------------
# FIXED GOAL FROM ASSIGNMENT (YOU MUST UPDATE THIS)
# -------------------------
GOAL_CELL = (12, 15)   # <--- CHANGE TO MATCH YOUR ASSIGNMENT MAP


# -------------------------
# Coordinate helpers
# -------------------------
# Converts the grid cell (row, col) into physical world XY coordinates
# this is due to the fact that the drone flies using cm not grid indices
def cell_to_world(origin_xy, cell):
    r, c = cell
    return origin_xy + np.array([c * GRID_SIZE, r * GRID_SIZE])


# -------------------------
# A* Pathfinding
# -------------------------
def a_star(grid, start, goal):
    """
    grid is a dict: (r,c) -> WHITE / BLACK / UNKNOWN
    start, goal: tuples
    """

    # discovers the grid (checks if it is black or white)
    # this function here returns the 4 adjacent cells: up, down, left, right
    # on the condition that the neighbour exists and is white
    def neighbors(cell):
        r, c = cell
        for dr, dc in [(1,0),(-1,0),(0,1),(0,-1)]:
            nb = (r+dr, c+dc)
            if nb in grid and grid[nb] == WHITE:
                yield nb

    # Known as the Manhattan distance which predicts how close it is to the goal
    def heuristic(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    # priority queue, which aims to expand on the most promising cell
    frontier = []
    heapq.heappush(frontier, (0, start))
    came = {start: None}
    g = {start: 0}

    while frontier:
        _, current = heapq.heappop(frontier)

        if current == goal:
            # reconstruct final path
            path = []
            node = current
            while node:
                path.append(node)
                node = came[node]
            return path[::-1]

        for nb in neighbors(current):
            new_cost = g[current] + 1
            if nb not in g or new_cost < g[nb]:
                g[nb] = new_cost
                pr = new_cost + heuristic(nb, goal)
                heapq.heappush(frontier, (pr, nb))
                came[nb] = current

    return None


# -------------------------
# Final integrated class
# -------------------------
# Sets up all internal variables
class DroneExplorer:
    def __init__(self, uri, dry=False):
        self.uri = uri
        self.dry = dry or not HW

        self.current_pos = np.zeros(3)
        self.shutter = 9999
        self.pos_lock = Lock()
        self.shutter_lock = Lock()

        self.grid = {}     # (r,c) -> WHITE or BLACK
        self.visited = set()

        if HW and not self.dry:
            cflib.crtp.init_drivers()

        self.scf = None
        self.pc = None

    # ----------
    # LOG CALLBACK
    # ----------
    # Log callback for the Crazyflie 
    def _log_cb(self, ts, data, logconf):
        with self.pos_lock:
            self.current_pos = np.array([
                # sets the drone's position
                float(data["stateEstimate.x"]),
                float(data["stateEstimate.y"]),
                float(data["stateEstimate.z"]),
            ])
        with self.shutter_lock:
            # brightness/shutter reading from the flow deck
            self.shutter = int(data["motion.shutter"])

    # creates a LogConfig file
    def start_logging(self):
        if self.dry:
            return
        lc = LogConfig("final", period_in_ms=50)
        lc.add_variable("stateEstimate.x", "float")
        lc.add_variable("stateEstimate.y", "float")
        lc.add_variable("stateEstimate.z", "float")
        lc.add_variable("motion.shutter", "uint16_t")
        lc.data_received_cb.add_callback(self._log_cb)
        self.scf.cf.log.add_config(lc)
        lc.start()
        self.logconf = lc

    # ----------
    # CONNECT + TAKEOFF
    # ----------
    def connect(self):
        if self.dry:
            log.info("DRY MODE ENABLED — no hardware")
            return

        log.info(f"Connecting to {self.uri}")
        self.scf = SyncCrazyflie(self.uri, cf=Crazyflie(rw_cache="./cache"))
        self.scf.__enter__()

        self.start_logging()
        time.sleep(0.5)

        pos = self.get_pos()

        # takes off to flight height
        self.pc = PositionHlCommander(
            self.scf.cf,
            x=pos[0], y=pos[1], z=FLIGHT_HEIGHT,
            default_velocity=0.25
        )

        log.info("TAKING OFF…")
        self.pc.take_off(FLIGHT_HEIGHT)
        time.sleep(2)

    # allows the drone to land safely (closes connection to Crazyflie)
    def disconnect(self):
        log.info("Landing…")
        try:
            if self.pc:
                self.pc.land()
                time.sleep(2)
        except:
            pass

        if not self.dry and self.scf:
            try:
                self.logconf.stop()
            except:
                pass
            self.scf.__exit__(None, None, None)

    def get_pos(self):
        with self.pos_lock:
            return self.current_pos.copy()

    def get_shutter(self):
        with self.shutter_lock:
            return self.shutter

    # ----------
    # MOVEMENT
    # ----------
    # moves to the specific grid cell
    def move_to_cell(self, cell, origin_xy):
        target = cell_to_world(origin_xy, cell)
        tx, ty = target

        if self.dry:
            with self.pos_lock:
                self.current_pos = np.array([tx, ty, FLIGHT_HEIGHT])
            time.sleep(0.1)
            return True

        self.pc.go_to(tx, ty, FLIGHT_HEIGHT)
        t0 = time.time()

        while time.time() - t0 < MOVE_TIMEOUT:
            pos = self.get_pos()
            if math.dist(pos[:2], [tx, ty]) < CELL_REACH_TOL:
                return True
            time.sleep(0.05)

        log.warning(f"TIMEOUT reaching {cell}")
        return False

    # ----------
    # DFS EXPLORATION
    # ----------
    # This function is run to give us a fully discovered map 
    # of the known white and black cells
    def explore(self, max_steps=120):
        start_pos = self.get_pos()
        origin_xy = start_pos[:2].copy()

        start_cell = (0,0)
        stack = [start_cell]
        steps = 0

        while stack and steps < max_steps:
            steps += 1
            cell = stack.pop()

            if cell in self.visited:
                continue

            if not self.move_to_cell(cell, origin_xy):
                break

            shutter = self.get_shutter()
            color = WHITE if shutter < SHUTTER_THRESHOLD else BLACK

            self.grid[cell] = color
            log.info(f"Cell {cell} → {color} (shutter={shutter})")

            if color == BLACK:
                continue

            self.visited.add(cell)

            r, c = cell
            for nb in [(r+1,c),(r-1,c),(r,c+1),(r,c-1)]:
                if nb not in self.grid:
                    stack.append(nb)

        log.info("EXPLORATION COMPLETE")
        return origin_xy

    # ----------
    # EXECUTE PATH
    # ----------
    def follow_path(self, path, origin_xy):
        log.info(f"Following path: {path}")
        for cell in path:
            if not self.move_to_cell(cell, origin_xy):
                log.error("Failed during path following")
                return False
        return True


# -------------------------
# MAIN
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--uri", default=DEFAULT_URI)
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()

    drone = DroneExplorer(args.uri, dry=args.dry)

    try:
        drone.connect()

        # Step 1 — EXPLORE
        origin_xy = drone.explore(max_steps=80)

        # Step 2 — USE FIXED GOAL FROM ASSIGNMENT
        start = (0, 0)
        goal = GOAL_CELL
        log.info(f"Using FIXED GOAL from assignment: {goal}")

        # Step 3 — RUN A*
        path = a_star(drone.grid, start, goal)

        if not path:
            log.error("NO PATH FOUND!")
        else:
            log.info(f"A* PATH: {path}")

            # Step 4 — FOLLOW OPTIMAL PATH
            drone.follow_path(path, origin_xy)

    finally:
        drone.disconnect()


if __name__ == "__main__":
    main()

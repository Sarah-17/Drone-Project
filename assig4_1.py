#!/usr/bin/env python3
"""
Stable Crazyflie A* Path Follower (Forward-First)
- Forward: grid row → world y
- Right: grid column → world x
- Smooth movement, hover at each cell
- Safe landing
- Dry mode supported
"""

from __future__ import annotations
import argparse
import logging
import math
import time
import heapq
from threading import Lock
from typing import Optional, Tuple, List, Dict, Set
import numpy as np

# Crazyflie imports
try:
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.log import LogConfig
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from cflib.positioning.position_hl_commander import PositionHlCommander
    CFLIB_AVAILABLE = True
except Exception:
    CFLIB_AVAILABLE = False

# Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Defaults
DEFAULT_URI = "radio://0/80/2M/EE5C21CF33"
DEFAULT_GRID_SIZE = 0.10  # 10 cm per cell
DEFAULT_FLIGHT_HEIGHT = 0.20
CELL_REACH_TOL = 0.05      # 5 cm tolerance
MOVE_TIMEOUT = 6.0         

# ============================================================
# A* Pathfinding
# ============================================================
class AStarPathfinder:
    def __init__(self, grid_size: int = 16):
        self.grid_size = grid_size
        self.obstacles: Set[Tuple[int, int]] = set()

    def set_obstacles(self, obstacles: List[Tuple[int, int]]):
        self.obstacles = set(obstacles)

    def heuristic(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def get_neighbors(self, node: Tuple[int, int]) -> List[Tuple[int, int]]:
        x, y = node
        neighbors = []
        for dx, dy in [(1,0), (-1,0), (0,1), (0,-1)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                if (nx, ny) not in self.obstacles:
                    neighbors.append((nx, ny))
        return neighbors

    def find_path(self, start: Tuple[int,int], goal: Tuple[int,int]) -> List[Tuple[int,int]]:
        open_set = []
        open_members = set()
        heapq.heappush(open_set, (0, start))
        open_members.add(start)

        came_from: Dict[Tuple[int,int], Tuple[int,int]] = {}
        g_score = {start:0}
        f_score = {start:self.heuristic(start, goal)}

        while open_set:
            _, current = heapq.heappop(open_set)
            open_members.discard(current)

            if current == goal:
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start)
                return path[::-1]

            for nbr in self.get_neighbors(current):
                tentative = g_score[current] + 1
                if nbr not in g_score or tentative < g_score[nbr]:
                    came_from[nbr] = current
                    g_score[nbr] = tentative
                    f_score[nbr] = tentative + self.heuristic(nbr, goal)
                    if nbr not in open_members:
                        heapq.heappush(open_set, (f_score[nbr], nbr))
                        open_members.add(nbr)
        return []

# ============================================================
# Map / Obstacles
# ============================================================
# ---------------------------- Map scenario functions ----------------------------
def scenario_default(grid_size=16):
    """Return a default map (1=obstacle, 0=free)."""
    m = np.ones((grid_size, grid_size), dtype=np.uint8)
    # Outer border open like original MATLAB code (some offsets)
    m[1:14, 1] = 0
    m[1:14, 14] = 0

    # horizontal lanes roughly matching original shapes
    m[7, 2:13] = 0
    m[11, 2:13] = 0
    m[14, 2:13] = 0
    return m

def scenario_one(grid_size=16):
    m = np.ones((grid_size, grid_size), dtype=np.uint8)
    # Outer border open like original MATLAB code (some offsets)
    m[1:14, 1] = 0
    m[1:14, 14] = 0

    # horizontal lanes roughly matching original shapes
    m[7, 2:6] = 0
    m[7, 9:13] = 0
    m[11, 2:13] = 0
    m[14, 2:13] = 0
    return m

def scenario_two(grid_size=16):
    m = np.ones((grid_size, grid_size), dtype=np.uint8)
    # Outer border open like original MATLAB code (some offsets)
    m[1:14, 1] = 0
    m[1:14, 14] = 0

    # horizontal lanes roughly matching original shapes
    m[7, 2:13] = 0
    m[11, 2:6] = 0
    m[11, 9:13] = 0
    m[14, 2:13] = 0
    return m

def scenario_three(grid_size=16):
    m = np.ones((grid_size, grid_size), dtype=np.uint8)
    # Outer border open like original MATLAB code (some offsets)
    m[1:14, 1] = 0
    m[1:14, 14] = 0

    # horizontal lanes roughly matching original shapes
    m[7, 2:13] = 0
    m[11, 2:13] = 0
    m[14, 2:6] = 0
    m[14, 9:13] = 0
    return m


def create_assignment_map(scenario_num: int) -> Dict:
    """
    Create map data for assignment scenarios.
    Returns: dict with 'start', 'goal', 'obstacles', 'grid'
    """
    # Define start and goal positions for each scenario
    scenarios = {
        1: {
            'start': (1, 1),
            'goal': (1, 14),
            'scenario_func': scenario_default
        },
        2: {
            'start': (1, 1),
            'goal': (1, 14),
            'scenario_func': scenario_one
        },
        3: {
            'start': (1, 1),
            'goal': (1, 14),
            'scenario_func': scenario_two
        },
        4: {
            'start': (1, 1),
            'goal': (1, 14),
            'scenario_func': scenario_three
        }
    }
    
    if scenario_num not in scenarios:
        scenario_num = 1
        
    data = scenarios[scenario_num]
    grid = data['scenario_func'](16)
    
    # Convert grid to obstacle list (where grid[x,y] == 1 is obstacle)
    obstacles = []
    for x in range(16):
        for y in range(16):
            if grid[x, y] == 1:  # 1 means obstacle in your convention
                obstacles.append((x, y))
    
    return {
        'start': data['start'],
        'goal': data['goal'],
        'obstacles': obstacles,
        'grid': grid
    }

# ============================================================
# Camera Integration Placeholder
# ============================================================
class CameraTileDetector:
    """Placeholder for camera-based tile detection."""
    def __init__(self, camera_id: int = 0):
        self.camera_id = camera_id
        self.is_initialized = False
        
    def initialize(self):
        """Initialize camera (placeholder)."""
        logger.info("Camera detector placeholder - using predefined map")
        self.is_initialized = True
        return True
    
    def detect_current_tile(self) -> Optional[Tuple[int, int]]:
        """Detect current tile under drone (placeholder)."""
        # In real implementation, this would use camera to detect white tile
        return None
    
    def detect_full_grid(self) -> Optional[np.ndarray]:
        """Detect full grid pattern (placeholder)."""
        # In real implementation, this would process camera feed
        return None

# ============================================================
# Crazyflie Follower
# ============================================================
class CrazyfliePathFollower:
    def __init__(self, uri:str, height:float, dry:bool=False, use_camera:bool=False):
        self.uri = uri
        self.height = height
        self.dry = dry or not CFLIB_AVAILABLE
        self.use_camera = use_camera
        self.scf: Optional[SyncCrazyflie] = None
        self.pc: Optional[PositionHlCommander] = None
        self.current_pos = np.zeros(3)
        self._pos_lock = Lock()
        self.origin_world: Optional[np.ndarray] = None
        
        # Optional camera integration
        self.camera_detector = None
        if use_camera:
            self.camera_detector = CameraTileDetector()
        
        if CFLIB_AVAILABLE and not self.dry:
            cflib.crtp.init_drivers()

    def _start_pos_logging(self):
        if self.dry: 
            return
            
        log = LogConfig(name="Position", period_in_ms=50)
        log.add_variable("stateEstimate.x", "float")
        log.add_variable("stateEstimate.y", "float")
        log.add_variable("stateEstimate.z", "float")
        
        def cb(ts, data, logconf):
            with self._pos_lock:
                self.current_pos = np.array([
                    data["stateEstimate.x"],
                    data["stateEstimate.y"],
                    data["stateEstimate.z"]
                ])
        
        log.data_received_cb.add_callback(cb)
        self.scf.cf.log.add_config(log)
        log.start()

    def get_pos(self):
        with self._pos_lock:
            return self.current_pos.copy()

    def connect_and_takeoff(self):
        if self.dry:
            logger.info("DRY MODE: no hardware connection.")
            self.origin_world = np.array([0.0, 0.0])
            return
            
        logger.info(f"Connecting to {self.uri} …")
        self.scf = SyncCrazyflie(self.uri, cf=Crazyflie(rw_cache="./cache"))
        self.scf.__enter__()
        self._start_pos_logging()
        time.sleep(1.5)
        
        pos = self.get_pos()
        self.origin_world = pos[:2].copy()
        
        self.pc = PositionHlCommander(
            self.scf.cf, 
            x=pos[0], 
            y=pos[1], 
            z=self.height,
            default_velocity=0.15,
            controller=PositionHlCommander.CONTROLLER_PID
        )
        
        logger.info("Taking off…")
        self.pc.take_off(self.height)
        time.sleep(1.5)
        
        # Initialize camera if using it
        if self.use_camera and self.camera_detector:
            self.camera_detector.initialize()

    def move_to_cell(self, cell: Tuple[int,int], grid_size: float):
        """
        Move to a specific grid cell.
        Coordinate mapping: (row, col) -> (x, y)
        row increases forward (y+), col increases right (x+)
        """
        # Map grid coordinates to world coordinates
        target_x = self.origin_world[0] + cell[1] * grid_size  # column → x
        target_y = self.origin_world[1] + cell[0] * grid_size  # row → y

        if self.dry:
            with self._pos_lock:
                self.current_pos = np.array([target_x, target_y, self.height])
            logger.info(f"DRY → {cell} -> ({target_x:.2f},{target_y:.2f})")
            return True

        logger.info(f"Moving to {cell} → world ({target_x:.2f},{target_y:.2f})")
        self.pc.go_to(target_x, target_y, self.height)

        t0 = time.time()
        while time.time() - t0 < MOVE_TIMEOUT:
            pos = self.get_pos()
            if math.dist([target_x, target_y], pos[:2]) < CELL_REACH_TOL:
                time.sleep(0.1)
                logger.info(f"Reached {cell}")
                
                # Optional: Check camera if enabled
                if self.use_camera:
                    self._verify_tile_with_camera(cell)
                    
                return True
            time.sleep(0.05)

        logger.warning(f"Timeout @ {cell}")
        return False
    
    def _verify_tile_with_camera(self, expected_cell: Tuple[int, int]):
        """Placeholder for camera verification."""
        if self.camera_detector:
            detected = self.camera_detector.detect_current_tile()
            if detected:
                logger.info(f"Camera detected tile: {detected}, expected: {expected_cell}")

    def follow_path(self, path: List[Tuple[int,int]], grid_size: float):
        logger.info(f"Following path with {len(path)} steps")
        for idx, cell in enumerate(path):
            logger.info(f"Step {idx+1}/{len(path)}: {cell}")
            if not self.move_to_cell(cell, grid_size):
                logger.error(f"Failed at step {idx+1}")
                break
            time.sleep(0.2)  # Brief pause between moves

    def land_and_disconnect(self):
        if not self.dry and self.pc:
            try:
                logger.info("Hovering before landing…")
                cur = self.get_pos()
                self.pc.go_to(cur[0], cur[1], self.height)
                time.sleep(0.5)
                logger.info("Landing…")
                self.pc.land(landing_height=0.0, velocity=0.1)
                time.sleep(1.0)
            except Exception as e:
                logger.warning(f"Landing error: {e}")
            finally:
                try:
                    if self.scf:
                        self.scf.__exit__(None, None, None)
                except:
                    pass
        logger.info("Disconnected.")

# ============================================================
# Visualization (Optional)
# ============================================================
def visualize_path(grid: np.ndarray, path: List[Tuple[int,int]], 
                   start: Tuple[int,int], goal: Tuple[int,int]):
    """Visualize the grid and path."""
    try:
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Show grid
        ax.imshow(grid, cmap='binary', origin='upper')
        
        # Mark obstacles
        obstacles_y, obstacles_x = np.where(grid == 1)
        ax.scatter(obstacles_x, obstacles_y, c='red', marker='s', s=100, label='Obstacles')
        
        # Mark start and goal
        ax.scatter(start[1], start[0], c='green', marker='o', s=200, label='Start')
        ax.scatter(goal[1], goal[0], c='blue', marker='*', s=300, label='Goal')
        
        # Draw path
        if path:
            path_x = [p[1] for p in path]
            path_y = [p[0] for p in path]
            ax.plot(path_x, path_y, 'b-', linewidth=2, alpha=0.7)
            ax.scatter(path_x, path_y, c='cyan', marker='.', s=50)
        
        ax.set_xlabel('Column')
        ax.set_ylabel('Row')
        ax.set_title(f'Path Planning (Path length: {len(path)-1})')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('path_visualization.png')
        logger.info("Saved visualization to 'path_visualization.png'")
        plt.show()
        
    except ImportError:
        logger.info("Matplotlib not available. Skipping visualization.")

# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Drone Path Follower")
    parser.add_argument("--uri", default=DEFAULT_URI, help="Crazyflie URI")
    parser.add_argument("--height", type=float, default=DEFAULT_FLIGHT_HEIGHT, help="Flight height (m)")
    parser.add_argument("--grid-size", type=float, default=DEFAULT_GRID_SIZE, help="Grid cell size (m)")
    parser.add_argument("--dry", action="store_true", help="Dry run (no hardware)")
    parser.add_argument("--scenario", type=int, default=1, choices=[1,2,3,4], help="Scenario number")
    parser.add_argument("--visualize", action="store_true", help="Show path visualization")
    parser.add_argument("--use-camera", action="store_true", help="Enable camera (placeholder)")
    
    args = parser.parse_args()

    # Create map for the selected scenario
    mapdata = create_assignment_map(args.scenario)
    logger.info(f"Scenario {args.scenario}")
    logger.info(f"Start: {mapdata['start']}, Goal: {mapdata['goal']}")
    logger.info(f"Obstacles: {len(mapdata['obstacles'])}")

    # Find path
    pf = AStarPathfinder(grid_size=16)
    pf.set_obstacles(mapdata['obstacles'])
    path = pf.find_path(mapdata['start'], mapdata['goal'])
    
    if not path:
        logger.error("No valid path found!")
        return
    
    logger.info(f"Path found with {len(path)} steps:")
    for i, cell in enumerate(path):
        logger.info(f"  Step {i:2d}: {cell}")

    # Visualize if requested
    if args.visualize:
        visualize_path(mapdata['grid'], path, mapdata['start'], mapdata['goal'])

    # Execute path with drone
    cf = CrazyfliePathFollower(args.uri, args.height, dry=args.dry, use_camera=args.use_camera)
    
    try:
        cf.connect_and_takeoff()
        cf.follow_path(path, args.grid_size)
        time.sleep(0.5)
        logger.info("Path completed successfully!")
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"Error during flight: {e}")
    finally:
        cf.land_and_disconnect()

if __name__ == "__main__":
    main()
# ============================================================================
#  ASTAR_DRONE.py  —  A* maze navigation + path-following controller 
# ----------------------------------------------------------------------------
#  Sections appear in the order below. Search a tag (e.g. "===[ SMOOTHING")
#  in Notepad with Ctrl+F to jump straight to it.
#
#    ===[ SETUP ]        connect, arm, load grid, world constants
#    ===[ PATHFIND ]     A* search + path reconstruction
#    ===[ MAZE ]         spawn wall cubes, clear template clutter
#    ===[ LEGACY ]       early controllers (drone1_run, drone2_run, better_turning)
#    ===[ CONTROLLER: variable-speed ]   active waypoint streamer
#    ===[ PATH PREP ]    simplify to corners
#    ===[ SMOOTHING ]    cubic / quintic spline
#    ===[ CONTROLLERS: pure-pursuit ]    active pursuit family
#    ===[ SCRATCH ]      example invocations kept for reference
#    ===[ PATH PREP: references ]        densify raw A* + build all paths
#    ===[ METRICS ]      RunMetrics per-tick telemetry
#    ===[ HARNESS ]      configs + single-trial runner
#    ===[ SWEEP ]        run all configs, write per-trial CSV
#    ===[ SUMMARY ]      aggregate repeats, write summary CSV
#    ===[ SHUTDOWN ]     land + disarm
#
#  Sweep actually runs: pursuit_raw, pursuit_cubic, pursuit_quintic,
#  corner_cubic, variable_speed.  LEGACY controllers are kept for reference
#  and are NOT called by make_configs().
# ============================================================================
import airsim
import os
import math
import time
import numpy as np
import heapq
import csv
import threading
#from min_jerk_traj import build_trajectory, fly_min_jerk_velocity, fly_min_jerk_path
# ============================================================================
# ===[ SETUP: connection, grid load, world constants ]===
# ============================================================================
#connect to server with drone controls
client = airsim.MultirotorClient()
client.confirmConnection()
print('Connection confirmed')



# pose = client.simGetObjectPose("TemplateCube_Rounded_10")
# print(pose)
"""
To load the level first comment out the code below and run the exe file
Once the level is loaded comment out the simLoadLevel code and uncomment your code
Run the python script again and you should see the drone takeoff
"""

#client.simLoadLevel('Soccer_Field_Easy')

client.enableApiControl(True,vehicle_name="drone_1")
#client.enableApiControl(True,vehicle_name="drone_2")   # NOTE: drone_2 disabled for now
client.armDisarm(True,vehicle_name="drone_1")
#client.armDisarm(True,vehicle_name="drone_2")          # NOTE: drone_2 disabled for now
def load_grid(csv_path):
    """Read the occupancy-grid CSV into a 2D list of ints (0 = free, 1 = wall)."""
    grid = []
    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            grid.append([int(x) for x in row if x.strip() != ''])
    return grid

# The occupancy grid is produced by a SEPARATE maze-generator script. Resolve its path so
# the code runs on any machine without editing this line, trying in order:
#   1. the MAZE_GRID_CSV environment variable, if set  (set this to point anywhere)
#   2. the default generator output path used during development
#   3. an 'occupancy_grid.csv' sitting next to this script (drop one here to run anywhere)
_GRID_CANDIDATES = [
    os.environ.get("MAZE_GRID_CSV"),
    r"C:\Users\Ediz\Desktop\outputs\maze_grid\occupancy_grid.csv",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "occupancy_grid.csv"),
]
GRID_CSV = next((p for p in _GRID_CANDIDATES if p and os.path.isfile(p)), None)
if GRID_CSV is None:
    raise SystemExit(
        "Could not find the maze occupancy-grid CSV.\n"
        "Set the MAZE_GRID_CSV environment variable to its path, or place an "
        "'occupancy_grid.csv' next to this script.\n"
        "(It is produced by the separate maze-generator script.)")
print(f"Loading maze grid: {GRID_CSV}")
grid = load_grid(GRID_CSV)
start = (1, 1)
goal = (11, 11) #because the maze generated is size*2+1, so 23 is the goal if size=12

print(f"Grid size: {len(grid)} rows x {len(grid[0])} cols")
print(f"Start cell value: {grid[1][1]}")   # should print 0
print(f"Goal cell value: {grid[11][11]}")  # should print 0


# Grid to world conversion - centered around origin
CELL_SIZE = 8.0   # meters per cell
CUBE_SCALE=3.122
WALL_HEIGHT = -1.0  # z position (negative = up in AirSim NED)
rows = len(grid)
cols = len(grid[0])
def grid_to_world(r, c):  # NOTE: REMEMBER TO CHANGE BACK ONCE DONE TESTING
    """Convert a (row, col) grid cell to AirSim world (x, y, z) in metres.

    The maze is centred on the origin: each cell index is multiplied by
    CELL_SIZE (metres per cell) to get a raw position, then we subtract half
    the grid's total span (offset_x/offset_y) so the middle of the maze sits
    near (0, 0) instead of the corner. Row index drives world-x and col index
    drives world-y — the axes are swapped relative to the grid's (row, col)
    order. AirSim uses NED coordinates, so z is negative for 'up'."""
    offset_x = (cols * CELL_SIZE) / 2
    offset_y = (rows * CELL_SIZE) / 2
    y = (c * CELL_SIZE) - offset_x
    x = (r * CELL_SIZE) - offset_y
    z = WALL_HEIGHT
    return x, y, z



start_x, start_y, start_z = grid_to_world(1, 1) #change based on size of grid
pose = airsim.Pose(airsim.Vector3r(start_x,start_y,start_z+0.5), airsim.to_quaternion(0,0,0))
client.simSetVehiclePose(pose, True,vehicle_name="drone_1")
# Park drone_2 far outside the maze so it can never interfere with a run.
far_pose = airsim.Pose(airsim.Vector3r(500, 500, 0), airsim.to_quaternion(0, 0, 0))
client.simSetVehiclePose(far_pose, True, vehicle_name="drone_2")
client.takeoffAsync(vehicle_name="drone_1").join()
#client.moveToPositionAsync(100,100,-2,5).join()
#print(client.simListSceneObjects())
# ============================================================================
# ===[ PATHFIND: A* search + path reconstruction ]===
# ============================================================================
def reconstruct_path(came_from, current): # came_from is a dictionary that maps each cell to the one before it (the value of each key is the previous coordinate)
#current is the current cell
    """Walk the came_from chain from `current` back to start; return path start→goal.

    A* records, for every cell it settled, which neighbour it arrived from
    (came_from). Starting at the goal we hop backwards link by link until we
    reach a cell with no parent (the start), then reverse so the path reads
    start→goal."""
    path = []
    while current in came_from: #keep going until reach the start of the path
        path.append(current)
        current = came_from[current] #moves to the previous cell
    return path[::-1] #need to reverse the path at the end

def get_neighbors(cell, grid): #cell is the current coordinate, grid is the entire maze
    """Return the in-bounds, non-wall 4-connected neighbours of `cell`.

    Only the 4 axis-aligned moves are allowed (up/down/left/right, no
    diagonals), which matches the grid distance the Manhattan heuristic
    assumes. A neighbour is rejected if it falls outside the grid or lands on
    a wall cell (value == 1)."""
    rows, cols = len(grid), len(grid[0])
    r= cell[0]
    c = cell[1] #converts from cell (tuple) to r and c (coordinates of cell)
    neighbors = [] #create a list to add the neighbors of the cell into
    for dr, dc in [(0,1),(1,0),(0,-1),(-1,0)]:
        nr, nc = r+dr, c+dc
        if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != 1: #grid[nr][nc] !=1 makes sure the cell is not a wall
    #first two checks make sure the neighbors are within the bounds of the maze
            neighbors.append((nr, nc))
    return neighbors

def astar(grid, start, goal):
    """A* shortest path on the grid (Manhattan heuristic). Returns cells start→goal, or None.

    A* explores cells in order of f(n) = g(n) + h(n), where:
      g(n) = known cost from start to n (here: 1 per step taken so far),
      h(n) = estimated cost from n to the goal (Manhattan distance).
    It always expands the open cell with the smallest f, so the first time it
    pops the goal it has found the cheapest route. The heuristic must never
    OVERESTIMATE the true remaining cost (it must be 'admissible'), otherwise
    A* can settle for a sub-optimal path — Manhattan distance is admissible
    here because movement is 4-connected with unit step cost."""
    def heuristic(a, b): #calculates h(n) using manhatan distance
        #a is current coordinate
        #b is goal coordinate 
        #arr[0] is x coordinate, arr[1] is y coordinate for the coordinate tuple
        #IMPORTANT: IF H(n) OVERESTIMATES, THEN A* DOESNT WORK
        return abs(a[0]-b[0]) + abs(a[1]-b[1])

    open_list = [] 
    #priority queue of (f_score, cell) pairs
    heapq.heappush(open_list, (0, start)) #start has priority 0
    open_set = {start} # copy of open_list for looking up values
    closed_set = set() # cells done with
    came_from = {} #dictionary to reconstruct the path once done
    g_score = {start: 0} #dictionary to record cost to get to each cell [g(n)]
    f_score = {start: heuristic(start, goal)} #dictionary to record f(n) = g(n) + h(n) for each cell, 
    #start has f(n) = h(start, goal) because g(start)=0

    while open_list: #loops as long as there are cells left to explore
        popped= heapq.heappop(open_list)
        current = popped[1] #current is the cell with the lowest f(n) value
        #popped[1] because popped[0] is the f(n) score which isnt necessary
        open_set.discard(current) #discard rather than pop because discard doen't raise an exception when an element removed from a set is called on

        if current == goal:
            return reconstruct_path(came_from, current) #this would mean the goal has been reached

        if current in closed_set: 
            continue #skip the rest of this loop iteration if the current cell has already been checked
        closed_set.add(current) #mark the current cell as checked

        for neighbor in get_neighbors(current, grid): #check every neighbor of the current cell
            if neighbor in closed_set: 
                continue #don't check cells that have already been checked
            tentative_g = g_score[current] + 1 #tentative_g is the g(n) score of the neighbor if we were to go through the current cell, which is the g(n) score of the current cell + 1 (the cost to move from one cell to another is 1)
            if tentative_g < g_score.get(neighbor, float('inf')): #checks to see if this path is the lowest cost path to get to the next node
                #Note: float('inf') is used to represent an unvisited node, which is given a g score of infinity, so any tentative_g score will be less than infinity and will update the g score of the neighbor
                came_from[neighbor] = current #update the path to get to the neighbor. the path to the neighbor came through the current cell
                g_score[neighbor] = tentative_g #records the new cheapest cost to reach the neighbors
                f_score[neighbor] = tentative_g + heuristic(neighbor, goal) #records the new f(n) score of the neighbor (is the g(n) score + h(n) score)
                if neighbor not in open_set: #adds to open_set if not already in it 
                    open_set.add(neighbor)
                    heapq.heappush(open_list, (f_score[neighbor], neighbor)) #add to the list of cells to be explored
    return None




path = astar(grid, start, goal)


print(f"FullPath: {path}")




# ============================================================================
# ===[ MAZE: spawn wall cubes, clear template clutter ]===
# ============================================================================
# Build maze by spawning a cube for every wall cell
print("Building maze...")
wall_counter = 0

for r in range(rows):
    for c in range(cols):
        if grid[r][c] == 1:
            x, y, z = grid_to_world(r, c)
            wall_name = f"maze_wall_{r}_{c}"
            
            try:
                client.simSpawnObject(
                    wall_name,
                    #"StaticMesh'/Game/Geometry/Meshes/1M_Cube.1M_Cube'",
                    "Cube",
                    airsim.Pose(
                        airsim.Vector3r(x, y, z),
                        airsim.to_quaternion(0, 0, 0)
                    ),
                    airsim.Vector3r(CUBE_SCALE, CUBE_SCALE, 2.0)  # width, depth, height
                )
                wall_counter += 1
                if wall_counter % 10 == 0:
                    print(f"Placed {wall_counter} walls...")
            except Exception as e:
                print(f"Failed to spawn wall at ({r},{c}): {e}")
                break

print(f"Maze built with {wall_counter} walls!")

all_objects = client.simListSceneObjects()
deleted = 0

for obj in all_objects:
    if obj.startswith("TemplateCube"):
        try:
            client.simDestroyObject(obj)
            deleted += 1
        except Exception as e:
            print(f"Could not delete {obj}: {e}")
for obj in all_objects:
    if obj.startswith("Cone_5"):
        client.simDestroyObject(obj)
    if obj.startswith("OrangeBall"):
        client.simDestroyObject(obj)
print(f"Deleted {deleted} TemplateCube objects!")

# ============================================================================
# ===[ LEGACY: early controllers — kept for reference, NOT used by the sweep ]===
# ============================================================================
def drone1_run():
    """LEGACY v01: fly the raw A* path cell-by-cell with blocking moveToPositionAsync.

    Simplest possible follower: command the next cell centre and .join() (wait)
    until the drone arrives before issuing the next one. Because it fully stops
    at every cell it is slow and jerky — the later controllers exist to fix this."""
    for (r, c) in path:    #VERSION 01
        x, y, z = grid_to_world(r, c)
        client.moveToPositionAsync(x, y, z,7,vehicle_name="drone_1").join()

path_3d = [airsim.Vector3r(x, y, z+1) for (r,c) in path
        for x, y, z in [grid_to_world(r, c)]]

def drone2_run():      #VERSION 02
    """LEGACY v02: fly the raw A* path in one moveOnPathAsync call at fixed speed."""
    client.moveOnPathAsync(path_3d, velocity=8.5,vehicle_name="drone_2").join()

def detect_turn(path,i):
        """Return (dir_in, dir_out) if path[i] is a corner, else None.

        Builds the unit step vector coming INTO the cell (prev→curr) and the one
        going OUT of it (curr→next). If those two directions are identical the
        drone is travelling straight through, so it is not a corner (returns None).
        If they differ, the cell is a turn and we hand back both direction vectors
        so callers can work out which way (left/right) it bends."""
        if i==0 or i>=len(path)-1:
            return None 
        prev= path[i-1]
        curr= path[i]
        next_= path[i+1]
        #direction vectors
        d1=(curr[0]-prev[0], curr[1]-prev[1]) #previous to current
        d2=(next_[0]-curr[0], next_[1] -curr[1]) #current to next
            
        if d1==d2: #straight so no turn
            return None
        return (d1,d2) #only returns if a turn was detected
    
def drone_better_turning_method(): #VERSION 03
    """LEGACY v03: push corner waypoints outward (cross-product) to smooth turns.

    At each corner it computes the 2D cross product of the incoming and
    outgoing direction vectors. The SIGN of that cross product tells you which
    way the path turns (positive = one way, negative = the other), and that
    sign decides which side to nudge an extra waypoint toward — pulling the
    racing line to the outside of the bend so the drone doesn't clip the
    inside wall. Reminder: AirSim's x/y axes are swapped vs. the grid, which is
    why the offset uses d1[1]/d1[0] the way it does."""
    def apply_optimized_path(path, grid_to_world, offset):
        #add offset waypoint to move towards outside wall before turn to smooth the path
        
        optimized=[]
        
        for i,(r,c) in enumerate(path):
            x,y,z = grid_to_world(r,c)
            turn= detect_turn(path,i)
            
            if turn is not None:
                d1,d2=turn
                #cross product to find which way the turn is
                #right hand rule: left turn=determinant positive, right turn=determinant negative
                #however, remember airsim has flipped x and y axes
                
                cross= d1[0]*d2[1]-d1[1]*d2[0]                     # Note: d1 and d2 are always either (0,1) (right)
                                                                                                       #(0,-1) (left)    
                                                                                                       #(1,0) (down)
                                                                                                       #(-1,0) (up)
                if cross>0:
                    offsetx=d1[1]*offset*CELL_SIZE
                    offsety=-d1[0]*offset*CELL_SIZE
                else:
                    offsetx=-d1[1]*offset*CELL_SIZE
                    offsety=d1[0]*offset*CELL_SIZE
                optimized.append(airsim.Vector3r(x+offsetx,y+offsety,z))
            optimized.append(airsim.Vector3r(x,y,z)) #if straight, just add regular coordinates
        return optimized
                
    optimized_path=apply_optimized_path(path,grid_to_world,offset=0.5)
    start_time=time.time()
    client.moveOnPathAsync(optimized_path,velocity=8.5, vehicle_name="drone_1").join()
    end_time=time.time()
    print(f"Lap Time: {end_time-start_time:.2f} seconds") 



# ============================================================================
# ===[ CONTROLLER: variable-speed waypoint streamer (active) ]===
# ============================================================================
def drone_variable_speed(metrics=None, max_time=60.0,
                         drivetrain=airsim.DrivetrainType.ForwardOnly):
    """ACTIVE: stream velocity along the path, slowing into corners, easing back out.

    Two ideas combine here:
      1) SPEED PROFILE — full speed (STRAIGHT_SPEED) on straights, dropping to
         TURN_SPEED at corners. Within LOOKAHEAD cells of a turn the speed is
         blended with a cubic ease, (distance_to_turn / LOOKAHEAD) ** 3, so the
         drone brakes gently and late instead of linearly — the cube keeps it
         fast longer, then sheds speed quickly right before the corner.
      2) RACING LINE — the same cross-product corner offset as the legacy
         turner, faded in over the approach so the line drifts to the outside.
    The plan is then flown as one continuous velocity STREAM (re-issuing
    moveByVelocityZAsync every tick) rather than waypoint-by-waypoint, so the
    drone never decelerates to a stop between segments."""
    STRAIGHT_SPEED = 20.0
    TURN_SPEED = 4
    LOOKAHEAD = 3
    OFFSET = 0.2

    flight_plan = []   # list of (waypoint Vector3r, target speed)

    for i in range(len(path)):
        r = path[i][0]
        c = path[i][1]
        x, y, z = grid_to_world(r, c)

        # Find distance to nearest upcoming turn
        distance_to_turn = None
        upcoming_turn = None
        for j in range(1, len(path) - i):
            if i + j < len(path):
                turn_result = detect_turn(path, i + j)
                if turn_result is not None:
                    distance_to_turn = j
                    upcoming_turn = turn_result
                    break

        # Check if current point is a turn
        turn_result = detect_turn(path, i)
        if turn_result is not None:
            is_turn = True
        else:
            is_turn = False

        # Calculate speed
        if is_turn:
            speed = TURN_SPEED
        elif distance_to_turn is not None and distance_to_turn <= LOOKAHEAD:
            fraction = (distance_to_turn / LOOKAHEAD) ** 3
            speed = TURN_SPEED + ((STRAIGHT_SPEED - TURN_SPEED) * fraction)
        else:
            speed = STRAIGHT_SPEED

        # Calculate offset
        offsetx = 0
        offsety = 0

        if is_turn:
            # At turn - full offset
            d1, d2 = turn_result
            cross = d1[0]*d2[1] - d1[1]*d2[0]
            if cross > 0:
                offsetx = d1[1] * OFFSET * CELL_SIZE
                offsety = -d1[0] * OFFSET * CELL_SIZE
            else:
                offsetx = -d1[1] * OFFSET * CELL_SIZE
                offsety = d1[0] * OFFSET * CELL_SIZE

        elif distance_to_turn is not None and distance_to_turn <= LOOKAHEAD and upcoming_turn is not None:
            # Approaching turn - gradually increase offset
            d1, d2 = upcoming_turn
            cross = d1[0]*d2[1] - d1[1]*d2[0]
            offset_fraction = 1.0 - (distance_to_turn / LOOKAHEAD)

            if cross > 0:
                offsetx = d1[1] * OFFSET * CELL_SIZE * offset_fraction
                offsety = -d1[0] * OFFSET * CELL_SIZE * offset_fraction
            else:
                offsetx = -d1[1] * OFFSET * CELL_SIZE * offset_fraction
                offsety = d1[0] * OFFSET * CELL_SIZE * offset_fraction

        flight_plan.append((airsim.Vector3r(x + offsetx, y + offsety, z), speed))

    # ── Fly the plan as one continuous velocity stream ──
    # Streaming velocity commands (instead of moveOnPathAsync().join() per segment)
    # avoids the drone decelerating to a full stop at every speed change, which
    # defeated the whole purpose of a variable-speed controller.
    CONTROL_HZ = 20.0
    WP_RADIUS  = CELL_SIZE * 0.5     # advance to next waypoint once within this distance
    dt         = 1.0 / CONTROL_HZ
    fixed_z    = flight_plan[0][0].z_val
    idx        = 0

    start_time = time.time()
    # Baseline timestamp for the leftover ground-contact collision (see pure_pursuit_fly)
    baseline_collision_ts = client.simGetCollisionInfo(vehicle_name="drone_1").time_stamp
    stuck_pos, stuck_t = None, start_time   # stuck watchdog (see pure_pursuit_fly)
    while idx < len(flight_plan):
        if time.time() - start_time > max_time:
            raise TimeoutError("Run exceeded max_time without reaching goal")

        state = client.getMultirotorState(vehicle_name="drone_1")
        pos = state.kinematics_estimated.position
        if metrics is not None:
            metrics.sample(pos, state.kinematics_estimated.linear_velocity)

        # Crash check after sampling (accurate min_clearance on crash runs)
        collision = client.simGetCollisionInfo(vehicle_name="drone_1")
        if collision.has_collided and collision.time_stamp > baseline_collision_ts:
            raise RuntimeError(f"Wall collision: {collision.object_name}")

        # Stuck check
        now = time.time()
        if stuck_pos is None or math.hypot(pos.x_val - stuck_pos[0], pos.y_val - stuck_pos[1]) > STUCK_DIST:
            stuck_pos, stuck_t = (pos.x_val, pos.y_val), now
        elif now - stuck_t > STUCK_TIME:
            raise RuntimeError("Stuck: no progress")

        target, speed = flight_plan[idx]

        dx = target.x_val - pos.x_val
        dy = target.y_val - pos.y_val
        dist = math.hypot(dx, dy)

        if dist < WP_RADIUS:
            idx += 1
            continue

        vx = (dx / dist) * speed
        vy = (dy / dist) * speed

        client.moveByVelocityZAsync(
            vx, vy, fixed_z,
            duration=dt,
            vehicle_name="drone_1",
            drivetrain=drivetrain,
            yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=0),
        )
        time.sleep(dt)

    print(f"Lap Time: {time.time() - start_time:.2f} seconds")
# ============================================================================
# ===[ PATH PREP: simplify to corners ]===
# ============================================================================
def simplify_path(path):
    """Collapse straight runs, keeping only start, corner, and goal cells.

    A* returns every single cell it stepped through, so a long straight
    corridor is dozens of collinear points. We keep a cell only when the
    direction changes: compare the step that arrived (prev→curr) with the step
    that leaves (curr→next); if they're equal it's mid-straightaway and gets
    dropped. The splines then interpolate between just the corners, which gives
    cleaner curves and far fewer control points to process."""
    simplified = [path[0]]
    for i in range(1, len(path) - 1):
        prev = simplified[-1]
        curr = path[i]
        next_ = path[i+1]
        d1 = (curr[0] - prev[0], curr[1] - prev[1])
        d2 = (next_[0] - curr[0], next_[1] - curr[1])
        if d1 != d2:
            simplified.append(curr)
    simplified.append(path[-1])
    return simplified

# ============================================================================
# ===[ SMOOTHING: spline interpolation ]===
# ============================================================================
def cubic_spline(path, points_per_segment=10, tension=0.3):
    """Catmull-Rom cubic through the path; `tension` tightens corners. Returns Vector3r pts.

    GOAL: turn the jagged corner-to-corner path into a smooth curve that
    actually passes THROUGH every waypoint (interpolation, not approximation).

    HOW IT WORKS, per segment between waypoint i and i+1:
      • Parameter t = cumulative chord length (real distance along the path),
        so evenly-spaced t-steps give roughly evenly-spaced output points
        regardless of how far apart the waypoints are.
      • Each segment is a cubic Hermite curve, fully defined by 4 things:
        the two endpoints (x0, x1) and the TANGENT (velocity direction) at each.
      • Catmull-Rom estimates the tangent at waypoint i as the direction from
        its previous to its next neighbour, (p[i+1] - p[i-1]) / Δt — i.e. the
        curve leaves each point aimed at where it's heading next, which is what
        makes the join between segments smooth (C1 continuous).
      • `tension` scales those tangents down. Smaller tangents = the curve hugs
        the straight chord more tightly, so corners are less rounded and the
        drone is less likely to swing wide into a wall.

    The cubic is written in the basis p(u) = a + b·u + c·u² + d·u³ on u∈[0,1];
    a,b,c,d below are solved from the endpoint positions and scaled tangents."""
    xs = []
    ys = []
    for (r, c) in path:
        x, y, z = grid_to_world(r, c)
        xs.append(x)
        ys.append(y)

    n = len(xs)

    # cumulative distance as parameter t
    t = [0.0]
    for i in range(1, n):
        dx = xs[i] - xs[i-1]
        dy = ys[i] - ys[i-1]
        distance = math.sqrt(dx*dx + dy*dy)
        t.append(t[-1] + distance)
    
    segments_x = []
    segments_y = []
    
    for i in range(n - 1):
        dt = t[i+1] - t[i]
        x0 = xs[i]
        x1 = xs[i+1]
        y0 = ys[i]
        y1 = ys[i+1]
        
        # Tangent (heading) at the START of this segment, waypoint i.
        # Interior points use the Catmull-Rom estimate: the direction from the
        # PREVIOUS waypoint to the NEXT one. The very first point has no
        # previous neighbour, so it just aims straight at point i+1.
        if i == 0:
            tx0 = (xs[i+1] - xs[i]) / dt
            ty0 = (ys[i+1] - ys[i]) / dt
        else:
            tx0 = (xs[i+1] - xs[i-1]) / (t[i+1] - t[i-1])
            ty0 = (ys[i+1] - ys[i-1]) / (t[i+1] - t[i-1])

        # Tangent at the END of this segment, waypoint i+1 (same idea; the very
        # last point has no next neighbour, so it aims straight back at point i).
        if i == n - 2:
            tx1 = (xs[i+1] - xs[i]) / dt
            ty1 = (ys[i+1] - ys[i]) / dt
        else:
            tx1 = (xs[i+2] - xs[i]) / (t[i+2] - t[i])
            ty1 = (ys[i+2] - ys[i]) / (t[i+2] - t[i])

        # ── scale tangents down to tighten corners ──
        # Shorter tangents make the curve bend less, hugging the straight line
        # between waypoints — useful so the smoothed path doesn't bulge into walls.
        tx0 *= tension
        ty0 *= tension
        tx1 *= tension
        ty1 *= tension

        # Solve the cubic coefficients a,b,c,d for p(u)=a+b·u+c·u²+d·u³ from the
        # Hermite boundary conditions p(0)=x0, p'(0)=tx0·dt, p(1)=x1, p'(1)=tx1·dt.
        ax = x0
        bx = tx0 * dt
        cx = 3*(x1 - x0) - 2*tx0*dt - tx1*dt
        dx_ = 2*(x0 - x1) + tx0*dt + tx1*dt
        
        ay = y0
        by = ty0 * dt
        cy = 3*(y1 - y0) - 2*ty0*dt - ty1*dt
        dy_ = 2*(y0 - y1) + ty0*dt + ty1*dt
        
        segments_x.append((ax, bx, cx, dx_))
        segments_y.append((ay, by, cy, dy_))
    
    # Sample each segment at points_per_segment evenly-spaced u values in [0,1)
    # and evaluate the cubic to get the dense, smooth list of world points.
    smooth_points = []
    for i in range(n - 1):
        for k in range(points_per_segment):
            u = k / points_per_segment
            ax, bx, cx, dx_ = segments_x[i]
            ay, by, cy, dy_ = segments_y[i]
            x = ax + bx*u + cx*u*u + dx_*u*u*u
            y = ay + by*u + cy*u*u + dy_*u*u*u
            smooth_points.append(airsim.Vector3r(x, y, WALL_HEIGHT))
    
    smooth_points.append(airsim.Vector3r(xs[-1], ys[-1], WALL_HEIGHT))
    return smooth_points



def quintic_spline(path, points_per_segment=10):
    """Quintic Hermite (continuous accel) through the path. Returns Vector3r pts.

    Same goal as the cubic spline, but smoother. A cubic only matches POSITION
    and VELOCITY (1st derivative) at each waypoint, so the acceleration can jump
    at the joins. A quintic (degree-5) curve has two more coefficients, which
    lets us ALSO match ACCELERATION (2nd derivative) on both sides of each
    waypoint. Result: the path is C2-continuous (no sudden curvature changes),
    which a real drone can track with far less jerk.

    Per segment we therefore specify SIX boundary conditions instead of four:
      position p, velocity v, and acceleration a — at the start AND end point.
      • velocity  v[i] ≈ (p[i+1] - p[i-1]) / Δt   (Catmull-Rom, as before)
      • accel     a[i] ≈ (v[i+1] - v[i-1]) / Δt   (finite difference of velocity)
      • both v and a are pinned to ZERO at the first/last waypoint, so the drone
        eases away from the start and settles into the goal smoothly.
    quintic_coeffs() below solves the 6 polynomial coefficients c0..c5 that
    satisfy those six conditions on the normalized interval u∈[0,1]."""
    xs = []
    ys = []
    for (r, c) in path:
        x, y, z = grid_to_world(r, c)
        xs.append(x)
        ys.append(y)

    n = len(xs)
    
    # cumulative distance as parameter t
    t = [0.0]
    for i in range(1, n):
        dx = xs[i] - xs[i-1]
        dy = ys[i] - ys[i-1]
        distance = math.sqrt(dx*dx + dy*dy)
        t.append(t[-1] + distance)
    
    # ── velocities at each waypoint (same Catmull-Rom idea as your cubic) ──
    vx = [0.0] * n
    vy = [0.0] * n
    for i in range(n):
        if i == 0 or i == n - 1:
            vx[i] = 0.0   # start and end at rest
            vy[i] = 0.0
        else:
            vx[i] = (xs[i+1] - xs[i-1]) / (t[i+1] - t[i-1])
            vy[i] = (ys[i+1] - ys[i-1]) / (t[i+1] - t[i-1])
    
    # ── accelerations at each waypoint (second derivative estimate) ──
    # uses a 3-point finite-difference of velocity, zero at the endpoints
    ax_pt = [0.0] * n
    ay_pt = [0.0] * n
    for i in range(n):
        if i == 0 or i == n - 1:
            ax_pt[i] = 0.0   # zero accel at start/end -> smooth takeoff/landing
            ay_pt[i] = 0.0
        else:
            dt_prev = t[i] - t[i-1]
            dt_next = t[i+1] - t[i]
            ax_pt[i] = (vx[i+1] - vx[i-1]) / (dt_prev + dt_next)
            ay_pt[i] = (vy[i+1] - vy[i-1]) / (dt_prev + dt_next)
    
    segments_x = []
    segments_y = []
    
    for i in range(n - 1):
        dt = t[i+1] - t[i]
        
        p0x, p1x = xs[i], xs[i+1]
        v0x, v1x = vx[i] * dt, vx[i+1] * dt        # scale to normalized u domain
        a0x, a1x = ax_pt[i] * dt * dt, ax_pt[i+1] * dt * dt
        
        p0y, p1y = ys[i], ys[i+1]
        v0y, v1y = vy[i] * dt, vy[i+1] * dt
        a0y, a1y = ay_pt[i] * dt * dt, ay_pt[i+1] * dt * dt
        
        # quintic Hermite basis coefficients in normalized u = [0,1]:
        # p(u) = c0 + c1*u + c2*u^2 + c3*u^3 + c4*u^4 + c5*u^5
        # solved from boundary conditions p(0),p'(0),p''(0),p(1),p'(1),p''(1)
        def quintic_coeffs(p0, v0, a0, p1, v1, a1):
            c0 = p0
            c1 = v0
            c2 = a0 / 2.0
            c3 = -10*p0 - 6*v0 - 1.5*a0 + 10*p1 - 4*v1 + 0.5*a1
            c4 = 15*p0 + 8*v0 + 1.5*a0 - 15*p1 + 7*v1 - a1
            c5 = -6*p0 - 3*v0 - 0.5*a0 + 6*p1 - 3*v1 + 0.5*a1
            return (c0, c1, c2, c3, c4, c5)
        
        segments_x.append(quintic_coeffs(p0x, v0x, a0x, p1x, v1x, a1x))
        segments_y.append(quintic_coeffs(p0y, v0y, a0y, p1y, v1y, a1y))
    
    smooth_points = []
    for i in range(n - 1):
        for k in range(points_per_segment):
            u = k / points_per_segment
            c0x, c1x, c2x, c3x, c4x, c5x = segments_x[i]
            c0y, c1y, c2y, c3y, c4y, c5y = segments_y[i]
            
            u2 = u * u
            u3 = u2 * u
            u4 = u3 * u
            u5 = u4 * u
            
            x = c0x + c1x*u + c2x*u2 + c3x*u3 + c4x*u4 + c5x*u5
            y = c0y + c1y*u + c2y*u2 + c3y*u3 + c4y*u4 + c5y*u5
            
            smooth_points.append(airsim.Vector3r(x, y, WALL_HEIGHT))
    
    smooth_points.append(airsim.Vector3r(xs[-1], ys[-1], WALL_HEIGHT))
    return smooth_points
       


# ============================================================================
# ===[ CONTROLLERS: pure-pursuit family (active) ]===
# ----------------------------------------------------------------------------
#  Pure pursuit is a 'carrot on a stick' tracker. Every tick it (1) finds the
#  point on the path a fixed LOOKAHEAD distance ahead of the drone, then (2)
#  steers straight toward it. As the drone moves, the target slides forward,
#  so it's chased but never reached — producing smooth, continuous motion.
#  Bigger lookahead = smoother but corner-cutting; smaller = tighter but wobbly.
# ============================================================================
def find_lookahead_point(smooth_points, current_pos, lookahead_dist, last_idx=0):
    """
    Finds the lookahead point by finding where a sphere of lookahead_dist
    centered at the drone intersects the upcoming spline segments.

    Two passes over the path:
      1) Find the path point CLOSEST to the drone right now — this is how far
         along the route the drone has actually progressed.
      2) Walk forward from there until a point is at least `lookahead_dist`
         metres away; that point is the steering target (the 'carrot').
    We return the CLOSEST index (not the target index) as the resume marker so
    the next call starts searching from where the drone really is. If we
    returned the far-ahead target instead, the marker could outrun a lagging
    drone and skip a chunk of path.
    """
    n = len(smooth_points)
    cx, cy = current_pos.x_val, current_pos.y_val

    # 1. Find the point on the path closest to the drone's current position
    best_idx = last_idx
    best_dist = float('inf')
    for i in range(last_idx, n):
        px, py = smooth_points[i].x_val, smooth_points[i].y_val
        d = math.hypot(px - cx, py - cy)
        if d < best_dist:
            best_dist = d
            best_idx = i

    # 2. Walk forward from the closest point to find a coordinate 
    # whose absolute distance from the DRONE is closest to lookahead_dist
    target_idx = best_idx
    for i in range(best_idx, n):
        px, py = smooth_points[i].x_val, smooth_points[i].y_val
        dist_from_drone = math.hypot(px - cx, py - cy)
        
        target_idx = i
        # If this point has pushed past the lookahead circle limit, lock it
        if dist_from_drone >= lookahead_dist:
            break

    # Return best_idx (closest point to the drone) as the progress marker so the
    # next call's search starts from where the drone actually is — NOT from the
    # far-ahead lookahead point, which would let the marker run away from a lagging drone.
    return smooth_points[target_idx], best_idx


def pure_pursuit_fly(client, vehicle_name, smooth_points,
                      target_altitude=-1.0,  # <-- Set this to -5.0 or -6.0 (Negative is HIGHER)
                      lookahead_dist=4.0, max_speed=12.0,
                      goal_radius=2.0, control_hz=20.0,drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                      metrics=None, max_time=60.0, alt_hold=True):
    """
    Tracks smooth_points horizontally with pure pursuit while AirSim holds a
    fixed altitude. The horizontal velocity is steered toward the lookahead
    point; the altitude is pinned by passing target_altitude to
    moveByVelocityZAsync (a hard z-hold), NOT by manually P-controlling a
    vertical velocity. Handing the altitude to AirSim's internal controller
    keeps z far steadier at speed (much lower alt_var) than the old approach.

    metrics  : optional RunMetrics object; .sample() is called every tick.
    max_time : watchdog — raises TimeoutError if the run doesn't finish in time
               (prevents the loop hanging forever if the drone wedges in a corner).
    """
    dt = 1.0 / control_hz
    last_idx = 0
    goal = smooth_points[-1]
    t0 = time.time()
    # The drone touches the ground during spawn/takeoff, and has_collided stays
    # True afterward. Capture that baseline timestamp so only a NEWER collision
    # (i.e. hitting a wall mid-flight) is treated as a crash.
    baseline_collision_ts = client.simGetCollisionInfo(vehicle_name=vehicle_name).time_stamp
    # Stuck watchdog: if the drone barely moves for STUCK_TIME seconds (e.g. wedged
    # in a wall), abandon this run quickly instead of waiting out the full max_time.
    stuck_pos, stuck_t = None, t0

    while True:
        if time.time() - t0 > max_time:
            raise TimeoutError("Run exceeded max_time without reaching goal")

        state = client.getMultirotorState(vehicle_name=vehicle_name)
        pos = state.kinematics_estimated.position
        if metrics is not None:
            metrics.sample(pos, state.kinematics_estimated.linear_velocity)

        # Crash check AFTER sampling, so the collision-tick position is recorded
        # (gives an accurate min_clearance on crash runs instead of overstating it).
        collision = client.simGetCollisionInfo(vehicle_name=vehicle_name)
        if collision.has_collided and collision.time_stamp > baseline_collision_ts:
            raise RuntimeError(f"Wall collision: {collision.object_name}")

        # Stuck check
        now = time.time()
        if stuck_pos is None or math.hypot(pos.x_val - stuck_pos[0], pos.y_val - stuck_pos[1]) > STUCK_DIST:
            stuck_pos, stuck_t = (pos.x_val, pos.y_val), now
        elif now - stuck_t > STUCK_TIME:
            raise RuntimeError("Stuck: no progress")

        # 1. Stop condition (Horizontal distance to finish line)
        dist_to_goal = math.hypot(goal.x_val - pos.x_val, goal.y_val - pos.y_val)
        if dist_to_goal < goal_radius:
            break

        # 2. Get 2D Lookahead Point
        target, last_idx = find_lookahead_point(
            smooth_points, pos, lookahead_dist, last_idx
        )

        # 3. Calculate horizontal direction
        # Vector from the drone to the carrot, (dx, dy). Dividing by its length
        # turns it into a unit direction; multiplying by max_speed gives a
        # velocity that points exactly at the target at the desired speed.
        dx = target.x_val - pos.x_val
        dy = target.y_val - pos.y_val
        horizontal_dist = math.hypot(dx, dy)

        if horizontal_dist < 1e-3:
            vx, vy = 0.0, 0.0
        else:
            # Desired raw tracking speeds (unit direction × speed)
            vx = (dx / horizontal_dist) * max_speed
            vy = (dy / horizontal_dist) * max_speed

        # 4. Send the horizontal velocity with a HARD altitude hold.
        # We hand AirSim the TARGET ALTITUDE (not a vertical velocity) and let its
        # internal position controller pin z. This is far steadier than the old
        # approach of P-controlling vz on top of moveByVelocityAsync: that one only
        # reacted AFTER the drone had already sagged (at speed the body tilts and
        # loses lift), so altitude oscillated — the high alt_var seen on the spline
        # configs. moveByVelocityZAsync holds z the same robust way the corner
        # controller does, which is why that one stayed flat.
        # Altitude can be held two ways (alt_hold). HARD z-hold gives the flattest
        # altitude (lowest alt_var) but at high speed it fights the pitch needed to
        # corner, so v>=9 clips early corners. SOFT hold commands a full 3D velocity and
        # lets the drone sag a little, carrying more speed through turns — this is the
        # variant that produced the 18.2s v=10 laps.
        if alt_hold:
            client.moveByVelocityZAsync(
                float(vx), float(vy), float(target_altitude),
                duration=dt,
                vehicle_name=vehicle_name,
                drivetrain=drivetrain,
                yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=0),
            )
        else:
            # Soft hold: vz is a clamped P-controller on altitude error (k_p_z = 3.0,
            # |vz| <= 6 m/s), exactly the original method.
            alt_error = target_altitude - pos.z_val
            vz = max(min(alt_error * 3.0, 6.0), -6.0)
            client.moveByVelocityAsync(
                float(vx), float(vy), float(vz),
                duration=dt,
                vehicle_name=vehicle_name,
                drivetrain=drivetrain,
                yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=0),
            )
        time.sleep(dt)




def pure_pursuit_corner_speed(client, vehicle_name, smooth_points, simplified_path,
                               fixed_z,
                               lookahead_dist=12.0,
                               lookahead_dist_turn=3.0,   # NEW — small lookahead during turns
                               v_max=15.0,
                               v_min=4.0,
                               corner_lookahead=3,
                               goal_radius=1.0,
                               control_hz=20.0,
                               drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                               metrics=None, max_time=60.0,
                               ramp_time=1.5):
    """ACTIVE: pure pursuit that shrinks lookahead and slows near detected corners.

    Plain pure pursuit runs one fixed speed and one fixed lookahead, which
    forces a compromise: fast enough for straights means it cuts corners. This
    version adapts BOTH knobs based on the distance to the nearest upcoming
    corner (corners are precomputed from the simplified path via detect_turn):

      • SPEED:    v_min + (v_max - v_min) · t²     where t = corner_dist/search_dist
                  At a corner (t=0) speed = v_min; far away (t=1) speed = v_max.
                  The t² curve keeps it fast until the corner is genuinely close,
                  then brakes hard — better lap times than a linear ramp.
      • LOOKAHEAD: same t² blend from lookahead_dist_turn (small, near corners)
                  up to lookahead_dist (large, on straights). A short lookahead
                  in the turn keeps the carrot inside the same corridor instead
                  of pointing diagonally across a wall.
    Altitude is held by moveByVelocityZAsync (fixed_z), so z stays locked while
    only the horizontal velocity is steered.

    STARTUP RAMP (ramp_time):  the original version commanded the FULL straight-line
    speed (v_max, up to 15 m/s) from a standing start on the opening straightaway. To
    accelerate that hard the drone pitches nose-down, which tilts the thrust vector and
    momentarily sheds vertical lift; at the ~1 m flight altitude (fixed_z = WALL_HEIGHT)
    the hard z-hold could not catch the sag fast enough, so every ForwardOnly run nosed
    straight into the floor ('Ground' crash at 0 % progress). We now ease the commanded
    speed linearly from 0 up to the target over the first `ramp_time` seconds, so the
    launch pitch is gentle and the z-hold keeps altitude — fixing the 0 %-at-start
    failures. (ramp_time=0 disables it.)"""
    dt = 1.0 / control_hz
    last_idx = 0
    goal = smooth_points[-1]
    search_dist = corner_lookahead * CELL_SIZE
    MIN_CORNER_DIST = CELL_SIZE * 1.5
    t0 = time.time()

    corner_positions = []
    for i in range(len(simplified_path)):
        if detect_turn(simplified_path, i) is not None:
            x, y, z = grid_to_world(simplified_path[i][0], simplified_path[i][1])
            if len(corner_positions) == 0 or \
               math.hypot(x - corner_positions[-1][0], y - corner_positions[-1][1]) > MIN_CORNER_DIST:
                corner_positions.append((x, y))

    def get_nearest_corner_dist(pos):
        """Returns distance to nearest corner, or inf if none within search_dist."""
        nearest = float('inf')
        for cx, cy in corner_positions:
            d = math.hypot(cx - pos.x_val, cy - pos.y_val)
            if d < search_dist:
                nearest = min(nearest, d)
        return nearest

    def get_speed(nearest_corner_dist):
        if nearest_corner_dist == float('inf'):
            return v_max
        t = min(nearest_corner_dist / search_dist, 1.0)
        return float(v_min + (v_max - v_min) * (t ** 2))

    def get_lookahead(nearest_corner_dist):
        """
        Shrink lookahead when close to a corner so the target point
        stays in the same corridor instead of cutting through the wall.
        At corner:     lookahead_dist_turn (small)
        Far from corner: lookahead_dist (large)
        Blends smoothly between the two.
        """
        if nearest_corner_dist == float('inf'):
            return lookahead_dist
        t = min(nearest_corner_dist / search_dist, 1.0)
        return lookahead_dist_turn + (lookahead_dist - lookahead_dist_turn) * (t ** 2)

    # Baseline timestamp for the leftover ground-contact collision (see pure_pursuit_fly)
    baseline_collision_ts = client.simGetCollisionInfo(vehicle_name=vehicle_name).time_stamp
    stuck_pos, stuck_t = None, t0   # stuck watchdog (see pure_pursuit_fly)

    while True:
        if time.time() - t0 > max_time:
            raise TimeoutError("Run exceeded max_time without reaching goal")

        state = client.getMultirotorState(vehicle_name=vehicle_name)
        pos   = state.kinematics_estimated.position
        if metrics is not None:
            metrics.sample(pos, state.kinematics_estimated.linear_velocity)

        # Crash check after sampling (accurate min_clearance on crash runs)
        collision = client.simGetCollisionInfo(vehicle_name=vehicle_name)
        if collision.has_collided and collision.time_stamp > baseline_collision_ts:
            raise RuntimeError(f"Wall collision: {collision.object_name}")

        # Stuck check
        now = time.time()
        if stuck_pos is None or math.hypot(pos.x_val - stuck_pos[0], pos.y_val - stuck_pos[1]) > STUCK_DIST:
            stuck_pos, stuck_t = (pos.x_val, pos.y_val), now
        elif now - stuck_t > STUCK_TIME:
            raise RuntimeError("Stuck: no progress")

        if math.hypot(goal.x_val - pos.x_val, goal.y_val - pos.y_val) < goal_radius:
            break

        nearest_corner_dist = get_nearest_corner_dist(pos)
        current_lookahead   = get_lookahead(nearest_corner_dist)
        speed               = get_speed(nearest_corner_dist)

        # ── STARTUP RAMP: scale speed 0 -> target over the first `ramp_time` seconds ──
        # Keeps the launch acceleration (and the nose-down pitch it needs) gentle so the
        # HARD z-hold doesn't sag into the floor at takeoff. See the docstring for why.
        if ramp_time > 0:
            elapsed = now - t0
            if elapsed < ramp_time:
                speed *= elapsed / ramp_time

        target, last_idx = find_lookahead_point(
            smooth_points, pos, current_lookahead, last_idx
        )

        dx   = target.x_val - pos.x_val
        dy   = target.y_val - pos.y_val
        dist = math.hypot(dx, dy)

        if dist < 1e-3:
            vx, vy = 0.0, 0.0
        else:
            vx = (dx / dist) * speed
            vy = (dy / dist) * speed

        client.moveByVelocityZAsync(
            vx, vy, fixed_z,
            duration=dt,
            vehicle_name=vehicle_name,
            drivetrain=drivetrain,   # was hardcoded, now uses parameter
            yaw_mode=airsim.YawMode(False, 0),
        )
        time.sleep(dt)







def direct_path_fly(client, vehicle_name, points, velocity,
                    drivetrain=airsim.DrivetrainType.ForwardOnly,
                    goal_radius=1.0, control_hz=20.0,
                    metrics=None, max_time=60.0):
    """ACTIVE: follow `points` directly via moveOnPathAsync — NO pure-pursuit lookahead.

    The contrast to pure_pursuit_fly: instead of computing a 'carrot' lookahead
    point each tick and steering toward it, we hand AirSim the whole list of
    path coordinates and let moveOnPathAsync fly through them. (AirSim still does
    its own internal waypoint tracking — there is no truly lookahead-free follower
    at the firmware level — but WE are not doing pursuit; we just give it the
    spline.) The path command is issued once and NOT joined, so this loop can
    still sample telemetry every tick and catch collision / stuck / timeout,
    exactly like the pursuit controllers.

    velocity : cruise speed handed to moveOnPathAsync (m/s).
    """
    dt = 1.0 / control_hz
    goal = points[-1]
    t0 = time.time()
    # Leftover ground-contact collision baseline (see pure_pursuit_fly).
    baseline_collision_ts = client.simGetCollisionInfo(vehicle_name=vehicle_name).time_stamp
    stuck_pos, stuck_t = None, t0

    # Issue the whole path ONCE, non-blocking, then monitor it ourselves.
    client.moveOnPathAsync(
        points, velocity,
        drivetrain=drivetrain,
        yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=0),
        vehicle_name=vehicle_name,
    )

    while True:
        if time.time() - t0 > max_time:
            raise TimeoutError("Run exceeded max_time without reaching goal")

        state = client.getMultirotorState(vehicle_name=vehicle_name)
        pos = state.kinematics_estimated.position
        if metrics is not None:
            metrics.sample(pos, state.kinematics_estimated.linear_velocity)

        # Crash check after sampling (accurate min_clearance on crash runs).
        collision = client.simGetCollisionInfo(vehicle_name=vehicle_name)
        if collision.has_collided and collision.time_stamp > baseline_collision_ts:
            raise RuntimeError(f"Wall collision: {collision.object_name}")

        # Stuck check.
        now = time.time()
        if stuck_pos is None or math.hypot(pos.x_val - stuck_pos[0], pos.y_val - stuck_pos[1]) > STUCK_DIST:
            stuck_pos, stuck_t = (pos.x_val, pos.y_val), now
        elif now - stuck_t > STUCK_TIME:
            raise RuntimeError("Stuck: no progress")

        # Goal check (horizontal distance to the finish).
        if math.hypot(goal.x_val - pos.x_val, goal.y_val - pos.y_val) < goal_radius:
            break

        time.sleep(dt)

    client.cancelLastTask(vehicle_name=vehicle_name)


# ============================================================================
# ===[ CONTROLLER: corner-aware pursuit + soft altitude hold (COMBINED, active) ]===
# ----------------------------------------------------------------------------
#  Fuses two ideas that already worked SEPARATELY in this file:
#    1) the corner-aware speed + lookahead blend from pure_pursuit_corner_speed
#       (fast on straights, slow into detected corners), and
#    2) the SOFT altitude hold from pure_pursuit_fly(alt_hold=False) — the exact
#       ingredient that produced the 18.2 s v=10 laps.
#  The 18.2 s champion runs ONE speed for the whole maze, so its lap time is
#  capped by the slowest thing it must survive (the corners). This controller
#  DECOUPLES the two: blast the straights well past v=10, shed speed only in the
#  ~corner_lookahead cells around each corner. corner_cubic tried the same speed
#  idea but with a HARD z-hold and nosed into the floor at the start (every run
#  crashed into 'Ground' at 0 %); the soft hold here is what fixes that.
# ============================================================================
def pure_pursuit_corner_soft(client, vehicle_name, smooth_points, simplified_path,
                             target_altitude=WALL_HEIGHT,
                             lookahead_straight=12.0,   # large lookahead on straights -> smooth at speed
                             lookahead_turn=7.0,        # small lookahead in turns     -> carrot stays in corridor
                             v_max=16.0,                # straight-line speed (champion was stuck at 10)
                             v_min=9.0,                 # corner speed (champion's proven-safe value)
                             corner_lookahead=4,        # cells of warning before a corner (search_dist = this * CELL_SIZE)
                             goal_radius=1.0, control_hz=40.0,
                             drivetrain=airsim.DrivetrainType.ForwardOnly,
                             metrics=None, max_time=60.0,
                             k_p_z=3.0, vz_max=6.0):
    """COMBINED: corner-aware speed/lookahead (from pure_pursuit_corner_speed) flown with
    the SOFT altitude hold (from pure_pursuit_fly, alt_hold=False — the 18.2 s ingredient).

    SPEED / LOOKAHEAD BLEND (identical t^2 maths to pure_pursuit_corner_speed):
      Let corner_dist = distance from the drone to the nearest corner within search_dist,
      and t = clamp(corner_dist / search_dist, 0..1)   where search_dist = corner_lookahead*CELL_SIZE.
        speed     = v_min          + (v_max - v_min)                   * t**2
        lookahead = lookahead_turn + (lookahead_straight - lookahead_turn) * t**2
      t**2 (not linear) keeps the drone at full speed until a corner is genuinely close,
      then brakes late and hard:
        t = 0  (sitting on a corner)   -> speed = v_min, lookahead = lookahead_turn  (slow, tight)
        t = 1  (>= search_dist away)   -> speed = v_max, lookahead = lookahead_straight (fast, smooth)

    ALTITUDE (the only change vs corner_cubic): instead of a HARD z-hold
    (moveByVelocityZAsync at fixed z, which fights the pitch needed to accelerate and dives
    into the floor), we command a full 3D velocity whose vertical component is a clamped
    P-controller on altitude error:  vz = clamp(k_p_z * (target_altitude - z), +-vz_max).
    This is the same soft hold pure_pursuit_fly uses for its 18.2 s laps — the drone is
    allowed to sag a little and carry speed through turns instead of nosing down.

    metrics  : optional RunMetrics object; .sample() is called every tick.
    max_time : watchdog — raises TimeoutError if the run doesn't finish in time."""
    dt = 1.0 / control_hz
    last_idx = 0
    goal = smooth_points[-1]
    search_dist = corner_lookahead * CELL_SIZE
    MIN_CORNER_DIST = CELL_SIZE * 1.5
    t0 = time.time()

    # World (x, y) of every real corner, dedup'd so a single bend isn't counted twice
    # (corners closer together than MIN_CORNER_DIST collapse to one). Same as corner_cubic.
    corner_positions = []
    for i in range(len(simplified_path)):
        if detect_turn(simplified_path, i) is not None:
            x, y, z = grid_to_world(simplified_path[i][0], simplified_path[i][1])
            if not corner_positions or \
               math.hypot(x - corner_positions[-1][0], y - corner_positions[-1][1]) > MIN_CORNER_DIST:
                corner_positions.append((x, y))

    def nearest_corner_dist(pos):
        """Distance (m) to the closest corner within search_dist, or inf if none is near."""
        nearest = float('inf')
        for cx, cy in corner_positions:
            d = math.hypot(cx - pos.x_val, cy - pos.y_val)
            if d < search_dist:
                nearest = min(nearest, d)
        return nearest

    def blend(near, at_corner, on_straight):
        """t**2 ramp from at_corner (t=0, on the corner) up to on_straight (t=1, far away)."""
        if near == float('inf'):
            return on_straight
        t = min(near / search_dist, 1.0)
        return at_corner + (on_straight - at_corner) * (t * t)

    # The drone touches ground during spawn/takeoff and has_collided stays True after, so
    # only a NEWER collision than this baseline counts as a real wall hit (see pure_pursuit_fly).
    baseline_collision_ts = client.simGetCollisionInfo(vehicle_name=vehicle_name).time_stamp
    stuck_pos, stuck_t = None, t0   # stuck watchdog (see pure_pursuit_fly)

    while True:
        if time.time() - t0 > max_time:
            raise TimeoutError("Run exceeded max_time without reaching goal")

        state = client.getMultirotorState(vehicle_name=vehicle_name)
        pos = state.kinematics_estimated.position
        if metrics is not None:
            metrics.sample(pos, state.kinematics_estimated.linear_velocity)

        # Crash check after sampling (accurate min_clearance on crash runs).
        collision = client.simGetCollisionInfo(vehicle_name=vehicle_name)
        if collision.has_collided and collision.time_stamp > baseline_collision_ts:
            raise RuntimeError(f"Wall collision: {collision.object_name}")

        # Stuck check.
        now = time.time()
        if stuck_pos is None or math.hypot(pos.x_val - stuck_pos[0], pos.y_val - stuck_pos[1]) > STUCK_DIST:
            stuck_pos, stuck_t = (pos.x_val, pos.y_val), now
        elif now - stuck_t > STUCK_TIME:
            raise RuntimeError("Stuck: no progress")

        # Goal check (horizontal distance to the finish).
        if math.hypot(goal.x_val - pos.x_val, goal.y_val - pos.y_val) < goal_radius:
            break

        # Adaptive speed + lookahead from the distance to the nearest corner.
        near  = nearest_corner_dist(pos)
        speed = blend(near, v_min, v_max)
        la    = blend(near, lookahead_turn, lookahead_straight)

        # Carrot: the point ~la metres ahead of the drone along the path.
        target, last_idx = find_lookahead_point(smooth_points, pos, la, last_idx)

        # Unit direction drone->carrot, scaled to the target speed -> horizontal velocity.
        dx = target.x_val - pos.x_val
        dy = target.y_val - pos.y_val
        dist = math.hypot(dx, dy)
        if dist < 1e-3:
            vx, vy = 0.0, 0.0
        else:
            vx = (dx / dist) * speed
            vy = (dy / dist) * speed

        # SOFT altitude hold (the 18.2 s ingredient): clamped P-controller on altitude error.
        alt_error = target_altitude - pos.z_val
        vz = max(min(alt_error * k_p_z, vz_max), -vz_max)

        client.moveByVelocityAsync(
            float(vx), float(vy), float(vz),
            duration=dt,
            vehicle_name=vehicle_name,
            drivetrain=drivetrain,
            yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=0),
        )
        time.sleep(dt)

    print(f"Lap Time: {time.time() - t0:.2f} seconds")


# ============================================================================
# ===[ SCRATCH: example invocations + min-jerk (kept for reference, not run) ]===
# ============================================================================
# traj = build_trajectory(
    # astar_path          = path,
    # grid_to_world_fn    = grid_to_world,
    # v_max               = 20.0,   # m/s  ← tune this up/down
    # a_max               = 5.0,    # m/s² ← keep physical (≈ 0.5 g lateral)
    # z_offset            = 1.5,    # fly 0.5 m above cell centre
    # use_corner_waypoints= True,
    # corner_pull_back    = 2.0,    # metres (≈ 0.35 × CELL_SIZE=8)
# )
 
# print(traj.diagnostics())
# # → {'total_time_s': ..., 'n_segments': ..., 'peak_speed_ms': ..., ...}
 
# # ─────────────────────────────────────────────────────────────────────────────
# # Option A — velocity command loop (most accurate, recommended)
# # ─────────────────────────────────────────────────────────────────────────────
 
# start_time = time.time()
# fly_min_jerk_velocity(
    # client,
    # vehicle_name = "drone_1",
    # traj         = traj,
    # control_hz   = 20.0,     # increase to 50 for tighter tracking
    # lookahead_s  = 0.06,     # tune: larger = smoother but less precise
# )
# print(f"Lap time: {time.time() - start_time:.2f}s")

#drone1_run()
#drone2_run()


#t1 = threading.Thread(target=drone_better_turning_method)
#t2 = threading.Thread(target=drone2_run)

#t1.start()

#start_time=time.time()

#drone_better_turning_method()

#t2.start()
#drone_variable_speed()
#drone2_run()
#drone_cubic_spline(path, T_per_segment=3.0, dt=0.02, altitude=-3.0)

#t1.join()
#t2.join() 

#end_time=time.time()



# ============================================================================
# ===[ PATH PREP: densify raw A* + build all reference paths ]===
# ============================================================================
def linear_densify(path, points_per_segment=10):
    """
    Resample a grid path into dense world-space points using STRAIGHT segments,
    so the sharp A* corners are preserved (no smoothing). This lets pure pursuit
    track the raw A* geometry at the same point spacing as the splines — the fair
    baseline for asking "does pre-smoothing the path actually help?"
    """
    pts = []
    for i in range(len(path) - 1):
        x0, y0, _ = grid_to_world(path[i][0], path[i][1])
        x1, y1, _ = grid_to_world(path[i + 1][0], path[i + 1][1])
        for k in range(points_per_segment):
            u = k / points_per_segment
            pts.append(airsim.Vector3r(x0 + (x1 - x0) * u,
                                       y0 + (y1 - y0) * u,
                                       WALL_HEIGHT))
    xN, yN, _ = grid_to_world(path[-1][0], path[-1][1])
    pts.append(airsim.Vector3r(xN, yN, WALL_HEIGHT))
    return pts


simplified = simplify_path(path)
spline_path = cubic_spline(simplified, points_per_segment=10)
smooth_path = quintic_spline(simplified, points_per_segment=20)
raw_path    = linear_densify(simplified, points_per_segment=10)   # raw A* geometry, sharp corners


# 1. Check waypoints BEFORE flying — catches bug #1 (corner-offset z mismatch)
# for i, wp in enumerate(path_3d):
    # print(f"wp[{i}]: x={wp.x_val:.2f} y={wp.y_val:.2f} z={wp.z_val:.2f}")

#start_time = time.time()


# client.moveOnPathAsync(
    # spline_path,
    # velocity=6,
    # vehicle_name="drone_1",
    # ).join()
    
    
    
    

#print(f"Cubic spline lap time: {end_time - start_time:.2f} seconds")

# lap_time = pure_pursuit_fly(
    # client,
    # vehicle_name="drone_1",
    # smooth_points=spline_path,
    # target_altitude=WALL_HEIGHT,        # keep altitude pinned, same value as your spline z
    # lookahead_dist=10.0,          # start here, tune based on your maze's CELL_SIZE
    # max_speed=9.8,
    # goal_radius=1.0,
    # control_hz=40.0,
# )


# pure_pursuit_corner_speed(
    # client,
    # vehicle_name       = "drone_1",
    # smooth_points      = spline_path,
    # simplified_path    = simplified,
    # fixed_z            = -2,
    # lookahead_dist     = 12.0,
    # lookahead_dist_turn= 9.0,    # tune this — smaller = tighter corner tracking
    # v_max              = 15.0,
    # v_min              = 8.0,
    # corner_lookahead   = 3,
    # goal_radius        = 1.0,
    # control_hz         = 20.0,
# )



# ============================================================================
# ===[ METRICS: per-tick flight-quality telemetry ]===
# ============================================================================
import datetime
import statistics


# ─────────────────────────────────────────────────────────────────────────────
#  TELEMETRY:  collects per-tick flight quality, not just lap time
# ─────────────────────────────────────────────────────────────────────────────
class RunMetrics:
    """
    Sampled once per control tick during a flight. Measures how well and how
    safely a controller tracked the course, so each trial yields several numbers
    instead of only a lap time.

      max_cte / mean_cte : cross-track error — distance from the drone to the
                           nearest point on the A* corridor centerline (m).
      min_clearance      : closest the drone ever got to a wall surface (m).
                           Negative ≈ it clipped/entered a wall.
      peak_speed         : fastest horizontal speed actually reached (m/s).
      pct_complete       : how far along the course the drone got (0–100 %),
                           which makes a crash at 95 % distinguishable from 10 %.
      alt_var / alt_range: how much the altitude (z) wobbled during the run —
                           variance (m²) and peak-to-peak swing (m). Lower = the
                           drone held a flatter, more level flight.
    """
    def __init__(self, reference_xy, wall_centers, wall_half_width):
        self.ref        = reference_xy        # [(x, y), ...] corridor centerline
        self.walls      = wall_centers        # [(x, y), ...] wall cube centers
        self.wall_half  = wall_half_width
        self.n_ref      = len(reference_xy)
        self.max_cte    = 0.0
        self.cte_sum    = 0.0
        self.samples    = 0
        self.min_clearance = float('inf')
        self.peak_speed = 0.0
        self.max_ref_idx = 0
        self.z_sum      = 0.0                 # running sums for altitude variance
        self.z_sq_sum   = 0.0
        self.min_z      = float('inf')
        self.max_z      = float('-inf')

    def sample(self, pos, vel):
        x, y = pos.x_val, pos.y_val

        # cross-track error = distance to nearest centerline vertex
        best_d, best_i = float('inf'), 0
        for i in range(self.n_ref):
            rx, ry = self.ref[i]
            d = math.hypot(rx - x, ry - y)
            if d < best_d:
                best_d, best_i = d, i
        self.max_cte = max(self.max_cte, best_d)
        self.cte_sum += best_d
        self.samples += 1
        if best_i > self.max_ref_idx:
            self.max_ref_idx = best_i

        # wall clearance = distance to nearest wall surface
        wd = float('inf')
        for wx, wy in self.walls:
            d = math.hypot(wx - x, wy - y)
            if d < wd:
                wd = d
        self.min_clearance = min(self.min_clearance, wd - self.wall_half)

        # peak horizontal speed
        spd = math.hypot(vel.x_val, vel.y_val)
        if spd > self.peak_speed:
            self.peak_speed = spd

        # altitude tracking — we want the change in z to be as small as possible
        z = pos.z_val
        self.z_sum    += z
        self.z_sq_sum += z * z
        if z < self.min_z:
            self.min_z = z
        if z > self.max_z:
            self.max_z = z

    @property
    def mean_cte(self):
        return self.cte_sum / self.samples if self.samples else 0.0

    @property
    def pct_complete(self):
        if self.n_ref <= 1:
            return 100.0
        return 100.0 * self.max_ref_idx / (self.n_ref - 1)

    @property
    def alt_var(self):
        """Variance of altitude (m²) over the run. Lower = flatter flight."""
        if self.samples == 0:
            return 0.0
        mean = self.z_sum / self.samples
        return max(self.z_sq_sum / self.samples - mean * mean, 0.0)

    @property
    def alt_range(self):
        """Peak-to-peak altitude swing (m): highest minus lowest z reached."""
        if self.samples == 0:
            return 0.0
        return self.max_z - self.min_z


# Common, controller-independent references for the metrics above
reference_xy    = [grid_to_world(r, c)[:2] for (r, c) in path]
wall_centers    = [grid_to_world(r, c)[:2]
                   for r in range(rows) for c in range(cols) if grid[r][c] == 1]
WALL_HALF_WIDTH = CUBE_SCALE / 2.0   # assumes the base "Cube" mesh is 1 m wide;
                                     # adjust if walls look bigger/smaller in sim

TRIAL_TIMEOUT  = 45.0   # seconds before a stuck run is abandoned as "timeout"
REPEATS        = 3      # runs per configuration → mean ± std instead of a single sample
SETTLE_TIME    = 6.0    # seconds to stabilize at hover before each trial (kills leftover drift)
START_ALTITUDE = WALL_HEIGHT   # flight height each trial begins from (matches controllers' target z / wall-center)
RESET_SPEED    = 2.0    # m/s for the gentle move back to start (lower = less overshoot)
RESET_TIMEOUT  = 15.0   # max seconds any single reset/land move may take before we
                        # cancel it and continue — stops a wedged drone hanging the sweep
POST_TELEPORT_PAUSE = 1.5  # seconds to let physics settle right after the teleport
STUCK_DIST     = 0.5    # m — if the drone moves less than this...
STUCK_TIME     = 3.0    # ...within this many seconds, the run is abandoned as "stuck"
MAX_RESET_TRIES = 3    # reset attempts before a trial is abandoned as "reset_fail". The
                       # teleport-to-start occasionally doesn't take (the drone stays where
                       # the last run left it — sometimes AT the goal), and flying from there
                       # produced bogus ~1 s "successes" that poisoned the mean (the fake 13 s
                       # laps). We now VERIFY the drone is actually at start and retry if not.
MIN_PLAUSIBLE_LAP = 10.0  # s — a "success" faster than this is physically impossible on the
                         # 160 m course (floor is ~8 s even flat-out), so it can only be a
                         # drone that started at/near the goal. Reclassify it as reset_fail
                         # instead of letting it count as a real lap. (Belt-and-suspenders.)
# Altitude mode for the pure-pursuit family in the FULL sweep. False = soft 3D-velocity
# hold (carries speed through corners -> the 18.2s v=10 laps); True = hard z-hold
# (flattest altitude / lowest alt_var, but clips corners at high speed). Flip and re-run
# to benchmark the other mode. (Single-method tests pick their own via PRESETS.)
PURSUIT_ALT_HOLD = False


# ============================================================================
# ===[ HARNESS: configs + single-trial runner ]===
# ============================================================================
# ─────────────────────────────────────────────────────────────────────────────
#  CONFIGURATIONS:  every controller + parameter combination to benchmark
# ─────────────────────────────────────────────────────────────────────────────
def make_configs():
    """Build the controller+parameter configurations the sweep benchmarks.

    Each entry is a dict carrying its label/parameters (for the CSV) plus a
    "run" lambda that actually flies it. The lambdas bind la/v/vmax as default
    arguments (e.g. `lambda m, la=la, v=v: ...`) so each closure captures THIS
    iteration's values instead of the loop's final ones. EVERY config is run
    under both drivetrains. Pure-pursuit variants sweep lookahead × velocity;
    the *_direct methods sweep velocity only (no lookahead — they hand the spline
    straight to moveOnPathAsync); corner_cubic sweeps v_max × turn-lookahead;
    variable_speed self-tunes internally."""
    cfgs = []

    # Both drivetrains are swept for EVERY test: ForwardOnly (nose points along
    # the direction of travel) and MaxDOF (yaw held fixed). The label goes in the CSV.
    drivetrains = [
        ("ForwardOnly", airsim.DrivetrainType.ForwardOnly),
        ("MaxDOF",      airsim.DrivetrainType.MaxDegreeOfFreedom),
    ]
    lookaheads = [8.0, 9.0, 10.0, 11.0, 12.0]
    velocities = [7.0, 8.0, 9.0, 10.0, 11.0]

    # ── Pure-pursuit family: lookahead × velocity × drivetrain, on three paths ──
    pursuit_paths = [
        ("pursuit_raw",     raw_path),      # sharp A* corners, densified
        ("pursuit_cubic",   spline_path),   # cubic spline
        ("pursuit_quintic", smooth_path),   # quintic spline
    ]
    for name, path_pts in pursuit_paths:
        for dt_name, dt_val in drivetrains:
            for la in lookaheads:
                for v in velocities:
                    cfgs.append({
                        "controller": name, "lookahead": la, "velocity": v,
                        "drivetrain": dt_name, "extra": "",
                        "run": (lambda m, path_pts=path_pts, la=la, v=v, dt_val=dt_val:
                                pure_pursuit_fly(
                                    client, "drone_1", path_pts, target_altitude=WALL_HEIGHT,
                                    lookahead_dist=la, max_speed=v, goal_radius=1.0, control_hz=40.0,
                                    drivetrain=dt_val, metrics=m, max_time=TRIAL_TIMEOUT,
                                    alt_hold=PURSUIT_ALT_HOLD)),
                    })

    # ── Direct spline follow (moveOnPathAsync, NO pursuit): velocity × drivetrain ──
    direct_paths = [
        ("cubic_direct",   spline_path),
        ("quintic_direct", smooth_path),
    ]
    for name, path_pts in direct_paths:
        for dt_name, dt_val in drivetrains:
            for v in velocities:
                cfgs.append({
                    "controller": name, "lookahead": "", "velocity": v,
                    "drivetrain": dt_name, "extra": "",
                    "run": (lambda m, path_pts=path_pts, v=v, dt_val=dt_val:
                            direct_path_fly(
                                client, "drone_1", path_pts, v,
                                drivetrain=dt_val, goal_radius=1.0, control_hz=20.0,
                                metrics=m, max_time=TRIAL_TIMEOUT)),
                })

    # ── Corner-aware pure pursuit (corner_cubic): slows + shrinks lookahead near turns ──
    # The 6/22 grid (turn-lookahead 6/9, v_min 8, 20 Hz) clipped a wall on EVERY config, so it
    # gave no tunable data. With the startup ramp now fixing the launch floor-strike, this grid
    # sweeps the three knobs that decide whether a CORNER is survived, so we can map where it
    # completes the lap and then push for speed:
    #   • lookahead_dist_turn (lat): the turn carrot. Large -> aims across the inside wall and
    #     cuts the corner; this sweeps SMALL values (4/6) that keep it in the corridor.
    #   • v_min: corner speed. Lower -> less drift into the outside wall. The 6/23 sweep found a
    #     sharp cliff: v_min=6 completes 100% but is slow (~27 s); v_min=8 still clips corners.
    #     v_min=7 added to probe the sweet spot between "completes-but-slow" and "crashes".
    #   • v_max: straight speed / approach speed into the brake zone (10/13).
    # corner_lookahead is raised to 4 (brake ~8 m earlier) and the loop to 40 Hz, both fixed.
    for dt_name, dt_val in drivetrains:
        for vmax in [10.0, 13.0]:
            for lat in [4.0, 6.0]:
                for vmin in [6.0, 7.0, 8.0]:
                    cfgs.append({
                        "controller": "corner_cubic", "lookahead": lat, "velocity": vmax,
                        "drivetrain": dt_name, "extra": f"v_min={vmin:g},cl=4",
                        "run": (lambda m, vmax=vmax, lat=lat, vmin=vmin, dt_val=dt_val: pure_pursuit_corner_speed(
                            client, "drone_1", spline_path, simplified, fixed_z=WALL_HEIGHT,
                            lookahead_dist=12.0, lookahead_dist_turn=lat, v_max=vmax, v_min=vmin,
                            corner_lookahead=4, goal_radius=1.0, control_hz=40.0,
                            drivetrain=dt_val, metrics=m, max_time=TRIAL_TIMEOUT)),
                    })

    # ── Variable-speed waypoint streamer (own internal tuning) × drivetrain ──
    for dt_name, dt_val in drivetrains:
        cfgs.append({
            "controller": "variable_speed", "lookahead": "", "velocity": "",
            "drivetrain": dt_name, "extra": "internal params",
            "run": (lambda m, dt_val=dt_val: drone_variable_speed(
                metrics=m, max_time=TRIAL_TIMEOUT, drivetrain=dt_val)),
        })

    # ── Combined method (corner-aware speed + SOFT altitude hold): v_max × v_min × path × drivetrain ──
    # The decoupled-speed controller (fast straights at v_max, braking to v_min only near corners)
    # flown with the 18.2 s soft hold. Swept on the cubic spline (rounded corners carry speed) AND
    # the raw A* geometry (A/B against the champion's exact path). v_max is the straight speed (well
    # above the pursuit family's ceiling); v_min is the champion-safe corner band. corner_lookahead
    # and the two lookaheads are held fixed here — tune them once the v_max/v_min winner is known.
    corner_soft_paths = [
        ("spline", spline_path),   # cubic spline — primary
        ("raw",    raw_path),      # raw A* geometry — A/B vs the 18.2 s champion's path
    ]
    for path_name, path_pts in corner_soft_paths:
        for dt_name, dt_val in drivetrains:
            for v_max in [12.0, 14.0, 16.0, 18.0]:
                for v_min in [8.0, 10.0]:
                    cfgs.append({
                        "controller": "corner_soft", "lookahead": "", "velocity": v_max,
                        "drivetrain": dt_name, "extra": f"vmin={v_min:g},cl=4,{path_name}",
                        "run": (lambda m, path_pts=path_pts, v_max=v_max, v_min=v_min, dt_val=dt_val:
                                pure_pursuit_corner_soft(
                                    client, "drone_1", path_pts, simplified,
                                    target_altitude=WALL_HEIGHT,
                                    lookahead_straight=12.0, lookahead_turn=7.0,
                                    v_max=v_max, v_min=v_min, corner_lookahead=4,
                                    goal_radius=1.0, control_hz=40.0,
                                    drivetrain=dt_val, metrics=m, max_time=TRIAL_TIMEOUT)),
                    })

    return cfgs


def make_configs_tonight():
    """Focused overnight test set (NOT the full ~450-trial sweep). Answers only the two
    open questions, so it runs in ~1 h instead of ~7 h:

      BLOCK 1 - does SOFT altitude hold revive the v=10 pure-pursuit runs the last
                (hard-z-hold) sweep crashed, and how far past v=10 can ONE constant
                speed go? pursuit_raw/cubic, small lookahead only (la=8/9, since the
                data shows v=10 clips at la>=10), v=10/11/12, ForwardOnly. alt_hold=False
                is FORCED here so this can never silently run in the broken hard-hold mode.
      BLOCK 2 - the new combined controller pure_pursuit_corner_soft: straight speed
                v_max x corner speed v_min x drivetrain, on the cubic spline. Target ~15 s.
      BLOCK 2b- two raw-path A/B runs (same geometry as the 18.2 s champion) so we can
                tell "variable speed helped" apart from "the spline helped".

    Everything else (low-v pursuit, *_direct, corner_cubic, variable_speed) already has
    stable data and is deliberately omitted. la=8 v=10 in Block 1 IS the 18.2 s champion
    config, so it doubles as the apples-to-apples baseline the new method must beat."""
    _fwd = airsim.DrivetrainType.ForwardOnly
    _dof = airsim.DrivetrainType.MaxDegreeOfFreedom
    cfgs = []

    # ── BLOCK 1: pure-pursuit high-speed retry, soft hold forced ──
    for name, path_pts in [("pursuit_raw", raw_path), ("pursuit_cubic", spline_path)]:
        for la in [8.0, 9.0]:
            for v in [10.0, 11.0, 12.0]:
                cfgs.append({
                    "controller": name, "lookahead": la, "velocity": v,
                    "drivetrain": "ForwardOnly", "extra": "alt_hold=False",
                    "run": (lambda m, path_pts=path_pts, la=la, v=v: pure_pursuit_fly(
                        client, "drone_1", path_pts, target_altitude=WALL_HEIGHT,
                        lookahead_dist=la, max_speed=v, goal_radius=1.0, control_hz=40.0,
                        drivetrain=_fwd, metrics=m, max_time=TRIAL_TIMEOUT, alt_hold=False)),
                })

    # ── BLOCK 2: the new combined method, cubic spline, both drivetrains ──
    for dt_name, dt_val in [("ForwardOnly", _fwd), ("MaxDOF", _dof)]:
        for v_max in [14.0, 16.0, 18.0]:
            for v_min in [9.0, 10.0]:
                cfgs.append({
                    "controller": "corner_soft", "lookahead": "", "velocity": v_max,
                    "drivetrain": dt_name, "extra": f"vmin={v_min:g},cl=4,spline",
                    "run": (lambda m, v_max=v_max, v_min=v_min, dt_val=dt_val:
                            pure_pursuit_corner_soft(
                                client, "drone_1", spline_path, simplified,
                                target_altitude=WALL_HEIGHT,
                                lookahead_straight=12.0, lookahead_turn=7.0,
                                v_max=v_max, v_min=v_min, corner_lookahead=4,
                                goal_radius=1.0, control_hz=40.0,
                                drivetrain=dt_val, metrics=m, max_time=TRIAL_TIMEOUT)),
                })

    # ── BLOCK 2b: raw-path A/B at the likely-best straight speed, ForwardOnly ──
    for v_min in [9.0, 10.0]:
        cfgs.append({
            "controller": "corner_soft", "lookahead": "", "velocity": 16.0,
            "drivetrain": "ForwardOnly", "extra": f"vmin={v_min:g},cl=4,raw",
            "run": (lambda m, v_min=v_min: pure_pursuit_corner_soft(
                client, "drone_1", raw_path, simplified, target_altitude=WALL_HEIGHT,
                lookahead_straight=12.0, lookahead_turn=7.0,
                v_max=16.0, v_min=v_min, corner_lookahead=4,
                goal_radius=1.0, control_hz=40.0,
                drivetrain=_fwd, metrics=m, max_time=TRIAL_TIMEOUT)),
        })

    return cfgs


def make_configs_verify13():
    """Re-fly ONLY the three MaxDOF configs that posted impossible ~13 s laps in the
    20260622 sweep, REPEATS times each, so each rep's lap time is printed live (the
    per-trial CSV that would have shown them was lost — it was locked open in Excel).

    WHY 13 s CANNOT BE REAL: the A* course is 160 m long (21-cell A* path x CELL_SIZE,
    minus the corner shortcuts). Even at a perfect, never-slowing v=9 m/s that floor is
    160/9 = 17.8 s; these runs only peaked at ~7.9 m/s, whose floor is 160/7.9 = 20.3 s.
    A 13 s mean is therefore a measurement artifact (an early goal-trip / bad lap clock
    on one rep), NOT a real lap. The sweep's std_lap_time of ~9 s on a ~13 s mean is the
    fingerprint of that one fluke rep. Watch each printed lap_time / pct_complete /
    min_clearance below: a legit run ends at pct=100, min_clearance >= 0, lap >= ~18 s."""
    _dof = airsim.DrivetrainType.MaxDegreeOfFreedom
    suspects = [
        ("pursuit_quintic", smooth_path, 10.0, 9.0),   # sweep: 13.17 s (std 8.53!)
        ("pursuit_cubic",   spline_path, 10.0, 8.0),    # sweep: 13.70 s (std 8.84!)
        ("pursuit_raw",     raw_path,     9.0, 8.0),    # sweep: 13.89 s (std 8.97!)
    ]
    cfgs = []
    for name, path_pts, la, v in suspects:
        cfgs.append({
            "controller": name, "lookahead": la, "velocity": v,
            "drivetrain": "MaxDOF", "extra": "verify13",
            "run": (lambda m, path_pts=path_pts, la=la, v=v: pure_pursuit_fly(
                client, "drone_1", path_pts, target_altitude=WALL_HEIGHT,
                lookahead_dist=la, max_speed=v, goal_radius=1.0, control_hz=40.0,
                drivetrain=_dof, metrics=m, max_time=TRIAL_TIMEOUT,
                alt_hold=PURSUIT_ALT_HOLD)),
        })
    return cfgs


def await_move(done, timeout, label):
    """Wait for an async move to finish WITHOUT ever blocking forever.

    Why not future.join()?  A drone wedged in a wall can never complete a
    takeoff / moveToPosition / land, so .join() waits indefinitely and freezes the
    whole sweep (the 'stuck for an hour' failure). The RPC client is single-threaded,
    so we can't safely join in one thread and cancel from another; instead we POLL the
    drone's own state here until done() is True or `timeout` seconds pass. On timeout we
    cancel the pending task and carry on — the next trial teleports the drone home
    regardless, so an unfinished move is harmless.

    done    : zero-arg predicate returning True once the move has effectively completed.
    timeout : wall-clock budget in seconds.
    label   : name shown in the watchdog warning.
    """
    t0 = time.time()
    while time.time() - t0 < timeout:
        if done():
            return True
        time.sleep(0.1)
    client.cancelLastTask(vehicle_name="drone_1")
    print(f"    (watchdog: '{label}' didn't finish in {timeout:.0f}s — cancelled, continuing)")
    return False


def run_trial(cfg, rep):
    """Reset drone, fly one configuration once, return a row of measurements."""
    # Every move below is bounded by await_move() instead of .join(): a drone wedged
    # after a crash can never finish a takeoff/move/land, and a raw .join() would hang
    # the whole sweep forever. Each step gets at most RESET_TIMEOUT seconds.
    def _pos():
        return client.getMultirotorState(vehicle_name="drone_1").kinematics_estimated.position
    def _took_off():
        return _pos().z_val < -0.3                       # climbed off ground (z up = negative in NED)
    def _at_start():
        p = _pos()
        return (math.hypot(p.x_val - start_x, p.y_val - start_y) < 1.0
                and abs(p.z_val - START_ALTITUDE) < 1.0)
    def _facing_forward():
        o = client.getMultirotorState(vehicle_name="drone_1").kinematics_estimated.orientation
        return abs(airsim.to_eularian_angles(o)[2]) < 0.1    # yaw within ~6 deg of 0

    def _reset_once():
        """One full reset: teleport home, take off, fly to start, face forward, settle.
        Returns True only if the drone actually ENDED UP at the start cell — the caller
        retries (or aborts the trial) when it didn't, so we never fly from a bad pose."""
        # Clean reset so every trial starts from the same at-rest state. Without this,
        # leftover velocity from the previous run's last command survives the teleport
        # and the drone lurches sideways/backwards at the start (and sometimes crashes).
        client.cancelLastTask(vehicle_name="drone_1")          # drop any pending async command
        client.simSetVehiclePose(pose, True, vehicle_name="drone_1")   # teleport home
        time.sleep(POST_TELEPORT_PAUSE)                        # let the teleport settle before powering up
        client.takeoffAsync(vehicle_name="drone_1")            # controlled climb (nulls drift)
        await_move(_took_off, RESET_TIMEOUT, "takeoff")
        # Fly GENTLY to the exact start cell at flight height. A low RESET_SPEED keeps the
        # drone from overshooting the start while it cancels leftover momentum, and
        # moveToPosition decelerates to a full stop at the target — so the controller's
        # first command starts from a drone that is precisely on-point and at rest.
        client.moveToPositionAsync(start_x, start_y, START_ALTITUDE, RESET_SPEED,
                                   vehicle_name="drone_1")
        await_move(_at_start, RESET_TIMEOUT, "reset-to-start")
        client.hoverAsync(vehicle_name="drone_1")              # stabilize
        time.sleep(0.5)                                        # hover completes instantly; brief settle
        # Force the drone to face forward (yaw=0) every trial. The teleport pose sets
        # yaw=0, but a ForwardOnly run leaves the drone yawed toward its last heading and
        # that residual rotation can survive the reset, so it starts slightly off-angle.
        # Commanding the yaw explicitly guarantees a consistent forward-facing start.
        client.rotateToYawAsync(0, vehicle_name="drone_1")     # snap to face forward
        await_move(_facing_forward, RESET_TIMEOUT, "rotate-to-forward")
        client.hoverAsync(vehicle_name="drone_1")              # re-settle after the rotation
        time.sleep(SETTLE_TIME)                                # let it come fully to rest
        return _at_start()

    # Retry the reset until the drone is verified at start. If it never gets there (e.g.
    # wedged after the previous crash, or the teleport was ignored and it's still sitting
    # at the goal), record a reset_fail and DON'T fly — flying from the goal is exactly
    # what manufactured the fake ~1 s "successes".
    reset_ok = False
    for attempt in range(MAX_RESET_TRIES):
        if _reset_once():
            reset_ok = True
            break
        print(f"    (reset attempt {attempt + 1}/{MAX_RESET_TRIES} failed — "
              f"drone not at start; retrying)")
    if not reset_ok:
        print("    -> reset_fail (drone could not be returned to start; trial skipped)")
        return {
            "controller": cfg["controller"], "rep": rep, "lookahead": cfg["lookahead"],
            "velocity": cfg["velocity"], "drivetrain": cfg["drivetrain"], "extra": cfg["extra"],
            "outcome": "reset_fail", "lap_time": "", "pct_complete": "", "max_cte": "",
            "mean_cte": "", "min_clearance": "", "peak_speed": "", "alt_var": "",
            "alt_range": "", "crash_object": "could not reset to start",
        }

    metrics = RunMetrics(reference_xy, wall_centers, WALL_HALF_WIDTH)
    outcome, crash_object, lap_time = "success", "", None
    t0 = time.time()
    try:
        cfg["run"](metrics)
        lap_time = time.time() - t0
    except TimeoutError:
        outcome = "timeout"
    except RuntimeError as e:
        msg = str(e)
        outcome = "stuck" if msg.startswith("Stuck") else "crash"
        crash_object = msg.replace("Wall collision: ", "")
    except Exception as e:
        outcome = "error"
        crash_object = str(e)

    # Belt-and-suspenders: a "success" faster than MIN_PLAUSIBLE_LAP is physically
    # impossible on the 160 m course, so it can only be a drone that started at/near the
    # goal (a bad reset that slipped past the _at_start check). Reclassify it as reset_fail
    # so it can never count as a real lap (this is what produced the fake ~13 s means).
    if outcome == "success" and lap_time is not None and lap_time < MIN_PLAUSIBLE_LAP:
        print(f"    (implausible {lap_time:.2f}s 'success' on a 160 m course "
              f"— reclassifying as reset_fail)")
        outcome, crash_object, lap_time = "reset_fail", "implausibly short lap", None

    # End the trial with a brief hover, NOT a landing. We used to landAsync here, but
    # from the goal altitude AirSim often never reports 'landed' (the drone doesn't
    # fully touch down from ~1 m), so the watchdog burned the whole RESET_TIMEOUT every
    # trial and the mid-descent cancel left the drone in a half-landed state. A touchdown
    # is pointless anyway — the next trial teleports the drone home and re-takes off — so
    # we just hover to bleed off residual velocity (~1 s) and let the reset do the rest.
    # (lap_time is measured inside the controller, so this never affects the data.)
    client.hoverAsync(vehicle_name="drone_1")
    time.sleep(1.0)

    clr = metrics.min_clearance
    return {
        "controller":    cfg["controller"],
        "rep":           rep,
        "lookahead":     cfg["lookahead"],
        "velocity":      cfg["velocity"],
        "drivetrain":    cfg["drivetrain"],
        "extra":         cfg["extra"],
        "outcome":       outcome,
        "lap_time":      round(lap_time, 2) if lap_time is not None else "",
        "pct_complete":  round(metrics.pct_complete, 1),
        "max_cte":       round(metrics.max_cte, 2),
        "mean_cte":      round(metrics.mean_cte, 2),
        "min_clearance": round(clr, 2) if clr != float('inf') else "",
        "peak_speed":    round(metrics.peak_speed, 2),
        "alt_var":       round(metrics.alt_var, 4),
        "alt_range":     round(metrics.alt_range, 2),
        "crash_object":  crash_object,
    }


# ============================================================================
# ===[ SWEEP: run all configs, write per-trial CSV ]===
# ============================================================================
# ─────────────────────────────────────────────────────────────────────────────
#  RUN THE SWEEP
# ─────────────────────────────────────────────────────────────────────────────
# All output (per-trial CSV, summary CSV, legend) goes in a 'results' subfolder next to
# this script, created if missing.
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT_DIR, exist_ok=True)

DETAIL_FIELDS = ["controller", "rep", "lookahead", "velocity", "drivetrain", "extra", "outcome",
                 "lap_time", "pct_complete", "max_cte", "mean_cte",
                 "min_clearance", "peak_speed", "alt_var", "alt_range", "crash_object"]


def save_detail(all_rows, detail_path):
    """Rewrite the per-trial CSV from everything collected so far, after each trial, so
    the file is always current AND partial data survives an interruption. Tolerates the
    file being locked (e.g. open in Excel) - it just retries next trial."""
    try:
        with open(detail_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=DETAIL_FIELDS)
            w.writeheader()
            w.writerows(all_rows)
    except OSError:
        print("    (note: results CSV is locked - is it open in Excel? will retry next trial)")


def run_configs(configs, reps=REPEATS, label="sweep"):
    """Run a list of configs `reps` times each; save detail+summary+legend; return rows.

    label='sweep' is the full benchmark (writes sweep_summary_*.csv, which make_report.py
    looks for). A single-method test passes its own label, so it never overwrites a real
    sweep's files. CSVs are rewritten after every trial, so a Ctrl-C still leaves data.
    """
    all_rows = []
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    detail_path  = os.path.join(OUT_DIR, f"{label}_results_{stamp}.csv")
    summary_path = os.path.join(OUT_DIR, f"{label}_summary_{stamp}.csv")
    n_trials = len(configs) * reps
    print(f"\nRunning {len(configs)} configs x {reps} reps = {n_trials} trials")
    print(f"Results being written to: {detail_path}\n")
    for ci, cfg in enumerate(configs):
        for rep in range(1, reps + 1):
            print(f"[{ci+1}/{len(configs)}] {cfg['controller']} "
                  f"la={cfg['lookahead']} v={cfg['velocity']} dt={cfg['drivetrain']} "
                  f"{cfg['extra']} - rep {rep}/{reps}")
            row = run_trial(cfg, rep)
            all_rows.append(row)
            save_detail(all_rows, detail_path)      # rewrite the CSV after every trial
            print(f"    -> {row['outcome']:8} lap={row['lap_time']} "
                  f"pct={row['pct_complete']} maxCTE={row['max_cte']} "
                  f"minClr={row['min_clearance']} peakV={row['peak_speed']} "
                  f"altVar={row['alt_var']} altRange={row['alt_range']}")
    save_summary(all_rows, summary_path)
    save_legend()
    print(f"\nDetail : {detail_path}")
    print(f"Summary: {summary_path}")
    return all_rows


def run_sweep():
    """Full benchmark: every controller x parameter combination from make_configs()."""
    return run_configs(make_configs(), reps=REPEATS, label="sweep")


# ============================================================================
# ===[ SUMMARY: aggregate repeats, write summary CSV ]===
# ============================================================================
# ─────────────────────────────────────────────────────────────────────────────
#  SAVE SUMMARY  (one row per configuration, repeats aggregated — for graphing)
# ─────────────────────────────────────────────────────────────────────────────

def save_summary(all_rows, summary_path):
    """Aggregate the repeats into one row per configuration (mean +/- std) and write CSV."""
    summary_fields = ["controller", "lookahead", "velocity", "drivetrain", "extra", "n", "success_rate",
                      "mean_lap_time", "std_lap_time", "mean_pct_complete",
                      "mean_max_cte", "mean_min_clearance", "mean_peak_speed",
                      "mean_alt_var", "mean_alt_range"]

    groups = {}
    for r in all_rows:
        groups.setdefault((r["controller"], r["lookahead"], r["velocity"], r["drivetrain"], r["extra"]), []).append(r)

    def _avg(rows, field):
        vals = [x[field] for x in rows if isinstance(x[field], (int, float))]
        return round(statistics.mean(vals), 2) if vals else ""

    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary_fields)
        w.writeheader()
        for (controller, la, v, drivetrain, extra), rows in groups.items():
            # reset_fail is a HARNESS failure (couldn't return the drone to start), not a
            # controller failure, so it's excluded from the success-rate denominator —
            # otherwise a teleport hiccup would unfairly drag a good method's score down.
            valid = [x for x in rows if x["outcome"] != "reset_fail"]
            successes = [x for x in valid if x["outcome"] == "success"]
            laps = [x["lap_time"] for x in successes if isinstance(x["lap_time"], (int, float))]
            w.writerow({
                "controller": controller, "lookahead": la, "velocity": v,
                "drivetrain": drivetrain, "extra": extra,
                "n": len(valid),
                "success_rate": round(100.0 * len(successes) / len(valid), 1) if valid else "",
                "mean_lap_time": round(statistics.mean(laps), 2) if laps else "",
                "std_lap_time": round(statistics.pstdev(laps), 2) if len(laps) > 1 else (0.0 if laps else ""),
                "mean_pct_complete":  _avg(rows, "pct_complete"),
                "mean_max_cte":       _avg(rows, "max_cte"),
                "mean_min_clearance": _avg(rows, "min_clearance"),
                "mean_peak_speed":    _avg(rows, "peak_speed"),
                "mean_alt_var":       _avg(rows, "alt_var"),
                "mean_alt_range":     _avg(rows, "alt_range"),
            })
    print(f"Per-config summary saved to: {summary_path}")


# ============================================================================
# ===[ LEGEND: plain-English explanation of every column ]===
# ============================================================================
# Written as its own little CSV so it opens in Excel as a simple two-column
# reference table, WITHOUT cluttering the actual data files. The "file" column
# says where each variable shows up: the per-trial results, the per-config
# summary, or both. This legend is identical every run, so it's overwritten.
column_glossary = [
    ("file",    "column",          "meaning"),
    ("both",    "controller",      "Which controller + path was flown: pursuit_raw/cubic/quintic (pure pursuit on "
                                    "the raw A*, cubic, or quintic path), cubic_direct/quintic_direct (follow the "
                                    "spline coordinates directly via moveOnPathAsync, no pursuit), corner_cubic "
                                    "(slows at corners, hard z-hold), corner_soft (corner-aware speed + SOFT altitude "
                                    "hold — the combined method), or variable_speed (self-tuning streamer)."),
    ("detail",  "rep",             "Repeat number for this configuration (1..REPEATS); repeats let us report mean +/- spread."),
    ("both",    "lookahead",       "Pure-pursuit lookahead distance in metres (how far ahead the drone aims). "
                                    "Blank for controllers that don't use it (the *_direct and variable_speed methods)."),
    ("both",    "velocity",        "Target / max speed parameter in m/s for the run. Blank if the controller sets its own speed."),
    ("both",    "drivetrain",      "Drivetrain mode: ForwardOnly (nose points along the direction of travel) or "
                                    "MaxDOF (MaxDegreeOfFreedom — yaw held fixed while moving). Every test is run under both."),
    ("both",    "extra",           "Extra config notes (e.g. 'v_min=8', 'internal params')."),
    ("detail",  "outcome",         "Result of the run: success (reached goal), crash (hit a wall), "
                                    "stuck (stopped making progress), timeout (ran out of time), error, or "
                                    "reset_fail (drone couldn't be returned to start — harness issue, not a "
                                    "controller failure; excluded from success_rate)."),
    ("detail",  "lap_time",        "Seconds from start to goal. Only meaningful when outcome = success."),
    ("detail",  "pct_complete",    "How far along the course the drone got, 0-100%. Distinguishes a crash at 95% from one at 10%."),
    ("detail",  "max_cte",         "Max cross-track error (m): the FARTHEST the drone ever strayed from the A* centerline."),
    ("detail",  "mean_cte",        "Average cross-track error (m) over the whole run: how tightly it tracked the line on average."),
    ("detail",  "min_clearance",   "Closest the drone ever got to a wall surface (m). Negative means it clipped/entered a wall."),
    ("detail",  "peak_speed",      "Fastest horizontal speed actually reached during the run (m/s)."),
    ("detail",  "alt_var",         "Altitude variance (m^2): how much the height (z) wobbled. Lower = flatter, more level flight."),
    ("detail",  "alt_range",       "Altitude peak-to-peak swing (m): highest minus lowest z reached during the run."),
    ("detail",  "crash_object",    "On a crash, the name of the object hit; on an error, the error message. Blank otherwise."),
    ("summary", "n",               "Number of repeats aggregated into this configuration's row."),
    ("summary", "success_rate",    "Percent of the repeats that reached the goal (0-100%)."),
    ("summary", "mean_lap_time",   "Average lap time over the SUCCESSFUL repeats (s)."),
    ("summary", "std_lap_time",    "Standard deviation of lap time over successful repeats (s): consistency (lower = more repeatable)."),
    ("summary", "mean_pct_complete","Average course completion across the repeats (%)."),
    ("summary", "mean_max_cte",    "Average of each repeat's max cross-track error (m)."),
    ("summary", "mean_min_clearance","Average closest wall clearance across the repeats (m)."),
    ("summary", "mean_peak_speed", "Average peak speed across the repeats (m/s)."),
    ("summary", "mean_alt_var",    "Average altitude variance across the repeats (m^2): lower = steadier height."),
    ("summary", "mean_alt_range",  "Average altitude swing across the repeats (m)."),
]
def save_legend():
    """Write the plain-English column glossary (identical every run, so overwritten)."""
    legend_path = os.path.join(OUT_DIR, "sweep_legend.csv")
    try:
        with open(legend_path, "w", newline="") as f:
            csv.writer(f).writerows(column_glossary)
        print(f"Column legend saved to: {legend_path}")
    except OSError:
        print("    (note: legend CSV is locked - is it open in Excel? skipped)")


#end_time = time.time()


#print(f"Lap Time: {end_time-start_time:.2f} seconds")   

# ============================================================================
# ===[ SHUTDOWN: land + disarm ]===
# ============================================================================
def shutdown():
    """Land + disarm at the end of a session."""
    client.landAsync(vehicle_name="drone_1").join()
    client.armDisarm(False, vehicle_name="drone_1")


# ============================================================================
# ===[ PRESETS: one good config per method, for testing methods individually ]===
# ============================================================================
# Each preset is a ready-to-fly config (same shape as make_configs() entries) with
# sensible defaults drawn from the sweep data. run_method("name") flies just that one.
_FWD = airsim.DrivetrainType.ForwardOnly
_DOF = airsim.DrivetrainType.MaxDegreeOfFreedom

PRESETS = {
    # The 18.2s line: SOFT altitude hold (alt_hold=False) carries speed at v=10.
    "pursuit_raw": {
        "controller": "pursuit_raw", "lookahead": 8.0, "velocity": 10.0,
        "drivetrain": "ForwardOnly", "extra": "alt_hold=False",
        "run": lambda m: pure_pursuit_fly(
            client, "drone_1", raw_path, target_altitude=WALL_HEIGHT,
            lookahead_dist=8.0, max_speed=10.0, goal_radius=1.0, control_hz=40.0,
            drivetrain=_FWD, metrics=m, max_time=TRIAL_TIMEOUT, alt_hold=False),
    },
    # Same line with the HARD z-hold (alt_hold=True): flatter altitude, but v=10 clips
    # corners, so this one uses the safe v=8 (the A/B partner for the regression).
    "pursuit_raw_hold": {
        "controller": "pursuit_raw", "lookahead": 8.0, "velocity": 8.0,
        "drivetrain": "ForwardOnly", "extra": "alt_hold=True",
        "run": lambda m: pure_pursuit_fly(
            client, "drone_1", raw_path, target_altitude=WALL_HEIGHT,
            lookahead_dist=8.0, max_speed=8.0, goal_radius=1.0, control_hz=40.0,
            drivetrain=_FWD, metrics=m, max_time=TRIAL_TIMEOUT, alt_hold=True),
    },
    "pursuit_cubic": {
        "controller": "pursuit_cubic", "lookahead": 8.0, "velocity": 10.0,
        "drivetrain": "ForwardOnly", "extra": "alt_hold=False",
        "run": lambda m: pure_pursuit_fly(
            client, "drone_1", spline_path, target_altitude=WALL_HEIGHT,
            lookahead_dist=8.0, max_speed=10.0, goal_radius=1.0, control_hz=40.0,
            drivetrain=_FWD, metrics=m, max_time=TRIAL_TIMEOUT, alt_hold=False),
    },
    "pursuit_quintic": {
        "controller": "pursuit_quintic", "lookahead": 10.0, "velocity": 8.0,
        "drivetrain": "ForwardOnly", "extra": "alt_hold=False",
        "run": lambda m: pure_pursuit_fly(
            client, "drone_1", smooth_path, target_altitude=WALL_HEIGHT,
            lookahead_dist=10.0, max_speed=8.0, goal_radius=1.0, control_hz=40.0,
            drivetrain=_FWD, metrics=m, max_time=TRIAL_TIMEOUT, alt_hold=False),
    },
    "cubic_direct": {
        "controller": "cubic_direct", "lookahead": "", "velocity": 8.0,
        "drivetrain": "MaxDOF", "extra": "",
        "run": lambda m: direct_path_fly(
            client, "drone_1", spline_path, 8.0,
            drivetrain=_DOF, goal_radius=1.0, control_hz=20.0,
            metrics=m, max_time=TRIAL_TIMEOUT),
    },
    "quintic_direct": {
        "controller": "quintic_direct", "lookahead": "", "velocity": 8.0,
        "drivetrain": "MaxDOF", "extra": "",
        "run": lambda m: direct_path_fly(
            client, "drone_1", smooth_path, 8.0,
            drivetrain=_DOF, goal_radius=1.0, control_hz=20.0,
            metrics=m, max_time=TRIAL_TIMEOUT),
    },
    "corner_cubic": {
        # Tuned 2026-06-23 to stop the mid-maze corner wall-strikes (was clipping at ~52%).
        # The startup ramp fixed the launch floor-strike; these tighten the CORNERS instead:
        # smaller turn lookahead (9->5) so the carrot doesn't aim across the inside wall,
        # brake earlier (corner_lookahead 3->4), slower corner speed (v_min 8->6) to cut drift
        # into the outside wall, and a finer 40 Hz loop. Raise v_min back up for speed once it
        # reliably completes the lap.
        "controller": "corner_cubic", "lookahead": 5.0, "velocity": 10.0,
        "drivetrain": "MaxDOF", "extra": "v_min=6",
        "run": lambda m: pure_pursuit_corner_speed(
            client, "drone_1", spline_path, simplified, fixed_z=WALL_HEIGHT,
            lookahead_dist=12.0, lookahead_dist_turn=5.0, v_max=10.0, v_min=6.0,
            corner_lookahead=4, goal_radius=1.0, control_hz=40.0,
            drivetrain=_DOF, metrics=m, max_time=TRIAL_TIMEOUT),
    },
    "variable_speed": {
        "controller": "variable_speed", "lookahead": "", "velocity": "",
        "drivetrain": "ForwardOnly", "extra": "internal params",
        "run": lambda m: drone_variable_speed(
            metrics=m, max_time=TRIAL_TIMEOUT, drivetrain=_FWD),
    },
    # The COMBINED method: corner-aware speed + soft hold. Cubic spline, fast straights
    # (v_max=16) shedding to the champion's safe corner speed (v_min=9). Aiming sub-18.2 s.
    "corner_soft": {
        "controller": "corner_soft", "lookahead": "", "velocity": 16.0,
        "drivetrain": "ForwardOnly", "extra": "vmin=9,cl=4,spline",
        "run": lambda m: pure_pursuit_corner_soft(
            client, "drone_1", spline_path, simplified, target_altitude=WALL_HEIGHT,
            lookahead_straight=12.0, lookahead_turn=7.0, v_max=16.0, v_min=9.0,
            corner_lookahead=4, goal_radius=1.0, control_hz=40.0,
            drivetrain=_FWD, metrics=m, max_time=TRIAL_TIMEOUT),
    },
}


def run_method(name, reps=REPEATS):
    """Fly ONE method on its own (quick iteration on a single controller)."""
    if name not in PRESETS:
        print(f"Unknown method '{name}'. Available: {', '.join(PRESETS)}")
        return None
    return run_configs([PRESETS[name]], reps=reps, label=name)


# ============================================================================
# ===[ ENTRY POINT: choose what to run ]===
# ============================================================================
if __name__ == "__main__":
    # You can also call these directly instead of using the menu, e.g.:
    #   run_sweep()                  # full benchmark
    #   run_method("pursuit_raw")    # one method, REPEATS times
    print("\nAvailable methods:", ", ".join(PRESETS))
    print("Enter a method name to test it, 'sweep' for the full benchmark,")
    print("'tonight' for the focused v=10-revival + corner_soft test set,")
    print("'verify13' to re-fly the three MaxDOF configs with bogus ~13 s laps,")
    print("or 'all' to run one rep of every method.")
    choice = input("> ").strip()
    if choice == "sweep":
        run_sweep()
    elif choice == "tonight":
        run_configs(make_configs_tonight(), reps=REPEATS, label="tonight")
    elif choice == "verify13":
        # Re-fly the three MaxDOF configs that posted physically-impossible ~13 s laps,
        # to expose the fluke rep behind the bad mean (see make_configs_verify13).
        run_configs(make_configs_verify13(), reps=REPEATS, label="verify13")
    elif choice == "all":
        for _name in PRESETS:
            run_method(_name, reps=1)
    elif choice in PRESETS:
        run_method(choice)
    else:
        print(f"Nothing matched '{choice}'. Available: {', '.join(PRESETS)}")
    shutdown()
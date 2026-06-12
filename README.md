# Multi-agent-exploration

Utilities for generating an occupancy-grid maze and spawning its walls into an
AirSim-enabled Unreal Engine level.

## Setup

Create a Python environment and install the maze-generation dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

AirSim's legacy PyPI package may require installing its build dependencies in
order:

```powershell
.\.venv\Scripts\python.exe -m pip install setuptools wheel msgpack-rpc-python backports.ssl_match_hostname
.\.venv\Scripts\python.exe -m pip install --no-build-isolation airsim
```

In Unreal, create and compile a Blueprint actor named `MazeCube` containing a
visible 1-meter cube with collision enabled. Start Play mode before spawning.

## Generate And Spawn

This command generates a tagged maze, saves its CSV/PNG/waypoint mapping, and
spawns it into AirSim without terminal prompts:

```powershell
.\.venv\Scripts\python.exe generate_and_spawn_maze.py `
  --tag maze_01 `
  --width 10 `
  --height 10 `
  --seed 7 `
  --algorithm prims `
  --asset MazeCube `
  --blueprint `
  --cell-size 3 `
  --wall-height 3 `
  --ground-z 3 `
  --mesh-size 1 `
  --forward auto `
  --no-show `
  --yes
```

Outputs are written to `outputs/maze_grid/<tag>/`:

- `occupancy_grid.csv`: `0` is free space and `1` is a wall.
- `occupancy_grid.png`: maze preview.
- `free_cell_waypoints.csv`: maps each free `(row, col)` to AirSim NED `(x, y)`.

`--forward auto` rotates the maze so the start cell's opening maps to AirSim
`+X`, directly ahead of a yaw-zero drone. An A* path can therefore be converted
using `free_cell_waypoints.csv` and sent to `moveToPositionAsync`.

Run interactively by omitting the parameters:

```powershell
.\.venv\Scripts\python.exe generate_and_spawn_maze.py
```

Use `--ground-z` to align wall bottoms with the floor. AirSim NED uses positive
Z downward. `--mesh-size` must match the unscaled source cube size; for
Unreal's standard 1-meter cube, use `--mesh-size 1`.

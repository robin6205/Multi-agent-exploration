# AirSim Maze Generator and Spawner

Generate a randomized occupancy-grid maze, save it as CSV and PNG, and spawn
the walls into a running AirSim Unreal environment.

## Requirements

- Python 3.10 or newer
- A running AirSim Unreal executable
- The AirSim Python client
- A cooked Unreal Blueprint asset named `MazeCube`
- A valid AirSim settings file at `%USERPROFILE%\Documents\AirSim\settings.json`

The packaged Unreal project must expose `MazeCube` through AirSim's asset
registry. The included workflow treats `MazeCube` as a Blueprint by default.

## Installation

```powershell
git clone https://github.com/robin6205/Multi-agent-exploration.git
cd Multi-agent-exploration

py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If `py` is unavailable, use another Python 3.10+ executable.

## AirSim Settings

Example `%USERPROFILE%\Documents\AirSim\settings.json`:

```json
{
  "SettingsVersion": 1.2,
  "SimMode": "Multirotor",
  "PawnPaths": {
    "BP_DJIMatrice": {
      "PawnBP": "Class'/AirSim/Blueprints/BP_DJIMatrice.BP_DJIMatrice_C'"
    }
  },
  "Vehicles": {
    "Drone1": {
      "VehicleType": "SimpleFlight",
      "PawnPath": "BP_DJIMatrice"
    }
  }
}
```

Use `/AirSim/Blueprints/...` for Blueprint assets stored inside the AirSim
plugin. A `/Game/Blueprints/...` path will fail unless that asset actually
exists under the project's `Content/Blueprints` directory.

## Run

Start the packaged Unreal executable first, then run:

```powershell
.\.venv\Scripts\python.exe generate_and_spawn_maze.py
```

Non-interactive example:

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
  --mesh-size 3 `
  --ip 127.0.0.1 `
  --no-show `
  --yes
```

Generated CSV, PNG, and waypoint files are written under
`outputs/maze_grid/<tag>/`.

## Files

- `generate_and_spawn_maze.py`: guided end-to-end workflow
- `generate_maze_grid.py`: maze generation and visualization
- `spawn_airsim_maze.py`: AirSim coordinate conversion and wall spawning

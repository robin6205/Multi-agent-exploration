from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


@dataclass(frozen=True)
class WallSpawn:
    name: str
    row: int
    col: int
    x: float
    y: float
    z: float
    scale_x: float
    scale_y: float
    scale_z: float


HEADING_OFFSETS = {
    "N": (-1, 0),
    "E": (0, 1),
    "S": (1, 0),
    "W": (0, -1),
}
RIGHT_OF_HEADING = {"N": "E", "E": "S", "S": "W", "W": "N"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Spawn an occupancy-grid maze in an AirSim Unreal level."
    )
    parser.add_argument(
        "--grid",
        type=Path,
        default=Path("outputs/maze_grid/occupancy_grid.csv"),
        help="CSV occupancy grid where 1 is wall and 0 is free.",
    )
    parser.add_argument(
        "--asset",
        default="MazeCube",
        help="AirSim-visible Unreal asset name returned by simListAssets().",
    )
    parser.add_argument(
        "--blueprint",
        action="store_true",
        help="Spawn the asset as an Unreal Blueprint rather than a static mesh.",
    )
    parser.add_argument(
        "--check-asset",
        action="store_true",
        help="Check simListAssets() before spawning; this may be slow in large projects.",
    )
    parser.add_argument(
        "--cell-size",
        type=float,
        default=2.0,
        help="Grid-cell width and depth in meters.",
    )
    parser.add_argument(
        "--wall-height",
        type=float,
        default=2.0,
        help="Wall height in meters.",
    )
    parser.add_argument(
        "--ground-z",
        type=float,
        default=0.0,
        help="Floor height in AirSim NED meters; positive values move walls downward.",
    )
    parser.add_argument(
        "--forward",
        choices=["auto", "N", "E", "S", "W"],
        default="auto",
        help="Grid heading mapped to AirSim +X; auto uses the start-cell opening.",
    )
    parser.add_argument(
        "--mesh-size",
        type=float,
        default=1.0,
        help="Unscaled cube side length in meters.",
    )
    parser.add_argument(
        "--prefix",
        default="MazeWall",
        help="Prefix used for spawned wall actor names and cleanup.",
    )
    parser.add_argument(
        "--ip",
        default="",
        help="AirSim server IP address. Empty uses the local default.",
    )
    parser.add_argument(
        "--no-clear",
        action="store_true",
        help="Do not remove previously spawned actors with the same prefix.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print spawn coordinates without connecting to AirSim.",
    )
    return parser


def load_occupancy_grid(path: Path) -> np.ndarray:
    try:
        grid = np.loadtxt(path, delimiter=",", dtype=np.int8, ndmin=2)
    except OSError as exc:
        raise ValueError(f"Could not read occupancy grid: {path}") from exc
    except ValueError as exc:
        raise ValueError(f"Occupancy grid is not a rectangular numeric CSV: {path}") from exc

    values = set(int(value) for value in np.unique(grid))
    if not values <= {0, 1}:
        raise ValueError(
            f"Occupancy grid must contain only 0 and 1; found: {sorted(values)}"
        )
    if not np.any(grid == 0):
        raise ValueError("Occupancy grid has no free cell to use as the origin")
    return grid


def first_free_cell(grid: np.ndarray) -> tuple[int, int]:
    row, col = np.argwhere(grid == 0)[0]
    return int(row), int(col)


def start_forward_heading(grid: np.ndarray) -> str:
    row, col = first_free_cell(grid)
    openings = [
        heading
        for heading, (dr, dc) in HEADING_OFFSETS.items()
        if 0 <= row + dr < grid.shape[0]
        and 0 <= col + dc < grid.shape[1]
        and int(grid[row + dr, col + dc]) == 0
    ]
    if not openings:
        raise ValueError("Start cell has no free neighboring cell")
    return openings[0]


def cell_to_ned_xy(
    cell: tuple[int, int],
    origin: tuple[int, int],
    cell_size: float,
    forward_heading: str,
) -> tuple[float, float]:
    row_delta = cell[0] - origin[0]
    col_delta = cell[1] - origin[1]
    forward = HEADING_OFFSETS[forward_heading]
    right = HEADING_OFFSETS[RIGHT_OF_HEADING[forward_heading]]
    x = (row_delta * forward[0] + col_delta * forward[1]) * cell_size
    y = (row_delta * right[0] + col_delta * right[1]) * cell_size
    return x, y


def save_free_cell_waypoints(
    grid: np.ndarray,
    path: Path,
    cell_size: float,
    forward_heading: str,
) -> None:
    origin = first_free_cell(grid)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["row", "col", "x", "y"])
        writer.writeheader()
        for row, col in np.argwhere(grid == 0):
            x, y = cell_to_ned_xy(
                (int(row), int(col)), origin, cell_size, forward_heading
            )
            writer.writerow({"row": int(row), "col": int(col), "x": x, "y": y})


def wall_spawns(
    grid: np.ndarray,
    cell_size: float,
    wall_height: float,
    mesh_size: float,
    prefix: str,
    ground_z: float = 0.0,
    forward_heading: str = "N",
) -> list[WallSpawn]:
    if cell_size <= 0 or wall_height <= 0 or mesh_size <= 0:
        raise ValueError("Cell size, wall height, and mesh size must be positive")
    if not prefix or re.search(r"[^A-Za-z0-9_]", prefix):
        raise ValueError("Prefix must contain only letters, numbers, and underscores")

    origin_row, origin_col = first_free_cell(grid)
    wall_scale = cell_size / mesh_size
    height_scale = wall_height / mesh_size
    spawns = []

    for row, col in np.argwhere(grid == 1):
        row = int(row)
        col = int(col)
        x, y = cell_to_ned_xy(
            (row, col), (origin_row, origin_col), cell_size, forward_heading
        )
        spawns.append(
            WallSpawn(
                name=f"{prefix}_r{row}_c{col}",
                row=row,
                col=col,
                x=x,
                y=y,
                z=ground_z - wall_height / 2.0,
                scale_x=wall_scale,
                scale_y=wall_scale,
                scale_z=height_scale,
            )
        )
    return spawns


def import_airsim() -> Any:
    try:
        import airsim
    except ImportError as exc:
        raise RuntimeError(
            "The AirSim Python client is not installed. Install the client matching "
            "your AirSim build, or run with --dry-run."
        ) from exc
    return airsim


def clear_existing_walls(client: Any, prefix: str) -> int:
    pattern = rf"^{re.escape(prefix)}_r[0-9]+_c[0-9]+.*"
    names = client.simListSceneObjects(pattern)
    return sum(bool(client.simDestroyObject(name)) for name in names)


def spawn_walls(
    client: Any,
    airsim: Any,
    asset: str,
    spawns: Iterable[WallSpawn],
    is_blueprint: bool = False,
) -> tuple[int, list[str]]:
    spawned = 0
    failed = []
    rotation = airsim.Quaternionr()

    for wall in spawns:
        position = airsim.Vector3r(wall.x, wall.y, wall.z)
        pose = airsim.Pose(position, rotation)
        scale = airsim.Vector3r(wall.scale_x, wall.scale_y, wall.scale_z)
        spawned_name = client.simSpawnObject(
            wall.name, asset, pose, scale, False, is_blueprint
        )
        if not spawned_name:
            failed.append(wall.name)
            continue

        # Blueprint construction can override the spawn-time actor scale.
        if is_blueprint and not client.simSetObjectScale(spawned_name, scale):
            failed.append(spawned_name)
            continue
        spawned += 1
    return spawned, failed


def print_summary(
    grid: np.ndarray,
    spawns: list[WallSpawn],
    cell_size: float,
    wall_height: float,
    ground_z: float,
    forward_heading: str,
) -> None:
    origin = first_free_cell(grid)
    print(f"Grid: {grid.shape[0]} rows x {grid.shape[1]} columns")
    print(f"Walls: {len(spawns)}")
    print(f"Origin: first free cell row={origin[0]}, col={origin[1]} -> NED (0, 0, 0)")
    print(f"Dimensions: {cell_size:g}m cells, {wall_height:g}m wall height")
    print(f"Floor: NED Z={ground_z:g}m")
    print(f"Forward: grid {forward_heading} -> AirSim +X")


def main() -> None:
    args = build_parser().parse_args()
    grid = load_occupancy_grid(args.grid)
    forward_heading = (
        start_forward_heading(grid) if args.forward == "auto" else args.forward
    )
    spawns = wall_spawns(
        grid,
        cell_size=args.cell_size,
        wall_height=args.wall_height,
        mesh_size=args.mesh_size,
        prefix=args.prefix,
        ground_z=args.ground_z,
        forward_heading=forward_heading,
    )
    print_summary(
        grid,
        spawns,
        args.cell_size,
        args.wall_height,
        args.ground_z,
        forward_heading,
    )

    if args.dry_run:
        print("Dry run; first five wall spawns:")
        for wall in spawns[:5]:
            print(
                f"  {wall.name}: NED=({wall.x:g}, {wall.y:g}, {wall.z:g}), "
                f"scale=({wall.scale_x:g}, {wall.scale_y:g}, {wall.scale_z:g})"
            )
        return

    airsim = import_airsim()
    client = airsim.VehicleClient(ip=args.ip)
    client.confirmConnection()

    if args.check_asset:
        assets = client.simListAssets()
        if args.asset not in assets:
            matches = [name for name in assets if args.asset.lower() in name.lower()]
            hint = f" Similar assets: {', '.join(matches[:10])}" if matches else ""
            raise RuntimeError(
                f"Asset '{args.asset}' was not returned by simListAssets().{hint}"
            )

    if not args.no_clear:
        cleared = clear_existing_walls(client, args.prefix)
        print(f"Cleared {cleared} existing wall actors")

    spawned, failed = spawn_walls(
        client,
        airsim,
        args.asset,
        spawns,
        is_blueprint=args.blueprint,
    )
    print(f"Spawned {spawned} of {len(spawns)} walls using asset '{args.asset}'")
    if failed:
        preview = ", ".join(failed[:10])
        raise RuntimeError(
            f"AirSim failed to spawn {len(failed)} walls. First failures: {preview}"
        )


if __name__ == "__main__":
    main()

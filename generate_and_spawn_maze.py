from __future__ import annotations

import argparse
import re
from pathlib import Path

from generate_maze_grid import (
    ALGORITHMS,
    generate_maze_grid,
    save_and_show_plot,
    save_grid_csv,
)
from spawn_airsim_maze import (
    clear_existing_walls,
    import_airsim,
    print_summary,
    save_free_cell_waypoints,
    spawn_walls,
    start_forward_heading,
    wall_spawns,
)


def prompt_str(label: str, default: str) -> str:
    value = input(f"{label} [{default}]: ").strip()
    return value or default


def prompt_int(label: str, default: int) -> int:
    value = input(f"{label} [{default}]: ").strip()
    return default if not value else int(value)


def prompt_float(label: str, default: float) -> float:
    value = input(f"{label} [{default:g}]: ").strip()
    return default if not value else float(value)


def prompt_bool(label: str, default: bool) -> bool:
    suffix = "Y/n" if default else "y/N"
    value = input(f"{label} [{suffix}]: ").strip().lower()
    if not value:
        return default
    if value in {"y", "yes"}:
        return True
    if value in {"n", "no"}:
        return False
    raise ValueError("Enter yes or no")


def normalized_tag(value: str) -> str:
    tag = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip()).strip("_-")
    if not tag:
        raise ValueError("Run tag must contain at least one letter or number")
    return tag


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate, save, plot, and spawn a tagged maze in AirSim."
    )
    parser.add_argument("--tag")
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--algorithm", choices=sorted(ALGORITHMS))
    parser.add_argument("--asset")
    parser.add_argument("--blueprint", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--cell-size", type=float)
    parser.add_argument("--wall-height", type=float)
    parser.add_argument("--ground-z", type=float)
    parser.add_argument("--mesh-size", type=float)
    parser.add_argument("--forward", choices=["auto", "N", "E", "S", "W"], default="auto")
    parser.add_argument("--ip")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Accept spawn confirmations without prompting.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save the maze plot without opening it.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    print("Guided Maze Generation and AirSim Spawn")
    print("Press Enter to accept each default.")
    print()

    tag = normalized_tag(args.tag or prompt_str("Run tag", "maze_01"))
    width = args.width if args.width is not None else prompt_int("Maze width", 12)
    height = args.height if args.height is not None else prompt_int("Maze height", 12)
    seed = args.seed if args.seed is not None else prompt_int("Random seed", 7)
    algorithm = (args.algorithm or prompt_str("Maze algorithm", "prims")).lower()
    if algorithm not in ALGORITHMS:
        raise ValueError(
            f"Unknown algorithm '{algorithm}'. Choose from: {', '.join(sorted(ALGORITHMS))}"
        )
    if width < 3 or height < 3:
        raise ValueError("Maze width and height must each be at least 3")

    output_dir = Path("outputs/maze_grid") / tag
    grid_path = output_dir / "occupancy_grid.csv"
    plot_path = output_dir / "occupancy_grid.png"

    print()
    print("Generating maze...")
    grid = generate_maze_grid(width, height, seed, algorithm)
    save_grid_csv(grid, grid_path)
    if not args.no_show:
        print("The saved maze plot will open in your default image viewer.")
    save_and_show_plot(grid, plot_path, show=not args.no_show)
    print(f"Saved occupancy grid: {grid_path.resolve()}")
    print(f"Saved plot image: {plot_path.resolve()}")
    print()

    if not args.yes and not prompt_bool("Continue to AirSim spawning", True):
        print("Maze generated; AirSim spawn skipped.")
        return

    asset = args.asset or prompt_str("Unreal asset name", "MazeCube")
    is_blueprint = (
        args.blueprint
        if args.blueprint is not None
        else prompt_bool("Is this asset a Blueprint", True)
    )
    cell_size = (
        args.cell_size
        if args.cell_size is not None
        else prompt_float("Cell size in meters", 2.0)
    )
    wall_height = (
        args.wall_height
        if args.wall_height is not None
        else prompt_float("Wall height in meters", 3.0)
    )
    ground_z = (
        args.ground_z
        if args.ground_z is not None
        else prompt_float("Floor NED Z in meters", 1.0)
    )
    forward_heading = (
        start_forward_heading(grid) if args.forward == "auto" else args.forward
    )
    mesh_size = (
        args.mesh_size
        if args.mesh_size is not None
        else prompt_float("Unscaled cube size in meters", 1.0)
    )
    ip = args.ip if args.ip is not None else prompt_str("AirSim server IP (blank means local)", "")
    prefix = f"MazeWall_{tag.replace('-', '_')}"

    spawns = wall_spawns(
        grid,
        cell_size=cell_size,
        wall_height=wall_height,
        mesh_size=mesh_size,
        prefix=prefix,
        ground_z=ground_z,
        forward_heading=forward_heading,
    )
    waypoint_path = output_dir / "free_cell_waypoints.csv"
    save_free_cell_waypoints(grid, waypoint_path, cell_size, forward_heading)
    print()
    print_summary(grid, spawns, cell_size, wall_height, ground_z, forward_heading)
    print(f"Saved AirSim waypoints: {waypoint_path.resolve()}")
    print(f"Asset: {asset} ({'Blueprint' if is_blueprint else 'static mesh'})")
    print(f"Actor prefix: {prefix}")
    if not args.yes and not prompt_bool("Spawn this maze now", True):
        print("AirSim spawn skipped.")
        return

    airsim = import_airsim()
    client = airsim.VehicleClient(ip=ip)
    client.confirmConnection()
    cleared = clear_existing_walls(client, prefix)
    print(f"Cleared {cleared} existing actors for tag '{tag}'")

    spawned, failed = spawn_walls(
        client,
        airsim,
        asset,
        spawns,
        is_blueprint=is_blueprint,
    )
    print(f"Spawned {spawned} of {len(spawns)} walls")
    if failed:
        raise RuntimeError(
            f"Failed to spawn or scale {len(failed)} walls. "
            f"First failures: {', '.join(failed[:10])}"
        )


if __name__ == "__main__":
    main()

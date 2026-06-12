from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ALGORITHMS = {
    "aldous_broder": "mazelib.generate.AldousBroder:AldousBroder",
    "backtracking": "mazelib.generate.BacktrackingGenerator:BacktrackingGenerator",
    "binary_tree": "mazelib.generate.BinaryTree:BinaryTree",
    "prims": "mazelib.generate.Prims:Prims",
}


def prompt_int(label: str, default: int) -> int:
    value = input(f"{label} [{default}]: ").strip()
    return default if not value else int(value)


def prompt_str(label: str, default: str) -> str:
    value = input(f"{label} [{default}]: ").strip()
    return default if not value else value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate, save, and visualize a maze occupancy grid."
    )
    parser.add_argument("--width", type=int, help="Maze generator width.")
    parser.add_argument("--height", type=int, help="Maze generator height.")
    parser.add_argument("--seed", type=int, help="Random seed.")
    parser.add_argument("--algorithm", choices=sorted(ALGORITHMS), help="Maze algorithm.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory for the CSV grid and plot image.",
    )
    parser.add_argument(
        "--basename",
        help="Base file name for saved outputs, without extension.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save outputs without opening the plot window.",
    )
    return parser


def resolve_params(args: argparse.Namespace) -> argparse.Namespace:
    interactive = not any(
        getattr(args, name) is not None
        for name in ["width", "height", "seed", "algorithm", "output_dir", "basename"]
    )
    if interactive:
        print("Maze Occupancy Grid Generator")
        print("Press Enter to accept defaults.")

    width = args.width if args.width is not None else prompt_int("Maze width", 12)
    height = args.height if args.height is not None else prompt_int("Maze height", 12)
    seed = args.seed if args.seed is not None else prompt_int("Random seed", 7)
    algorithm = (
        args.algorithm
        if args.algorithm is not None
        else prompt_str("Maze algorithm", "prims")
    )
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else Path(prompt_str("Output directory", "outputs/maze_grid"))
    )
    basename = (
        args.basename
        if args.basename is not None
        else prompt_str("Output basename", "occupancy_grid")
    )

    algorithm = algorithm.lower()
    if algorithm not in ALGORITHMS:
        valid = ", ".join(sorted(ALGORITHMS))
        raise ValueError(f"Unknown maze algorithm '{algorithm}'. Valid options: {valid}")
    if width < 3 or height < 3:
        raise ValueError("Maze width and height must each be at least 3.")

    return argparse.Namespace(
        width=width,
        height=height,
        seed=seed,
        algorithm=algorithm,
        output_dir=output_dir,
        basename=basename,
        no_show=args.no_show,
    )


def load_generator_class(algorithm: str):
    try:
        from importlib import import_module
    except ImportError as exc:
        raise RuntimeError("Could not import importlib.") from exc

    try:
        module_name, class_name = ALGORITHMS[algorithm].split(":")
        module = import_module(module_name)
        return getattr(module, class_name)
    except ImportError as exc:
        raise RuntimeError(
            "mazelib is required. Install dependencies with: pip install -r requirements.txt"
        ) from exc


def generate_maze_grid(
    width: int,
    height: int,
    seed: int | None,
    algorithm: str,
) -> np.ndarray:
    try:
        from mazelib import Maze
    except ImportError as exc:
        raise RuntimeError(
            "mazelib is required. Install dependencies with: pip install -r requirements.txt"
        ) from exc

    generator_cls = load_generator_class(algorithm)
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        Maze.set_seed(seed)

    maze = Maze(seed) if seed is not None else Maze()
    maze.generator = generator_cls(height, width)
    maze.generate()

    grid = np.asarray(maze.grid, dtype=np.int8)
    return np.where(grid == 0, 0, 1).astype(np.int8)


def save_grid_csv(occupancy_grid: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, occupancy_grid, fmt="%d", delimiter=",")


def save_and_show_plot(occupancy_grid: np.ndarray, path: Path, show: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(7, 7))
    axis.imshow(occupancy_grid, cmap="gray_r", interpolation="nearest")
    axis.set_title("Maze Occupancy Grid")
    axis.set_xticks([])
    axis.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

    if show:
        if os.name != "nt":
            raise RuntimeError(
                f"Plot saved to {path.resolve()}, but automatic display is only supported on Windows."
            )
        os.startfile(path.resolve())


def main() -> None:
    args = resolve_params(build_parser().parse_args())
    occupancy_grid = generate_maze_grid(
        args.width,
        args.height,
        args.seed,
        args.algorithm,
    )

    grid_path = args.output_dir / f"{args.basename}.csv"
    plot_path = args.output_dir / f"{args.basename}.png"
    save_grid_csv(occupancy_grid, grid_path)
    save_and_show_plot(occupancy_grid, plot_path, show=not args.no_show)

    print()
    print(f"Saved occupancy grid: {grid_path.resolve()}")
    print(f"Saved plot image: {plot_path.resolve()}")
    print(f"Grid shape: {occupancy_grid.shape[0]} rows x {occupancy_grid.shape[1]} columns")


if __name__ == "__main__":
    main()

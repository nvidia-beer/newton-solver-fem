# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Train the neural soft optimizer network from scratch in the terminal; needs PyTorch and about 1.5 hours on a GPU.

Without arguments the run is the recipe of the bundled weights: 140,000 steps on randomised episodes of tetrahedral
solids, with the scene ranges around the Baymax examples, 5, 10 or 20 iterations per time step and the seed 317. It
writes trained_weights.npz and the resume file trained_checkpoint.npz to the current folder, and the same command
continues an interrupted run. The network is the bundled one at --width and --depth, or the one that the Python
file of --declaration names DECLARATION, such as tools/network_variant.py. The weights run without PyTorch, in
soft_baymax_neural --weights trained_weights.npz.
"""

import argparse
import json
import math
import os
import runpy
import time
from pathlib import Path

import numpy as np
import warp as wp

from newton_solver_fem import (
    NetworkDeclaration,
    SceneDistribution,
    Trainer,
    TrainingConfig,
    load_asset,
    save_weights,
    tetrahedral_block,
)

# The launchers read both without importing this file: it opens no viewer, and beyond the extra "examples" of
# pyproject.toml it needs "train", which is torch.
HEADLESS = True
EXTRAS = ("train",)

ASSETS = Path(__file__).resolve().parent / "assets"

# Scene ranges by the name given to --scenes. "broad" is the trainer's default distribution. "baymax" narrows the
# material, the loads and the start state around the Baymax examples: a Young's modulus of 25 kPa, a Poisson ratio
# of 0.3, a density of 200 kg/m^3, a mass damping of 5 1/s, a floor stiffness of 2e7 N/m^3 and time steps of 1/60
# to 1/240 s. Its episodes always have gravity and a floor, a uniform material and no fixed patch.
SCENES = {
    "broad": SceneDistribution(),
    "baymax": SceneDistribution(
        time_steps=(1.0 / 60.0, 1.0 / 120.0, 1.0 / 240.0),
        young_modulus=(1.0e4, 6.0e4),
        poisson_ratio=(0.25, 0.35),
        density=(100.0, 400.0),
        mass_damping=(2.0, 8.0),
        heterogeneous_probability=0.0,
        weightless_probability=0.0,
        tilted_probability=0.1,
        gravity_tilt=math.radians(15.0),
        upright_probability=0.7,
        downward_speed=(0.0, 3.0),
        horizontal_speed=(-1.0, 1.0),
        spin=(0.0, 4.0),
        floor_stiffness=(1.0e7, 4.0e7),
        floorless_probability=0.0,
        spring_probability=0.2,
        fixed_probability=0.0,
    ),
}


def load_tets(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the vertices [m], shape (V, 3), and the positively oriented tetrahedra, shape (T, 4), of an asset."""
    asset = load_asset(str(ASSETS / f"{name}.usda"))
    points = asset["vertices"].astype(np.float64)
    tets = asset["tets"].copy()
    corners = points[tets]
    negative = np.linalg.det(corners[:, 1:] - corners[:, :1]) < 0.0
    tets[negative, 1], tets[negative, 2] = tets[negative, 2].copy(), tets[negative, 1].copy()
    return points, tets


def random_block(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw a block of about 500 to 4,000 vertices: a cube, a plate or a beam with graded cells and jitter."""
    vertices = math.exp(rng.uniform(math.log(500.0), math.log(4000.0)))
    proportions = np.exp(rng.uniform(-math.log(3.0), math.log(3.0), 3))
    nodes = proportions * (vertices / proportions.prod()) ** (1.0 / 3.0)
    cells = tuple(max(round(count) - 1, 2) for count in nodes)
    longest = math.exp(rng.uniform(math.log(0.15), math.log(0.6)))
    # Baymax's edges span 1.8 to 54 mm; a size ratio of up to 10 along each axis covers such a spread.
    grading = np.exp(rng.uniform(0.0, math.log(10.0), 3))
    return tetrahedral_block(
        cells, longest * proportions / proportions.max(), grading=grading, jitter=rng.uniform(0.0, 0.15), rng=rng
    )


def default_meshes(rng: np.random.Generator) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[bool]]:
    """Return the twelve meshes of the pool and, per slot, whether its episodes include self-contact.

    Four slots hold Baymax turned from y-up to z-up as in the Baymax examples, one holds it at half size, five hold
    random blocks and one each the bundled sphere and box. Self-contact acts in the Baymax slots and in every
    second block slot.
    """
    points, tets = load_tets("tet_baymax")
    baymax = (points[:, (0, 2, 1)] * (1.0, -1.0, 1.0), tets)
    blocks = [random_block(rng) for _ in range(5)]
    meshes = [baymax] * 4 + [(0.5 * baymax[0], tets), *blocks, load_tets("tet_sphere"), load_tets("tet_box")]
    return meshes, [True] * 5 + [slot % 2 == 0 for slot in range(5)] + [False, False]


def write_weights(trainer: Trainer, output: Path) -> None:
    """Write the network's weights to ``output``; an earlier file is replaced only once the new one is complete."""
    partial = Path(f"{output}.partial")
    save_weights(partial, trainer.weights())
    os.replace(partial, output)


def save(trainer: Trainer, *, output: Path, checkpoint: Path) -> None:
    """Write the trainer's checkpoint to ``checkpoint`` and the weights of that checkpoint to ``output``.

    Both files are complete under partial names before either replaces its earlier file, and the two
    replacements follow each other directly, the checkpoint first. An interruption between them leaves the
    earlier weights beside the new checkpoint; ``main`` writes the weights of the checkpoint anew when it resumes.
    """
    partial = Path(f"{output}.partial")
    save_weights(partial, trainer.weights())
    # The last thing save_checkpoint does is to put its complete file in place.
    trainer.save_checkpoint(checkpoint)
    os.replace(partial, output)


def append_record(log: Path | None, record: dict) -> None:
    """Append ``record`` as one JSON line to ``log``; without a log file nothing is written."""
    if log is not None:
        with open(log, "a") as file:
            file.write(json.dumps(record) + "\n")


def run(
    trainer: Trainer, *, output: Path, checkpoint: Path, log: Path | None, log_every: int, checkpoint_every: int
) -> None:
    """Train to the end of the schedule, reporting progress and saving the weights with their checkpoint on the way.

    Every ``log_every`` steps one line is printed and one JSON record is appended to ``log``: the step, the learning
    rate, per iteration budget the convergence statistic of :meth:`Trainer.step` (null before its first sample), and
    since the last record the fraction of valid episodes, the number of episodes replaced in a degenerate state,
    the number of self-contact pairs that found no room and the training steps per second. The printed line
    names the pairs that found no room whenever there are any; the record always holds their number.

    A trainer that has taken steps already continues a run from its checkpoint. The log then first receives the
    record ``{"step": s, "resumed": true}`` with the step ``s`` of that checkpoint: the records after it repeat the
    step numbers that the interrupted run logged beyond its checkpoint.
    """
    config = trainer.config
    first = trainer.step_count
    if 0 < first < config.steps:
        append_record(log, {"step": first, "resumed": True})
    valid = degenerate = dropped = 0
    started = time.perf_counter()
    while trainer.step_count < config.steps:
        result = trainer.step()
        step = trainer.step_count
        valid += result["valid_episodes"]
        degenerate += result["degenerate_episodes"]
        dropped += result["dropped_contacts"]
        if step % log_every == 0 or step == config.steps:
            now = time.perf_counter()
            convergence = {budget: result[f"convergence_{budget}"] for budget in config.iteration_budgets}
            record = {
                "step": step,
                "learning_rate": result["learning_rate"],
                "convergence": {
                    str(budget): None if math.isnan(value) else value for budget, value in convergence.items()
                },
                "valid_fraction": valid / (config.batch_size * (step - first)),
                "degenerate_episodes": degenerate,
                "dropped_contacts": dropped,
                "steps_per_second": (step - first) / (now - started),
            }
            print(
                f"step {step}/{config.steps}  rate {record['learning_rate']:.2e}  log10 residual ratio "
                + "  ".join(f"{budget}: {value:+.2f}" for budget, value in convergence.items())
                + f"  valid {record['valid_fraction']:.3f}  {record['steps_per_second']:.1f} steps/s"
                # Pairs that found no room are missing from the potentials that were trained on: never silent.
                + (f"  DROPPED {dropped:,} self-contact pairs" if dropped else ""),
                flush=True,
            )
            append_record(log, record)
            first, started = step, now
            valid = degenerate = dropped = 0
        if step % checkpoint_every == 0 or step == config.steps:
            save(trainer, output=output, checkpoint=checkpoint)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steps",
        type=int,
        default=140_000,
        help="Training steps of the whole run. They also set horizon_unlock_steps, a hundredth of them, and "
        "ramp_steps, a fifth.",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("trained_weights.npz"), help="Weights file (.npz) of the last checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("trained_checkpoint.npz"),
        help="Resume file (.npz) with the whole run; the run continues from it when it exists.",
    )
    parser.add_argument("--log", type=Path, default=None, help="JSON lines file that progress records are appended to.")
    parser.add_argument("--device", help="Warp device (defaults to the preferred CUDA device, or CPU).")
    parser.add_argument("--seed", type=int, default=317, help="Seed of the meshes, the initial weights and every draw.")
    parser.add_argument("--width", type=int, default=None, help="Columns of the bundled network, 96 by default.")
    parser.add_argument("--depth", type=int, default=None, help="Graph blocks of the bundled network, 1 by default.")
    parser.add_argument(
        "--declaration",
        type=Path,
        default=None,
        help="Python file whose DECLARATION is the network to train instead of the bundled one; not with --width "
        "or --depth.",
    )
    parser.add_argument("--budgets", type=int, nargs="+", default=[5, 10, 20], help="Iterations per time step.")
    parser.add_argument(
        "--scenes",
        choices=tuple(SCENES),
        default="baymax",
        help="Ranges of material, loads and start state: wide ones, or those around the Baymax examples.",
    )
    parser.add_argument("--log-every", type=int, default=100, help="Training steps between progress records.")
    parser.add_argument("--checkpoint-every", type=int, default=10_000, help="Training steps between checkpoints.")
    args = parser.parse_args(arguments)
    if args.log_every < 1 or args.checkpoint_every < 1:
        parser.error("The intervals of progress records and checkpoints must be positive.")

    # NeDO unlocks a horizon every 5,000 of its 500,000 steps and ramps the contact stiffness over the first
    # 100,000; both keep their share of a shorter run.
    sizes = {name: size for name in ("width", "depth") if (size := getattr(args, name)) is not None}
    try:
        config = TrainingConfig(
            steps=args.steps,
            iteration_budgets=tuple(args.budgets),
            horizon_unlock_steps=max(args.steps // 100, 1),
            ramp_steps=max(args.steps // 5, 1),
            seed=args.seed,
        )
        if args.declaration is None:
            declaration = NetworkDeclaration.bundled(**sizes)
        elif sizes:
            parser.error("--width and --depth size the bundled network; the file of --declaration names another.")
        else:
            declaration = runpy.run_path(str(args.declaration)).get("DECLARATION")
            if not isinstance(declaration, NetworkDeclaration):
                parser.error(f"{args.declaration} names no NetworkDeclaration DECLARATION.")
    except ValueError as error:
        parser.error(str(error))
    meshes, self_contact = default_meshes(np.random.default_rng(args.seed))
    device = args.device if args.device is not None else wp.get_preferred_device()
    trainer = Trainer(
        meshes, config, SCENES[args.scenes], self_contact=self_contact, declaration=declaration, device=device
    )
    if args.checkpoint.exists():
        # A file that is no checkpoint of this run, such as one written for other arguments, leaves the trainer
        # and both files as they are.
        try:
            trainer.load_checkpoint(args.checkpoint)
        except ValueError as error:
            parser.error(str(error))
        write_weights(trainer, args.output)
        print(f"Resumed {args.checkpoint} at step {trainer.step_count}.", flush=True)
    try:
        run(
            trainer,
            output=args.output,
            checkpoint=args.checkpoint,
            log=args.log,
            log_every=args.log_every,
            checkpoint_every=args.checkpoint_every,
        )
    except KeyboardInterrupt:
        # A step or a save may have been cut short, so nothing is saved here; the last checkpoint resumes the run.
        print(f"Interrupted after {trainer.step_count} steps; {args.checkpoint} resumes the run.", flush=True)
        return 130
    print(f"Run the Baymax example with these weights: ./run.sh soft_baymax_neural --weights {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

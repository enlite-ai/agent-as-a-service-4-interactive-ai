# Trains the XGBoost model behind the Railway agent on randomized variants of the
# simulator's scenarios. Run as: python -m integrations.railway.training.train
"""Brief imitation training for the Railway policy.

The model learns to copy the planning expert (expert.py). Round 0 lets the expert
drive and records what it does; every later round lets the policy drive and records
what the expert *would* have done there, so the policy also learns to get out of
the situations it gets itself into (DAgger).

Training runs on variants of the six scenarios - other departure times, other
disruptions - never on the scenarios as they are. Two more sets of variants are kept
out of training: *validation* picks the round to keep, *test* only measures it, next
to the six real scenarios.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import random
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from integrations.railway.agent_implementations.xgboost_policy import (
    MODEL_PATH,
    STARTER_KIT_PATH,
    build_policy,
    choose_moves,
)
from integrations.railway.environment import DO_NOTHING, RailwayEnvironment

from .expert import expert_moves

# The kit's own model; only its interface is used until round 0 has trained ours.
KIT_MODEL = STARTER_KIT_PATH / "my_orga" / "policy" / "maze_policy" / "xgboost.ubj"
MAX_DEPARTURE_SHIFT = 10
MAX_EXTRA_HOLD = 20
# Samples of trains that can only wait. The model is never asked about them, but
# XGBoost needs every action among its labels.
FORCED_SAMPLES = 20

# The policy of a worker process, see _init_worker().
_policy = None


def load_scenarios(simulator: Path) -> list[dict[str, Any]]:
    """
    Reads the scenarios off the InteractiveAI Railway simulator.

    :param Path simulator: InteractiveAI's ``usecases_examples/Railway``.
    :return list: Per scenario its ``name``, its first ``state``, its ``events``
        as ``(step, train handle, duration)``, the ``decision`` step and the best
        total delay among the scripted options (``best_option``).
    """
    sys.path.insert(0, str(simulator))
    from experiment_scenarios import ALL_SCENARIOS
    from integration.payloads import environment_state
    from sim.kpis import option_kpis
    from sim.scenario_player import ScenarioPlayer

    scenarios = []
    for name, scenario in ALL_SCENARIOS.items():
        scenarios.append(
            {
                "name": name,
                "state": environment_state(ScenarioPlayer(scenario))["state"],
                "events": [
                    (event["timestep"], int(event["train"].split("_")[1]), event["duration"])
                    for event in scenario["events"]
                    if event["type"] == "train_delay"
                ],
                "decision": scenario["decision_points"][0]["timestep"],
                "best_option": min(row["kpis"]["delay"] for row in option_kpis(scenario)),
            }
        )
    return scenarios


def make_variant(scenario: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """
    Randomizes a scenario's timetable and disruptions.

    :param dict scenario: A scenario from :func:`load_scenarios`.
    :param Random rng: Source of randomness.
    :return dict: A scenario of the same shape on the same map.
    """
    variant = copy.deepcopy(scenario)
    for train in variant["state"]["trains"]:
        shift = rng.randint(-MAX_DEPARTURE_SHIFT, MAX_DEPARTURE_SHIFT)
        shift = max(shift, 1 - train["earliest_departure"])
        train["earliest_departure"] += shift
        train["latest_arrival"] += shift
    events = [
        (max(0, step + rng.randint(-5, 5)), handle, round(duration * rng.uniform(0.3, 1.4)))
        for step, handle, duration in variant["events"]
        if rng.random() < 0.8
    ]
    # Like the holds an operator or the agent itself may order at a decision.
    for _ in range(rng.randint(0, 2)):
        step = variant["decision"] + rng.randint(-10, 10)
        handle = rng.randrange(len(variant["state"]["trains"]))
        events.append((max(0, step), handle, rng.randint(1, MAX_EXTRA_HOLD)))
    variant["events"] = events
    return variant


def holds_at(scenario: dict[str, Any], step: int) -> dict[int, int]:
    """
    Returns the disruptions that start at a step.

    :param dict scenario: The scenario or variant.
    :param int step: The simulation step.
    :return dict: Hold duration per train handle.
    """
    return {handle: steps for at, handle, steps in scenario["events"] if at == step}


def _init_worker(model: Path) -> None:
    """
    Loads the policy once per worker process.

    :param Path model: The model file to drive and observe with.
    """
    global _policy
    warnings.filterwarnings("ignore")
    logging.disable(logging.INFO)
    _policy = build_policy(model)


def _collect(variant: dict[str, Any], policy_drives: bool) -> tuple[list, list]:
    """
    Plays one variant and labels every decision with the expert's choice.

    :param dict variant: The variant.
    :param bool policy_drives: Whether the policy drives, else the expert.
    :return tuple: ``(features, labels)``; empty if the variant has no solution.
    """
    environment = RailwayEnvironment()
    environment.reset(variant["state"])
    observation, done, forced = environment.observation(), False, 0
    features, labels = [], []
    while not done:
        environment.hold(holds_at(variant, observation["step"]))
        observation = environment.observation()
        wanted = expert_moves(observation, environment.trains)
        if wanted is None:
            break  # deadlocked, or no solution to begin with: nothing to learn
        chosen = choose_moves(_policy, observation)
        for handle, (vector, legal) in _policy.seen.items():
            if observation["blocked"][handle]:
                continue  # its action has no effect
            if legal.sum() == 1:
                if not legal[DO_NOTHING] or forced >= FORCED_SAMPLES:
                    continue
                forced += 1
            features.append(vector)
            labels.append(wanted[handle])
        observation, done = environment.step({"moves": chosen if policy_drives else wanted})
    return features, labels


def _drive(scenario: dict[str, Any], policy_drives: bool) -> dict[str, Any]:
    """
    Plays one scenario to its end.

    :param dict scenario: The scenario or variant.
    :param bool policy_drives: Whether the policy takes over from the expert at the
        decision step.
    :return dict: Total ``delay`` and whether ``all_arrived``.
    """
    environment = RailwayEnvironment()
    environment.reset(scenario["state"])
    observation, done = environment.observation(), False
    while not done:
        environment.hold(holds_at(scenario, observation["step"]))
        observation = environment.observation()
        if policy_drives and observation["step"] >= scenario["decision"]:
            moves = choose_moves(_policy, observation)
        else:
            moves = expert_moves(observation, environment.trains)
        if moves is None:
            break
        observation, done = environment.step({"moves": moves})
    return {
        "delay": environment.kpis(observation)["delay"],
        "all_arrived": None not in observation["arrivals"],
    }


def play_all(
    scenarios: list[dict[str, Any]], model: Path | None, workers: int
) -> list[dict[str, Any]]:
    """
    Plays scenarios to their end, several at a time.

    :param list scenarios: The scenarios or variants.
    :param Path model: The model that drives from the decision step on; ``None``
        leaves the whole run to the expert.
    :param int workers: Number of processes.
    :return list: The outcome of each, see :func:`_drive`.
    """
    policy = (_init_worker, (model,)) if model else ()
    with Pool(workers, *policy) as pool:
        return pool.starmap(_drive, [(s, model is not None) for s in scenarios], chunksize=1)


def solvable_variants(
    scenarios: list[dict[str, Any]], count: int, seed: int, workers: int
) -> list[dict[str, Any]]:
    """
    Draws variants for an evaluation, with the expert's result as the yardstick.

    :param list scenarios: The scenarios to vary.
    :param int count: Number of variants per scenario.
    :param int seed: Seed of the draw; training uses another one.
    :param int workers: Number of processes.
    :return list: The variants the expert solves, its total delay in
        ``expert_delay``.
    """
    rng = random.Random(seed)
    variants = [make_variant(s, rng) for s in scenarios for _ in range(count)]
    return [
        {**variant, "expert_delay": outcome["delay"]}
        for variant, outcome in zip(variants, play_all(variants, None, workers))
        if outcome["all_arrived"]
    ]


def evaluate(model: Path, variants: list[dict[str, Any]], workers: int) -> dict[str, float]:
    """
    Lets a model drive variants from their decision step on.

    :param Path model: The model file.
    :param list variants: Variants from :func:`solvable_variants`.
    :param int workers: Number of processes.
    :return dict: ``arrived``, the share of variants in which every train arrives,
        and ``extra_delay``, the mean steps above the expert on those.
    """
    outcomes = play_all(variants, model, workers)
    extra = [
        outcome["delay"] - variant["expert_delay"]
        for variant, outcome in zip(variants, outcomes)
        if outcome["all_arrived"]
    ]
    return {
        "arrived": float(np.mean([outcome["all_arrived"] for outcome in outcomes])),
        "extra_delay": float(np.mean(extra)) if extra else float("inf"),
    }


def fit(features: list, labels: list, args: argparse.Namespace, folder: Path) -> Path:
    """
    Fits maze-flatland's XGBoost model and saves it as ``xgboost.ubj``.

    :param list features: One feature vector per sample.
    :param list labels: The expert's action per sample.
    :param Namespace args: The command line, for the model's size.
    :param Path folder: Where to save it.
    :return Path: The model file.
    """
    from maze_flatland.agents.xgboost_policy import XGBoostModel

    model = XGBoostModel(
        n_estimators=args.trees,
        max_depth=args.depth,
        lr=0.1,
        objective="multi:softprob",
        n_processes=args.workers,
        seed=args.seed,
        gamma=None,
        reg_alpha=0.01,
        reg_lambda=None,
    )
    model.model.fit(np.asarray(features), np.asarray(labels))
    folder.mkdir(parents=True, exist_ok=True)
    model.save_model(str(folder))
    return folder / "xgboost.ubj"


def parse_args() -> argparse.Namespace:
    """
    Reads the command line.

    :return Namespace: The options.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--simulator", type=Path, required=True,
                        help="InteractiveAI's usecases_examples/Railway")
    parser.add_argument("--output", type=Path, default=MODEL_PATH.parent)
    parser.add_argument("--variants", type=int, default=60, help="per scenario and round")
    parser.add_argument("--held-out", type=int, default=30,
                        help="per scenario, for validation and for test each")
    parser.add_argument("--rounds", type=int, default=4, help="including the expert's round 0")
    parser.add_argument("--trees", type=int, default=200)
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    """Runs the training rounds, keeps the best model and tests it."""
    args = parse_args()
    started = time.time()
    scenarios = load_scenarios(args.simulator.resolve())
    rng = random.Random(args.seed)
    validation, test = (
        solvable_variants(scenarios, args.held_out, args.seed + offset, args.workers)
        for offset in (10_000, 20_000)
    )
    print(f"{len(validation)} validation and {len(test)} test variants")

    features, labels, model, rounds = [], [], KIT_MODEL, []
    for number in range(args.rounds):
        jobs = [
            (make_variant(s, rng), number > 0) for s in scenarios for _ in range(args.variants)
        ]
        with Pool(args.workers, _init_worker, (model,)) as pool:
            for new_features, new_labels in pool.starmap(_collect, jobs, chunksize=1):
                features += new_features
                labels += new_labels
        model = fit(features, labels, args, args.output / f"round_{number}")
        score = evaluate(model, validation, args.workers)
        rounds.append({"samples": len(labels), **score})
        print(f"round {number}: {len(labels)} samples, validation {_summary(score)} "
              f"[{time.time() - started:.0f} s]")

    # The round that solves most, then the one with the least delay.
    kept = max(
        range(args.rounds), key=lambda n: (rounds[n]["arrived"], -rounds[n]["extra_delay"])
    )
    served = args.output / "xgboost.ubj"
    served.write_bytes((args.output / f"round_{kept}" / "xgboost.ubj").read_bytes())
    drivers = {"trained": served, "starter_kit": KIT_MODEL, "expert": None}
    outcomes = {who: play_all(scenarios, model, args.workers) for who, model in drivers.items()}
    report = {
        "kept_round": kept,
        "validation": rounds,
        "test": {
            "trained": evaluate(served, test, args.workers),
            "starter_kit": evaluate(KIT_MODEL, test, args.workers),
        },
        # total delay per driver
        "scenarios": {
            scenario["name"]: {
                **{
                    who: played[i]["delay"] if played[i]["all_arrived"] else "deadlock"
                    for who, played in outcomes.items()
                },
                "best_scripted_option": scenario["best_option"],
            }
            for i, scenario in enumerate(scenarios)
        },
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    print(f"kept round {kept}: {served}")
    for name, score in report["test"].items():
        print(f"test, {name} model: {_summary(score)}")
    for name, delays in report["scenarios"].items():
        print(f"  {name}: total delay {delays}")


def _summary(score: dict[str, float]) -> str:
    """
    Renders an evaluation in a few words.

    :param dict score: From :func:`evaluate`.
    :return str: The text.
    """
    return (
        f"{score['arrived']:.0%} solved, "
        f"{score['extra_delay']:+.1f} steps of delay to the expert"
    )


if __name__ == "__main__":
    main()

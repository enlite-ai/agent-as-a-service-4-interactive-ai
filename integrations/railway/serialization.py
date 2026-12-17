# Defines and validates the Railway-specific state blob carried by the generic
# environment-state envelope. Free of Flatland, so it can be tested anywhere.
"""Flatland-specific serialization for the Railway use case.

The blob describes a Flatland episode completely enough to rebuild it by replay:
the track network, the trains' schedules and every joint action taken so far. A
replay is exact (nothing in the scenarios is random) and plain JSON, unlike a
pickled ``RailEnv``, which a service must never load from a request.

``state`` of a ``flatland_replay_v1`` envelope, lists indexed by train handle:

====================  =========================================================
``grid``              Flatland transition ints, row-major
``max_episode_steps`` step at which Flatland ends the episode
``trains``            per train: ``name``, ``start``, ``direction``, ``target``,
                      ``earliest_departure``, ``latest_arrival``, ``speed``
``actions``           one joint action (Flatland action ints) per step so far
``positions``         current cell per train (``None`` off the grid), used to
                      prove that the replay arrived where the producer is
``holds``             steps each train is still held by an event or a decision
``speed_holds``       steps each slow train still needs to finish its cell
====================  =========================================================
"""
from __future__ import annotations

from typing import Any

from a3s_core import SerializedEnvironmentState

# Shared contract with the producer, which stamps it: InteractiveAI's
# usecases_examples/Railway/integration/payloads.py.
FLATLAND_REPLAY_V1 = "flatland_replay_v1"

REQUIRED_KEYS = (
    "grid",
    "max_episode_steps",
    "trains",
    "actions",
    "positions",
    "holds",
    "speed_holds",
)
PER_TRAIN_KEYS = ("positions", "holds", "speed_holds")


def validate_flatland_envelope(envelope: SerializedEnvironmentState) -> None:
    """
    Rejects an envelope this build cannot replay.

    :param SerializedEnvironmentState envelope: The incoming envelope.
    :raises ValueError: If the serializer is unknown or the blob is malformed.
    """
    if envelope.serializer != FLATLAND_REPLAY_V1:
        raise ValueError(
            f"Unsupported Railway serializer {envelope.serializer!r}; "
            f"expected {FLATLAND_REPLAY_V1!r}"
        )
    state = envelope.state
    missing = [key for key in REQUIRED_KEYS if key not in state]
    if missing:
        raise ValueError(f"Railway state is missing {', '.join(missing)}")
    n_trains = len(state["trains"])
    if n_trains == 0:
        raise ValueError("Railway state has no trains")
    for key in PER_TRAIN_KEYS:
        if len(state[key]) != n_trains:
            raise ValueError(f"Railway state needs one entry per train in {key!r}")
    if any(len(joint_action) != n_trains for joint_action in state["actions"]):
        raise ValueError("Railway state needs one action per train in every step")


def position_list(positions: list[Any]) -> list[list[int] | None]:
    """
    Normalizes cells to plain int lists, so tuples and numpy ints compare equal.

    :param list positions: One cell or ``None`` per train.
    :return list: The same cells as ``[row, col]`` lists.
    """
    return [None if cell is None else [int(c) for c in cell] for cell in positions]

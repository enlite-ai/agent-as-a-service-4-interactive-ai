# Adapts the starter kit's MazeXGBoostPolicy to the Railway scenarios: its code is
# used unmodified, what it cannot handle on these maps is overridden here.
"""The starter kit's XGBoost policy, fitted to InteractiveAI's Railway maps.

``my_orga.policy.maze_policy.maze_xgboost_policy.MazeXGBoostPolicy`` (branch
``xg-boost-policy`` of flatland-benchmarks-f3-starterkit) turns a ``RailEnv`` into
maze-flatland's 86 features per train and lets an XGBoost model pick each train's
action. It was written for Flatland's generated city maps. The Railway maps are
drawn by hand, small and full of dead ends, and A3S asks about many copies of one
episode in turn. That needs five adaptations:

* **scaffold size** - the kit generates a throwaway map of the real map's size, and
  Flatland cannot fit its cities on 15 x 20 cells; a fixed size is used;
* **dead ends** - maze-flatland's tree observation crashes when it meets one
  (see :func:`_treat_dead_ends_as_leaves`);
* **stale environment** - the kit points the observation builder at the new
  ``RailEnv`` one call too late, so the first answer about every copy would describe
  the copy before it (see ``_sync_maze_backend``);
* **legal moves** - the model may only choose moves that still lead to the target;
* **model file** - ours, trained on these maps, instead of the kit's own.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from ..environment import DO_NOTHING, MOVE_FORWARD, STOP_MOVING

REPO_ROOT = Path(__file__).resolve().parents[3]
RESOURCES = REPO_ROOT / "resources" / "Railway"
STARTER_KIT_PATH = Path(
    os.environ.get(
        "A3S_RAILWAY_STARTERKIT_PATH",
        RESOURCES / "flatland-benchmarks-f3-starterkit",
    )
)
MODEL_PATH = Path(
    os.environ.get("A3S_RAILWAY_MODEL_PATH", RESOURCES / "model" / "xgboost.ubj")
)

# Width and height of the throwaway map, as maze-flatland's own default.
SCAFFOLD_SIZE = 37


def _treat_dead_ends_as_leaves() -> None:
    """
    Works around a crash in maze-flatland's tree observation on dead ends.

    ``TreeSwitchObsRailEnv._explore_branch`` queues a node before it recurses
    behind a switch, but not before it recurses out of a dead end, so the recursion
    pops from an empty list. Reporting a dead end as terminal stops the branch
    there; the node keeps its distances, only what lies behind it is not explored.
    """
    from maze_flatland.env.observation_builders.tree_switches import (
        CellType,
        TreeSwitchObsRailEnv,
    )

    if getattr(TreeSwitchObsRailEnv, "_a3s_patched", False):
        return
    explore = TreeSwitchObsRailEnv._explore_tree_direction

    def explore_without_dead_ends(self, *args: Any, **kwargs: Any) -> tuple:
        """
        Calls the original and renames a dead end to a terminal cell.

        :param Any args: Passed through.
        :param Any kwargs: Passed through.
        :return tuple: The original result, its cell type adapted.
        """
        cell_type, *rest = explore(self, *args, **kwargs)
        if cell_type == CellType.DEAD_END:
            cell_type = CellType.TERMINAL
        return (cell_type, *rest)

    TreeSwitchObsRailEnv._explore_tree_direction = explore_without_dead_ends
    TreeSwitchObsRailEnv._a3s_patched = True


def legal_moves(train: Any) -> np.ndarray:
    """
    Says which actions make sense for a train.

    :param MazeTrainState train: maze-flatland's view of the train.
    :return np.ndarray: One bool per Flatland action. A train that is done or not
        yet due can only do nothing; any other may stop, or take a track from
        which its target can still be reached. Out of a dead end that is
        "forward", which turns the train around.
    """
    mask = np.zeros(5, dtype=bool)
    if train.is_done() or "WAITING" in train.status.name or train.unsolvable:
        mask[DO_NOTHING] = True
        return mask
    mask[STOP_MOVING] = True
    for action, outcome in train.actions_state.items():
        mask[int(action)] = outcome.is_safe()
    if train.should_reverse_dir():
        mask[MOVE_FORWARD] = True
    return mask


def build_policy(model_path: Path) -> Any:
    """
    Builds the adapted starter-kit policy around a trained model.

    :param Path model_path: The ``xgboost.ubj`` file.
    :return MazeXGBoostPolicy: The policy; ``act_many`` is its entry point.
    :raises FileNotFoundError: If the model or the starter kit is missing.
    """
    for path, what in (
        (STARTER_KIT_PATH / "my_orga", "starter kit"),
        (model_path, "trained Railway model"),
    ):
        if not path.exists():
            raise FileNotFoundError(
                f"No {what} at {path}; see README.md, section 'Railway'"
            )
    if str(STARTER_KIT_PATH) not in sys.path:
        sys.path.insert(0, str(STARTER_KIT_PATH))

    from my_orga.policy.maze_policy.maze_xgboost_policy import MazeXGBoostPolicy

    _treat_dead_ends_as_leaves()

    class RailwayXGBoostPolicy(MazeXGBoostPolicy):
        """``MazeXGBoostPolicy`` with the adaptations of this module."""

        def __init__(self) -> None:
            """Loads the model and starts with no features seen."""
            super().__init__()
            # (features, legal moves) per train of the last act_many() call; the
            # training reads its samples here, so it sees exactly what is served.
            self.seen: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        def _setup_maze_env(self, rail_env: Any) -> None:
            """
            Creates the Maze scaffold at a size Flatland can fill.

            :param RailEnv rail_env: The real environment, for its train count.
            """
            super()._setup_maze_env(
                SimpleNamespace(
                    number_of_agents=rail_env.number_of_agents,
                    height=SCAFFOLD_SIZE,
                    width=SCAFFOLD_SIZE,
                )
            )

        def _sync_maze_backend(self, rail_env: Any) -> None:
            """
            Swaps the environment in before the kit resets its observations.

            The kit resets them first, which binds them to the environment of the
            previous call. It also remembers every train's last action for a feature
            that hardly ever matters. That is forgotten here, so that a projection
            depends on its state alone and not on the branch rolled out before it.

            :param RailEnv rail_env: The environment to observe.
            """
            self.base_maze_env.core_env._rail_env = rail_env
            self._reset_episode_state(rail_env)
            self.seen.clear()  # act_many() fills in only the trains rail_env has
            super()._sync_maze_backend(rail_env)

        @staticmethod
        def _load_maze_policy() -> Any:
            """
            Loads the kit's model, then puts ours in its place.

            :return XGBoostPolicy: Our model with masking enabled.
            """
            policy = MazeXGBoostPolicy._load_maze_policy()
            policy.use_masking = True
            policy.model.model.load_model(model_path)
            return policy

        def _compute_action_value(
            self, observation: dict[str, Any], deterministic: bool
        ) -> int:
            """
            Picks the current train's action among its legal moves.

            :param dict observation: Maze observation of the train.
            :param bool deterministic: Whether to take the most probable action.
            :return int: The Flatland action.
            """
            train = self.base_maze_env.get_maze_state().current_train()
            mask = legal_moves(train)
            self.seen[train.handle] = (observation["observation"], mask)
            if mask.sum() == 1:
                return int(np.argmax(mask))
            return super()._compute_action_value(
                {**observation, "train_move_mask": mask}, deterministic
            )

    return RailwayXGBoostPolicy()


def choose_moves(policy: Any, observation: dict[str, Any]) -> dict[int, int]:
    """
    Asks the policy for every train's next action.

    A train held by the dispatcher is shown to the policy as malfunctioning for
    that long, the Flatland concept for "cannot move yet", so the others' conflict
    features expect it to stay. The environment itself is left as it was.

    :param MazeXGBoostPolicy policy: The policy from :func:`build_policy`.
    :param dict observation: An observation of ``RailwayEnvironment``.
    :return dict: Flatland action int per train handle.
    """
    rail_env = observation["rail_env"]
    handlers = [agent.malfunction_handler for agent in rail_env.agents]
    before = [handler.to_dict() for handler in handlers]
    for handler, blocked in zip(handlers, observation["blocked"]):
        handler.from_dict({"malfunction_down_counter": blocked, "num_malfunctions": 0})
    try:
        handles = list(range(len(handlers)))
        actions = policy.act_many(handles, [rail_env] * len(handles))
    finally:
        for handler, saved in zip(handlers, before):
            handler.from_dict(saved)
    return {handle: int(action.value) for handle, action in actions.items()}

# Planning expert the Railway policy learns from: finds conflict-free routes for
# all trains by planning them one after the other, in every order.
"""Prioritized planning on a Flatland map.

One train after the other gets its earliest arrival around the trains planned
before it (A* over cell, direction and time); every order of the trains is tried
and the one with the least total delay wins. That is cheap for the two or three
trains of a Railway scenario and needs no training, but it sees the whole map and
the whole future, which the policy does not.
"""
from __future__ import annotations

import heapq
from itertools import count, permutations
from typing import Any

from flatland.core.grid.grid4_utils import get_new_position

from integrations.railway.environment import (
    DO_NOTHING,
    MOVE_FORWARD,
    MOVE_LEFT,
    MOVE_RIGHT,
    STOP_MOVING,
)

TURNS = {0: MOVE_FORWARD, 1: MOVE_RIGHT, 3: MOVE_LEFT}
# A pose is (row, col, direction); None is a train that is not on the grid yet.
Pose = tuple[int, int, int]


class _Planner:
    """Plans single trains on one ``RailEnv``, in time relative to now."""

    def __init__(self, observation: dict[str, Any], trains: list[dict[str, Any]]) -> None:
        """
        Reads what planning needs off the current state.

        :param dict observation: An observation of ``RailwayEnvironment``.
        :param list trains: The trains of its episode.
        """
        self.rail_env = observation["rail_env"]
        self.now = observation["step"]
        self.horizon = int(self.rail_env._max_episode_steps) - self.now
        self.distance = self.rail_env.distance_map.get()
        self.blocked = observation["blocked"]
        # Steps a train needs per cell: slow trains stand still after each one.
        self.pace = [round(1.0 / float(train["speed"])) for train in trains]
        # (cell, time) -> the train that is there
        self.taken: dict[tuple[tuple[int, int], int], int] = {}

    def exits(self, pose: Pose) -> list[Pose]:
        """
        Lists the poses one cell further.

        :param tuple pose: Where the train is and where it heads.
        :return list: The reachable poses.
        """
        cell, direction = pose[:2], pose[2]
        transitions = self.rail_env.rail.get_transitions((cell, direction))
        return [(*get_new_position(cell, d), d) for d in range(4) if transitions[d]]

    def is_free(self, source: Pose | None, target: Pose, time: int) -> bool:
        """
        Checks one cell change against the trains planned so far.

        :param tuple source: Pose at ``time - 1``, ``None`` when entering the grid.
        :param tuple target: Pose at ``time``.
        :param int time: When the train is in ``target``.
        :return bool: False if the cell is taken or two trains would swap cells.
        """
        cell = target[:2]
        if (cell, time) in self.taken:
            return False
        if source is None or source[:2] == cell:
            return True
        other = self.taken.get((cell, time - 1))
        return other is None or self.taken.get((source[:2], time)) != other

    def plan(self, handle: int) -> tuple[Pose | None, ...] | None:
        """
        Finds a train's earliest arrival and reserves its cells.

        :param int handle: The train.
        :return tuple: Its pose at each time from now until it arrives, or ``None``
            if it cannot arrive within the episode.
        """
        agent = self.rail_env.agents[handle]
        target = tuple(int(c) for c in agent.target)
        on_grid = agent.position is not None
        entry = tuple(int(c) for c in (agent.position if on_grid else agent.initial_position))
        home = (*entry, int(agent.direction if on_grid else agent.initial_direction))
        start = home if on_grid else None
        # First time at which an order to move has an effect.
        ready = self.blocked[handle]
        if not on_grid:
            ready = max(ready, int(agent.earliest_departure) - self.now)

        def remaining(pose: Pose | None) -> float:
            """
            Lower bound on the steps from a pose to the target.

            :param tuple pose: The pose, ``None`` off the grid.
            :return float: The bound, infinite if the target is out of reach.
            """
            distance = self.distance[(handle, *(pose or home))]
            return float(distance) * self.pace[handle] + (pose is None)

        # Ties go to the pose nearest to the target: move early, wait late, which
        # is where the policy can see what it is waiting for.
        # The counter only keeps heapq from comparing poses.
        order = count()
        queue = [(0, 0, next(order), (start,))]
        seen = set()
        while queue:
            *_, path = heapq.heappop(queue)
            pose, time = path[-1], len(path) - 1
            if (pose, time) in seen:
                continue
            seen.add((pose, time))
            if pose is not None and pose[:2] == target:
                self._reserve(handle, path)
                return path
            for following in self._successors(handle, pose, home, time, ready, target):
                end = time + len(following)
                left = remaining(following[-1])
                if end + left <= self.horizon:
                    heapq.heappush(queue, (end + left, left, next(order), path + following))
        return None

    def _successors(
        self,
        handle: int,
        pose: Pose | None,
        home: Pose,
        time: int,
        ready: int,
        target: tuple[int, int],
    ) -> list[tuple[Pose | None, ...]]:
        """
        Expands one search node.

        :param int handle: The train.
        :param tuple pose: Its pose, ``None`` off the grid.
        :param tuple home: Where it enters the grid.
        :param int time: The time of the node.
        :param int ready: First time it may move.
        :param tuple target: Its target cell.
        :return list: Conflict-free continuations: waiting one step, or entering a
            cell and crossing it at the train's pace.
        """
        options: list[tuple[Pose | None, ...]] = []
        if pose is None or self.is_free(pose, pose, time + 1):
            options.append((pose,))
        if time < ready:
            return options
        for pose_after in [home] if pose is None else self.exits(pose):
            stay = 1 if pose_after[:2] == target else self.pace[handle]
            if self.is_free(pose, pose_after, time + 1) and all(
                self.is_free(pose_after, pose_after, time + k) for k in range(2, stay + 1)
            ):
                options.append((pose_after,) * stay)
        return options

    def _reserve(self, handle: int, path: tuple[Pose | None, ...]) -> None:
        """
        Blocks a planned train's cells for the trains after it.

        :param int handle: The train.
        :param tuple path: Its pose at each time.
        """
        for time, pose in enumerate(path):
            if pose is not None:
                self.taken[(pose[:2], time)] = handle


def expert_moves(
    observation: dict[str, Any], trains: list[dict[str, Any]]
) -> dict[int, int] | None:
    """
    Returns every train's next action in the best joint plan found.

    :param dict observation: An observation of ``RailwayEnvironment``.
    :param list trains: The trains of its episode.
    :return dict: Flatland action int per handle, or ``None`` if no order of the
        trains brings all of them to their targets.
    """
    agents = observation["rail_env"].agents
    active = [a.handle for a in agents if "DONE" not in a.state.name]
    best_cost, best_paths = None, None
    for order in permutations(active):
        planner = _Planner(observation, trains)
        paths: dict[int, tuple[Pose | None, ...]] = {}
        for handle in order:
            path = planner.plan(handle)
            if path is None:
                break
            paths[handle] = path
        else:
            arrivals = {h: observation["step"] + len(p) - 2 for h, p in paths.items()}
            cost = (
                sum(max(0, t - int(agents[h].latest_arrival)) for h, t in arrivals.items()),
                sum(arrivals.values()),
            )
            if best_cost is None or cost < best_cost:
                best_cost, best_paths = cost, paths
    if best_paths is None:
        return None
    moves = {agent.handle: DO_NOTHING for agent in agents}
    for handle, path in best_paths.items():
        moves[handle] = _first_move(agents[handle], path)
    return moves


def _first_move(agent: Any, path: tuple[Pose | None, ...]) -> int:
    """
    Translates the first step of a plan into a Flatland action.

    :param EnvAgent agent: The train.
    :param tuple path: Its pose at each time from now.
    :return int: The action.
    """
    before, after = path[0], path[1]
    if before == after:
        return DO_NOTHING if "WAITING" in agent.state.name else STOP_MOVING
    if before is None:
        return MOVE_FORWARD
    turn = (after[2] - before[2]) % 4
    # A dead end is left by going "forward", which turns the train around.
    return TURNS.get(turn, MOVE_FORWARD)

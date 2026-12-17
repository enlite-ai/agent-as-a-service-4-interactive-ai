# Flatland implementation of the generic Environment interface: rebuilds the
# Railway simulator's episode by replay, then steps it under the same rules.
"""Railway (Flatland) implementation of the generic Environment interface.

The InteractiveAI Railway simulator layers two rules on top of Flatland, and a
projection is only worth showing if it obeys them too:

* a train held by an event or a decision stands still, whatever it is told;
* a slow train (``speed`` < 1) is emulated by holding a full-speed Flatland train
  for ``round(1 / speed) - 1`` steps after every cell it enters.

Reconstruction fails closed. The producer ships the positions it sees; if the
replay ends anywhere else, the two sides disagree about the railway and no
recommendation is returned, because a KPI from the wrong state looks exactly like
one from the right state.

A native action is a dict with two keys, both keyed by train handle:

``moves``  one Flatland action int per train, applied this step
``holds``  optional: dispatcher orders, the number of steps a train must wait
"""
from __future__ import annotations

import copy
import logging
from functools import lru_cache
from typing import Any

from a3s_core import A3SRecommendation, Environment, SerializedEnvironmentState

from .serialization import position_list

logger = logging.getLogger(__name__)

DO_NOTHING, MOVE_LEFT, MOVE_FORWARD, MOVE_RIGHT, STOP_MOVING = range(5)
# Any fixed seed will do: the map, line and timetable are all given. maze-flatland
# only needs the environment to have a seed history.
RESET_SEED = 0


@lru_cache(maxsize=None)
def rail_map(grid: tuple[tuple[int, ...], ...]) -> Any:
    """
    Builds the track network of a grid, once.

    Flatland keeps what it looks up about a map object, and with it the object, for
    good. A new one per request and per fork would fill the memory; nothing ever
    changes a map, so all of them share it. None is dropped from this cache either:
    Flatland would keep it all the same, and the next request would add another.

    :param tuple grid: Flatland transition ints, row-major.
    :return RailGridTransitionMap: The track network.
    """
    import numpy as np
    from flatland.envs.rail_generators import RailEnvTransitions
    from flatland.envs.rail_grid_transition_map import RailGridTransitionMap

    cells = np.array(grid, dtype=np.uint16)
    height, width = cells.shape
    return RailGridTransitionMap(
        width=width, height=height, transitions=RailEnvTransitions(), grid=cells
    )


def build_rail_env(state: dict[str, Any]) -> Any:
    """
    Builds the Flatland env of a serialized episode, at its first step.

    Mirrors ``load_env`` of the simulator (sim/map_loader.py). Flatland is
    imported here rather than at module level so that registering the use case
    stays free.

    :param dict state: The ``flatland_replay_v1`` blob.
    :return RailEnv: The reset environment.
    """
    from flatland.core.env_observation_builder import DummyObservationBuilder
    from flatland.envs.line_generators import BaseLineGen, Line
    from flatland.envs.rail_env import RailEnv
    from flatland.envs.rail_generators import rail_from_grid_transition_map
    from flatland.envs.rail_trainrun_data_structures import Waypoint

    trains = state["trains"]
    rail = rail_map(tuple(map(tuple, state["grid"])))

    class FixedLine(BaseLineGen):
        """Line generator that returns the scenario's trains as they are."""

        def generate(self, rail, num_agents, hints, num_resets, np_random):
            """
            Returns the fixed line; every argument is ignored.

            :param RailGridTransitionMap rail: The track network.
            :param int num_agents: Number of trains.
            :param dict hints: Hints of the rail generator.
            :param int num_resets: Number of resets so far.
            :param RandomState np_random: Flatland's random state.
            :return Line: Start and target of every train, at full speed.
            """
            waypoints = [
                [
                    [Waypoint(tuple(train["start"]), train["direction"])],
                    [Waypoint(tuple(train["target"]), None)],
                ]
                for train in trains
            ]
            return Line(agent_waypoints=waypoints, agent_speeds=[1.0] * len(trains))

    rail_env = RailEnv(
        width=rail.width,
        height=rail.height,
        rail_generator=rail_from_grid_transition_map(rail),
        line_generator=FixedLine(),
        number_of_agents=len(trains),
        obs_builder_object=DummyObservationBuilder(),
    )
    rail_env.reset(random_seed=RESET_SEED)
    rail_env._max_episode_steps = int(state["max_episode_steps"])
    for agent, train in zip(rail_env.agents, trains):
        agent.earliest_departure = int(train["earliest_departure"])
        agent.latest_arrival = int(train["latest_arrival"])
    return rail_env


class RailwayEnvironment(Environment):
    """Replays and projects one Railway episode."""

    def __init__(self) -> None:
        """Creates an environment that holds no episode until :meth:`prepare`."""
        self.rail_env = None
        self.trains: list[dict[str, Any]] = []
        self.holds: list[int] = []
        self.speed_holds: list[int] = []
        self.energy = 0
        self._cells: list[list[int] | None] = []
        # What the trains were really told in the last step, after the holds: the
        # actions another simulator has to apply to reproduce this one.
        self._applied: list[int] = []

    # -- Environment interface -------------------------------------------------

    def prepare(
        self, environment_state: SerializedEnvironmentState | None
    ) -> dict[str, Any] | None:
        """
        Rebuilds the serialized episode by replaying its actions.

        :param SerializedEnvironmentState environment_state: State envelope.
        :return dict: The observation reached, or ``None`` without a state, when
            the replay does not end where the producer says it is, or when the
            episode is over and nothing is left to recommend.
        """
        if environment_state is None:
            return None
        state = environment_state.state
        self.reset(state)
        # The history holds the actions after the holds, so it is replayed as is.
        for step, joint_action in enumerate(state["actions"]):
            if self.rail_env.dones["__all__"]:
                logger.error("Railway replay: the episode ended before step %d", step)
                return None
            self._advance([int(action) for action in joint_action])
        expected = position_list(state["positions"])
        if self._cells != expected:
            logger.error(
                "Railway replay diverged at step %d: reached %s, producer is at %s",
                len(state["actions"]), self._cells, expected,
            )
            return None
        if self.rail_env.dones["__all__"]:
            logger.info("Railway: the episode is over, nothing to recommend")
            return None
        self.holds = [int(steps) for steps in state["holds"]]
        self.speed_holds = [int(steps) for steps in state["speed_holds"]]
        return self.observation()

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """
        Advances the episode one step, with the simulator's holds on top.

        :param dict action: Native action, see the module documentation.
        :return tuple: ``(observation, done)``.
        """
        self.hold(action.get("holds", {}))
        joint_action = []
        for handle in range(len(self.trains)):
            move = int(action["moves"][handle])
            for holds in (self.holds, self.speed_holds):
                if holds[handle] > 0:
                    holds[handle] -= 1
                    move = STOP_MOVING
                    break
            joint_action.append(move)

        before = self._cells
        self._advance(joint_action)
        self._start_speed_holds(before)
        return self.observation(), bool(self.rail_env.dones["__all__"])

    def fork(self) -> "RailwayEnvironment":
        """
        Returns an independent branch at the current step.

        :return RailwayEnvironment: A deep copy that shares the map, see
            :func:`rail_map`.
        """
        rail = self.rail_env.rail
        return copy.deepcopy(self, {id(rail): rail})

    def kpis(self, observation: dict[str, Any]) -> dict[str, int]:
        """
        Computes the KPIs InteractiveAI's Railway panel shows.

        Same definitions as the simulator's sim/kpis.py, in steps: a train that
        has not arrived counts with the delay it has so far; energy is the number
        of steps all trains have spent on the grid.

        :param dict observation: An observation of this environment.
        :return dict: ``delay``, one ``delay:<train name>`` each, and ``energy``.
        """
        delays = {}
        for train, arrival in zip(self.trains, observation["arrivals"]):
            reached = observation["step"] if arrival is None else arrival
            delays[f"delay:{train['name']}"] = max(
                0, reached - int(train["latest_arrival"])
            )
        return {
            "delay": sum(delays.values()),
            **delays,
            "energy": observation["energy"],
        }

    def timestep(self, observation: dict[str, Any]) -> int:
        """
        Reads the simulation step of an observation.

        :param dict observation: An observation of this environment.
        :return int: The number of steps since the start of the episode.
        """
        return observation["step"]

    def format_recommendation(
        self,
        observation: dict[str, Any],
        action: dict[str, Any],
        kpis: dict[str, int],
        agent_type: str,
        step: int,
        branch_index: int,
        *,
        done: bool,
        env_timestep: int | None,
    ) -> A3SRecommendation:
        """
        Renders one projected step.

        ``actions`` carries what each train was really told, holds included, so
        the steps of a branch form a script the simulator can play back exactly.

        :param dict observation: Observation reached after ``action``.
        :param dict action: The native action taken at this step.
        :param dict kpis: KPIs of ``observation``.
        :param str agent_type: Source label of the proposing agent.
        :param int step: 1-based rollout step.
        :param int branch_index: 0-based index of the candidate.
        :param bool done: Whether the episode ended with this step.
        :param int env_timestep: Simulation step of ``observation``.
        :return A3SRecommendation: The normalized recommendation.
        """
        return A3SRecommendation(
            title=f"{self._title(action)}_step_{step}",
            description=self._describe(observation, done),
            actions=[
                {f"Train_{handle}": move for handle, move in enumerate(self._applied)}
            ],
            agent_type=agent_type,
            kpis=kpis,
            branch_index=branch_index,
            step=step,
            done=done,
            env_timestep=env_timestep,
        )

    # -- Railway-specific surface ----------------------------------------------

    def reset(self, state: dict[str, Any]) -> None:
        """
        Positions the environment at the first step of an episode.

        :param dict state: The ``flatland_replay_v1`` blob; its history, positions
            and holds are not read.
        """
        n_trains = len(state["trains"])
        self.trains = state["trains"]
        self.rail_env = build_rail_env(state)
        self.holds = [0] * n_trains
        self.speed_holds = [0] * n_trains
        self.energy = 0
        self._cells = [None] * n_trains
        self._applied = [DO_NOTHING] * n_trains

    def hold(self, holds: dict[int, int]) -> None:
        """
        Holds trains, as an event or a decision does; that ends a running speed hold.

        :param dict holds: Number of steps per train handle.
        """
        for handle, steps in holds.items():
            self.holds[handle], self.speed_holds[handle] = int(steps), 0

    def observation(self) -> dict[str, Any]:
        """
        Returns the current observation.

        :return dict: The live ``rail_env`` the agents read, the ``step``, the
            trains' ``positions``, the remaining ``blocked`` steps per train,
            whether a train is ``pending`` (held or not yet due, so the standstill
            will end by itself), the ``arrivals`` so far and the ``energy`` spent.
        """
        blocked = [max(pair) for pair in zip(self.holds, self.speed_holds)]
        return {
            "rail_env": self.rail_env,
            "step": int(self.rail_env._elapsed_steps),
            "positions": self._cells,
            "blocked": blocked,
            "pending": any(blocked)
            or any("WAITING" in agent.state.name for agent in self.rail_env.agents),
            # The simulator counts an arrival at the index of the step it happens in,
            # Flatland at the number of steps done by then.
            "arrivals": [
                None if agent.arrival_time is None else int(agent.arrival_time) - 1
                for agent in self.rail_env.agents
            ],
            "energy": self.energy,
        }

    def _advance(self, joint_action: list[int]) -> None:
        """
        Steps Flatland and records positions and energy.

        :param list joint_action: One Flatland action int per train.
        """
        from flatland.envs.rail_env_action import RailEnvActions

        self.rail_env.step(
            {handle: RailEnvActions(move) for handle, move in enumerate(joint_action)}
        )
        self._applied = joint_action
        self._cells = position_list([agent.position for agent in self.rail_env.agents])
        self.energy += sum(cell is not None for cell in self._cells)

    def _start_speed_holds(self, before: list[list[int] | None]) -> None:
        """
        Holds every slow train that has just entered a cell.

        :param list before: The trains' cells one step earlier.
        """
        for handle, train in enumerate(self.trains):
            cell, speed = self._cells[handle], float(train["speed"])
            if speed >= 1.0 or cell is None or cell == before[handle]:
                continue
            if self.holds[handle] == 0 and self.speed_holds[handle] == 0:
                self.speed_holds[handle] = round(1.0 / speed) - 1

    def _title(self, action: dict[str, Any]) -> str:
        """
        Names a candidate by its dispatcher orders.

        :param dict action: The native action.
        :return str: The title.
        """
        orders = [
            f"{self.trains[handle]['name']} waits {steps} steps"
            for handle, steps in action.get("holds", {}).items()
        ]
        return ", ".join(orders) or "No extra hold"

    def _describe(self, observation: dict[str, Any], done: bool) -> str:
        """
        Says how the trains stand after a projected step.

        :param dict observation: The observation reached.
        :param bool done: Whether the episode ended.
        :return str: One sentence.
        """
        missing = [
            train["name"]
            for train, arrival in zip(self.trains, observation["arrivals"])
            if arrival is None
        ]
        if not missing:
            return f"All trains arrive by step {max(observation['arrivals'])}."
        if done:
            return f"Not resolved: {', '.join(missing)} would not arrive."
        return f"Step {observation['step']}: under way or waiting: {', '.join(missing)}."

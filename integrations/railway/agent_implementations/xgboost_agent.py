# Recommendation engine of the Railway use case: the XGBoost policy drives the
# trains, and dispatcher orders ("train X waits k steps") give the alternatives.
"""XGBoost agent for the Railway use case.

Left alone, a policy has a single answer to a situation, but an operator needs
distinct ones to weigh. The alternatives are therefore what a dispatcher would
order - one train waits a while - with the policy driving all trains around that
order. Every alternative is rolled out to the end of the episode before it is
proposed, for two reasons: they are ranked by what they lead to, and one that
leaves a train stranded is never offered.
"""
from __future__ import annotations

import logging
import pickle
from typing import Any

from a3s_core import Agent

from ..environment import RailwayEnvironment
from .xgboost_policy import MODEL_PATH, build_policy, choose_moves

logger = logging.getLogger(__name__)

# How long a train may be ordered to wait, in steps. Longer holds only cost delay
# on these maps; each entry adds one rollout per train to a request.
HOLD_STEPS = (5, 10, 15)
# A rollout in which nothing has moved for this many steps, although every train is
# free to, is a deadlock. Playing it to the end would only take time.
STUCK_STEPS = 10


class RailwayAgent(Agent):
    """Proposes joint plans for all trains, driven by the XGBoost policy."""

    def __init__(self, environment: RailwayEnvironment) -> None:
        """
        Keeps the environment; the policy is loaded on first use.

        :param RailwayEnvironment environment: The environment the service
            prepares for a request, forked here to try out alternatives.
        """
        self._environment = environment
        self._policy = None
        # The policy's answers during one request, see act().
        self._moves: dict[bytes, dict[int, int]] = {}

    @property
    def agent_type(self) -> str:
        """
        Names the source of the recommendations.

        :return str: The label stamped on every recommendation.
        """
        return "IA"

    def propose(
        self, observation: dict[str, Any], n_actions: int
    ) -> list[dict[str, Any]]:
        """
        Returns the best distinct plans for the current state.

        :param dict observation: Observation of the prepared environment.
        :param int n_actions: Maximum number of plans.
        :return list: First native action of each plan, best first; empty if no
            plan brings every train to its target.
        """
        self._moves.clear()
        trials = []
        for holds in self._dispatcher_orders(observation):
            action = self._first_action(observation, holds)
            outcome, kpis = self._roll_out(action)
            if None in outcome["arrivals"]:
                continue
            score = (kpis["delay"], kpis["energy"], sum(holds.values()))
            trials.append((score, outcome["arrivals"], action))
        if not trials:
            logger.warning(
                "Railway: no plan from step %d brings every train to its target",
                observation["step"],
            )
        return self._distinct(sorted(trials, key=lambda trial: trial[0]), n_actions)

    def act(self, observation: dict[str, Any]) -> dict[str, Any]:
        """
        Follows the policy for one step.

        Asking it is most of a request's time, and plans often meet in the same
        state: the best ones are rolled out again to be returned, and others differ
        only for a while. The map is the same within a request, so the trains, their
        holds and the step are all the policy's answer depends on.

        :param dict observation: An observation of the environment.
        :return dict: The native action.
        """
        if self._policy is None:
            self._policy = build_policy(MODEL_PATH)
        state = pickle.dumps(
            (observation["step"], observation["blocked"], observation["rail_env"].agents)
        )
        if state not in self._moves:
            self._moves[state] = choose_moves(self._policy, observation)
        return {"moves": self._moves[state]}

    @staticmethod
    def _dispatcher_orders(observation: dict[str, Any]) -> list[dict[int, int]]:
        """
        Lists the orders to try.

        :param dict observation: The current observation.
        :return list: Hold duration per train: none at all, then each train that
            is still under way for each duration. Orders that a running hold
            already exceeds are left out, as they would shorten it.
        """
        orders: list[dict[int, int]] = [{}]
        for handle, arrival in enumerate(observation["arrivals"]):
            if arrival is None:
                blocked = observation["blocked"][handle]
                orders += [{handle: steps} for steps in HOLD_STEPS if steps > blocked]
        return orders

    def _first_action(
        self, observation: dict[str, Any], holds: dict[int, int]
    ) -> dict[str, Any]:
        """
        Combines an order with the policy's reaction to it.

        :param dict observation: The current observation.
        :param dict holds: The order, hold duration per train.
        :return dict: The native action.
        """
        blocked = [
            holds.get(handle, steps)
            for handle, steps in enumerate(observation["blocked"])
        ]
        return {**self.act({**observation, "blocked": blocked}), "holds": holds}

    def _roll_out(self, action: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
        """
        Plays a plan to its end on a copy of the environment.

        :param dict action: The plan's first native action.
        :return tuple: The last observation and its KPIs; a train that has not
            arrived in it never will.
        """
        branch = self._environment.fork()
        observation, done = branch.step(action)
        idle = 0
        while not done and idle < STUCK_STEPS:
            before = observation["positions"]
            observation, done = branch.step(self.act(observation))
            moved = observation["positions"] != before
            idle = 0 if moved or observation["pending"] else idle + 1
        return observation, branch.kpis(observation)

    @staticmethod
    def _distinct(
        trials: list[tuple[tuple, list[int], dict[str, Any]]], n_actions: int
    ) -> list[dict[str, Any]]:
        """
        Picks plans that differ for the operator.

        :param list trials: ``(score, arrivals, action)``, best first.
        :param int n_actions: Maximum number of plans.
        :return list: The actions of the best plan per held train, leaving out
            plans in which every train arrives when it does in a better one.
        """
        picked, seen_orders, seen_arrivals = [], set(), []
        for _, arrivals, action in trials:
            order = tuple(action["holds"])
            if order in seen_orders or arrivals in seen_arrivals:
                continue
            seen_orders.add(order)
            seen_arrivals.append(arrivals)
            picked.append(action)
        return picked[: max(0, int(n_actions))]

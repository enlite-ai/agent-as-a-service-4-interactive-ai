# Declares the Railway use case to the environment-agnostic A3S core.
"""Wires the Flatland environment and the XGBoost agent into the A3S core.

Enable it with ``A3S_USE_CASES=integrations.railway:RailwayUseCase`` (comma
separated with others) and address it with ``?use_case=Railway``.
"""
from __future__ import annotations

from a3s_core import Agent, Environment, EnvironmentUseCase, SerializedEnvironmentState

from .agent_implementations.xgboost_agent import RailwayAgent
from .environment import RailwayEnvironment
from .serialization import validate_flatland_envelope


class RailwayUseCase(EnvironmentUseCase):
    """InteractiveAI's Railway use case, simulated with Flatland."""

    @property
    def name(self) -> str:
        """
        Names the use case.

        :return str: The name callers address this backend by.
        """
        return "Railway"

    def build_environment(self) -> Environment:
        """
        Builds the Flatland environment adapter.

        :return Environment: The Railway environment.
        """
        return RailwayEnvironment()

    def build_agent(self, environment: Environment) -> Agent:
        """
        Builds the recommendation engine.

        :param Environment environment: The environment the agent acts on.
        :return Agent: The Railway agent.
        """
        return RailwayAgent(environment)

    def validate_envelope(self, envelope: SerializedEnvironmentState) -> None:
        """
        Rejects an envelope this build cannot replay, at the API edge.

        :param SerializedEnvironmentState envelope: The incoming envelope.
        :raises ValueError: If the envelope is not a Flatland replay.
        """
        validate_flatland_envelope(envelope)

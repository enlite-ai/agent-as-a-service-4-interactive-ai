# Tests the Railway use case against runs recorded from InteractiveAI's simulator.
"""Railway environment, agent and endpoint.

``fixtures/railway_runs.json`` holds two runs recorded from the InteractiveAI
Railway simulator (``usecases_examples/Railway``): the ``environment_state`` it
published at the decision, and the actions, positions and KPIs of the rest of the
run. Scenario 1 has trains held by events, scenario 3 a train at reduced speed.

Needs the ``railway`` extra. The tests of the trained policy also need the starter
kit and a model under ``resources/Railway/`` and are skipped without them.
"""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("flatland")

from a3s_core import SerializedEnvironmentState
from integrations.railway.agent_implementations import xgboost_policy
from integrations.railway.agent_implementations.xgboost_agent import RailwayAgent
from integrations.railway.environment import (
    MOVE_FORWARD,
    STOP_MOVING,
    RailwayEnvironment,
    rail_map,
)
from integrations.railway.serialization import validate_flatland_envelope
from integrations.railway.training.expert import expert_moves

RUNS = json.loads(
    (Path(__file__).parent / "fixtures" / "railway_runs.json").read_text("utf-8")
)
needs_model = pytest.mark.skipif(
    not (xgboost_policy.MODEL_PATH.exists() and xgboost_policy.STARTER_KIT_PATH.exists()),
    reason="no trained model or starter kit under resources/Railway",
)


def envelope(run: str) -> SerializedEnvironmentState:
    """
    Returns a recorded decision state.

    :param str run: The scenario's name.
    :return SerializedEnvironmentState: A fresh copy of the envelope.
    """
    return SerializedEnvironmentState(**copy.deepcopy(RUNS[run]["decision"]))


def prepared(run: str) -> RailwayEnvironment:
    """
    Returns an environment positioned at a recorded decision.

    :param str run: The scenario's name.
    :return RailwayEnvironment: The environment.
    """
    environment = RailwayEnvironment()
    assert environment.prepare(envelope(run)) is not None
    return environment


def everyone(environment: RailwayEnvironment, move: int) -> dict:
    """
    Builds the native action that gives every train the same move.

    :param RailwayEnvironment environment: For its number of trains.
    :param int move: The Flatland action.
    :return dict: The native action.
    """
    return {"moves": dict.fromkeys(range(len(environment.trains)), move)}


@pytest.mark.parametrize("run", sorted(RUNS))
def test_a_projection_ends_where_the_simulator_did(run):
    environment, end = prepared(run), RUNS[run]["end"]
    for joint_action in end["actions"]:
        observation, done = environment.step({"moves": dict(enumerate(joint_action))})
    assert done
    assert observation["positions"] == end["positions"]
    assert environment.kpis(observation) == end["kpis"]


def test_a_replay_that_ends_elsewhere_is_refused():
    wrong = envelope("scenario1")
    wrong.state["positions"][0] = [0, 0]
    assert RailwayEnvironment().prepare(wrong) is None
    lost_step = envelope("scenario1")
    lost_step.state["actions"].pop()
    assert RailwayEnvironment().prepare(lost_step) is None
    assert RailwayEnvironment().prepare(None) is None


@pytest.mark.parametrize("run", sorted(RUNS))
def test_a_finished_episode_has_nothing_to_recommend(run):
    arrived, end = envelope(run), RUNS[run]["end"]
    arrived.state["actions"] += end["actions"]
    arrived.state["positions"] = end["positions"]
    assert RailwayEnvironment().prepare(arrived) is None
    out_of_time = envelope(run)
    out_of_time.state["max_episode_steps"] = len(out_of_time.state["actions"])
    assert RailwayEnvironment().prepare(out_of_time) is None
    out_of_time.state["max_episode_steps"] += 1
    assert RailwayEnvironment().prepare(out_of_time) is not None


@pytest.mark.parametrize(
    "damage",
    [
        lambda e: setattr(e, "serializer", "pickle"),
        lambda e: e.state.pop("holds"),
        lambda e: e.state["positions"].pop(),
        lambda e: e.state["actions"].append([2]),
        lambda e: e.state.update(trains=[]),
    ],
)
def test_an_unreadable_envelope_is_rejected(damage):
    broken = envelope("scenario1")
    validate_flatland_envelope(broken)
    damage(broken)
    with pytest.raises(ValueError):
        validate_flatland_envelope(broken)


def test_held_trains_stand_still_and_the_plan_says_so():
    environment = prepared("scenario1")
    held = environment.observation()["blocked"]
    assert held[0] > 1 and held[2] == 0
    before = environment.observation()["positions"]
    observation, done = environment.step(everyone(environment, MOVE_FORWARD))
    assert observation["positions"][0] == before[0]
    assert observation["positions"][2] != before[2]
    assert observation["blocked"][0] == held[0] - 1
    rendered = environment.format_recommendation(
        observation, {}, {}, "IA", 1, 0, done=done, env_timestep=41
    )
    # what the trains were really told, so that another simulator can follow it
    assert rendered.actions == [
        {"Train_0": STOP_MOVING, "Train_1": STOP_MOVING, "Train_2": MOVE_FORWARD}
    ]


def test_a_slow_train_takes_its_time_per_cell():
    environment = prepared("scenario3")
    assert environment.trains[0]["speed"] == 0.5
    cells = []
    for _ in range(6):
        observation, _ = environment.step(everyone(environment, MOVE_FORWARD))
        cells.append(tuple(observation["positions"][0]))
    assert len(set(cells)) in (3, 4)  # a new cell every other step


def test_a_fork_leaves_the_prepared_environment_alone():
    environment = prepared("scenario1")
    before = environment.observation()
    branch = environment.fork()
    for _ in range(5):
        branch.step({**everyone(branch, MOVE_FORWARD), "holds": {2: 3}})
    after = environment.observation()
    assert {k: v for k, v in after.items() if k != "rail_env"} == {
        k: v for k, v in before.items() if k != "rail_env"
    }


def test_episodes_and_forks_share_the_map():
    """Flatland never lets go of a map, so one per request would fill the memory."""
    first, second = prepared("scenario1"), prepared("scenario1")
    assert first.rail_env is not second.rail_env
    assert first.rail_env.rail is second.rail_env.rail
    assert first.fork().rail_env.rail is first.rail_env.rail
    assert prepared("scenario3").rail_env.rail is not first.rail_env.rail
    for width in range(1, 51):  # however many other maps come in between
        rail_map(((0,) * width,))
    assert prepared("scenario1").rail_env.rail is first.rail_env.rail


@pytest.fixture
def planned_agent(monkeypatch):
    """
    Lets the planning expert stand in for the trained policy.

    :param MonkeyPatch monkeypatch: pytest's fixture.
    """

    def act(self, observation):
        moves = expert_moves(observation, self._environment.trains)
        return {"moves": moves} if moves else everyone(self._environment, STOP_MOVING)

    monkeypatch.setattr(RailwayAgent, "act", act)


def test_proposals_are_ranked_distinct_and_complete(planned_agent):
    environment = prepared("scenario1")
    agent = RailwayAgent(environment)
    actions = agent.propose(environment.observation(), 3)
    assert 2 <= len(actions) <= 3
    outcomes = [agent._roll_out(action) for action in actions]
    assert all(None not in observation["arrivals"] for observation, _ in outcomes)
    delays = [kpis["delay"] for _, kpis in outcomes]
    assert delays == sorted(delays)
    assert len({tuple(observation["arrivals"]) for observation, _ in outcomes}) == len(actions)
    assert len({tuple(action["holds"]) for action in actions}) == len(actions)


def test_a_plan_that_strands_a_train_is_not_offered(monkeypatch):
    monkeypatch.setattr(
        RailwayAgent, "act", lambda self, _: everyone(self._environment, STOP_MOVING)
    )
    environment = prepared("scenario1")
    assert RailwayAgent(environment).propose(environment.observation(), 3) == []


def test_the_endpoint_returns_whole_plans(planned_agent, monkeypatch):
    monkeypatch.setattr("api.utils.USE_CASE_SPECS", ["integrations.railway:RailwayUseCase"])
    from app import create_app

    client = create_app("test").test_client()
    url = "/api/v1/recommendation?use_case=Railway"
    context = {"environment_state": RUNS["scenario1"]["decision"]}
    response = client.post(
        url,
        json={"context": context, "options": {"max_recommendations": 2, "n_steps": 300}},
    )
    assert response.status_code == 200
    steps = [entry for entry in response.get_json() if entry["branch_index"] == 0]
    assert [entry["step"] for entry in steps] == list(range(1, len(steps) + 1))
    assert steps[0]["env_timestep"] == 41 and steps[-1]["done"]
    assert set(steps[-1]["kpis"]) == set(RUNS["scenario1"]["end"]["kpis"])

    context = {"environment_state": {**RUNS["scenario1"]["decision"], "serializer": "x"}}
    assert client.post(url, json={"context": context}).status_code == 400


@needs_model
def test_the_policy_sees_the_environment_it_is_asked_about():
    """The kit's policy describes the *previous* environment unless it is adapted."""
    policy = xgboost_policy.build_policy(xgboost_policy.MODEL_PATH)

    def seen(run: str) -> tuple:
        """
        Asks the policy about a recorded decision.

        :param str run: The scenario's name.
        :return tuple: The moves and the features they were chosen from.
        """
        moves = xgboost_policy.choose_moves(policy, prepared(run).observation())
        return moves, np.nan_to_num([policy.seen[h][0] for h in sorted(policy.seen)])

    first_moves, first_features = seen("scenario1")
    seen("scenario3")
    moves, features = seen("scenario1")
    assert moves == first_moves
    np.testing.assert_array_equal(features, first_features)


@needs_model
@pytest.mark.parametrize("run", sorted(RUNS))
def test_the_trained_agent_resolves_the_decision(run):
    environment = prepared(run)
    agent = RailwayAgent(environment)
    actions = agent.propose(environment.observation(), 3)
    assert actions
    best, kpis = agent._roll_out(actions[0])
    assert None not in best["arrivals"]
    assert kpis["delay"] <= RUNS[run]["end"]["kpis"]["delay"]

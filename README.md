# A3S — Agent-as-a-Service

This repository implements the functionalities developed as part of Task 3.1 (Human-in-the-Loop) within the AI4REALNET project.

A standalone recommendation service: given a serialized environment state it
reconstructs that environment, asks an agent for candidate actions, and for each
candidate applies it and then follows the agent's policy for the next `n_steps`
timesteps — returning one recommendation per (candidate, timestep) with the KPIs
actually reached.

The core is environment-agnostic; each environment ships as a self-contained
integration. There are two:

- **PowerGrid** (Grid2Op) speaks the same HTTP API as the external RL agent
  (`T2.1_deep_expert`) InteractiveAI calls by default, so it is a drop-in
  replacement for it. "Run it" below is about this one.
- **Railway** (Flatland) plans at the decisions of InteractiveAI's Railway
  simulator: see [Railway](#railway).

Design, payload formats and how to add an environment:
[`docs/architecture.md`](docs/architecture.md).

## Supported By

| <a href="https://maze-rl.readthedocs.io/en/latest/"> <img src="assets/logo/logo-mazerl.png" width="400"/> </a> | <a href="https://www.enlite.ai/"> <img src="assets/logo/enliteAI_logo_text.png" width="400"/> </a> | <a href="https://ai4realnet.eu"> <img src="assets/logo/AI4REALNET_logo.png" width="400"/> </a> |
|:-------------------------------------------------------------------------------------------------------------------------------| -------------------------------------------------------------------------------------------------- |-----------------------------------------------------------------------------------------------:|


## InteractiveAI

InteractiveAI is the operator-facing UI and recommendation gateway that A3S serves:
it renders the simulator state and calls out to A3S (or the external RL agent) for
recommendations. This repo (`a3s-service/`) lives inside the InteractiveAI checkout,
which you get from [`github.com/ainetus/InteractiveAI`](https://github.com/ainetus/InteractiveAI) —
see that repo's own README for how to download and install it. Then, from the root
of that checkout:

```bash
git clone https://github.com/enlite-ai/agent-as-a-service-4-interactive-ai.git a3s-service
```

## Run it

A3S and InteractiveAI start independently, A3S first.

**1. Fetch the resources** (once per checkout — they are not committed):

```bash
cd a3s-service

# the T2.1 agent code and its action list live on the `docker` branch
git clone --branch docker https://github.com/ainetus/T2.1_deep_expert.git \
    resources/PowerGrid/T2.1_deep_expert

# its PPO checkpoint is not in git: it is an asset of the models-v1 release.
# The zip holds model/PPO_SB3.zip, so unpack it into PPO_SB3/.
curl -L -o /tmp/PPO_SB3_models-v1.zip \
    https://github.com/ainetus/T2.1_deep_expert/releases/download/models-v1/PPO_SB3_ai4realnet_small_models-v1.zip
unzip -o /tmp/PPO_SB3_models-v1.zip -d resources/PowerGrid/T2.1_deep_expert/PPO_SB3

# the simulator's config, grid data and the xd agent: copy them from the
# InteractiveAI checkout around this one, so A3S replays exactly the grid the
# simulator runs (same files as IRT-SystemX/InteractiveAI usecases_examples/PowerGrid)
SIM=../usecases_examples/PowerGrid
DST=resources/PowerGrid/PowerGridgrid2op_poc_simulator
mkdir -p $DST
cp $SIM/config/CONFIG.toml $DST/CONFIG_POWERGRID.toml
cp -r $SIM/Ressources/env_ICAPS_input_data_test $SIM/Ressources/XD_silly_repo $DST/
```

The result must look like this:

```
resources/PowerGrid/
├── PowerGridgrid2op_poc_simulator/
│   ├── CONFIG_POWERGRID.toml        # env name, scenario, seeds
│   ├── env_ICAPS_input_data_test/   # Grid2Op env data + chronics
│   └── XD_silly_repo/submission/    # the `xd` agent
└── T2.1_deep_expert/                # the `t2.1` agent (default)
    ├── ExpertAgent/assets/whole_action_space.npz
    └── PPO_SB3/model/PPO_SB3.zip
```

Check it with:

```bash
./docker/check_agents.sh          # every agent; fails if none is usable
./docker/check_agents.sh t2.1     # just that one
```

It lists exactly which files are missing per agent. `local_setup.sh` runs the
same check on the agent you selected and refuses to build if it fails.

The resources are copied into the image at build time, so after changing them
rebuild: rerunning `local_setup.sh` does that (it always builds).

**2. Build and start A3S:**

```bash
./docker/local_setup.sh             # from a3s-service/
```

The first build pulls torch / Grid2Op / LightSim2Grid and takes a while;
afterwards unchanged sources rebuild in seconds. The script ends with the health
check and prints the URL InteractiveAI has to call:

```
  For InteractiveAI:  http://host.docker.internal:5010/api/v1/recommendation
```

**3. Start InteractiveAI against it**, from the InteractiveAI repo root:

```bash
./local_setup.sh --a3s          # A3S on the default port 5010: no URL needed
./local_setup.sh --a3s <URL>    # any other port: the URL step 2 printed,
                                # e.g. http://host.docker.internal:6000/api/v1/recommendation
```

That points `cab_recommendation` at A3S and fails fast if nothing answers there.
It must be the `host.docker.internal` URL, not `localhost`: the recommendation
service calls it from inside its own container. Nothing in `.secrets` needs to
change — `--a3s` wins over `RL_AGENT_API_URL` for that run, and A3S needs no token.
It also raises the recommendation timeout (`RL_AGENT_TIMEOUT`) from 30 s to 110 s,
because A3S plays every candidate forward before it answers.

`local_setup.sh` prints the login for the InteractiveAI UI and PowerGrid simulator
at the end: user `powergrid_user`, password `test`.

Without `--a3s`, InteractiveAI uses whatever `RL_AGENT_API_URL` in
`config/dev/cab-standalone/.secrets` says — by default the external RL agent.

**Stop:** `./docker/local_stop.sh` here, `./local_stop.sh` at the repo root.

### Options

```bash
./docker/local_setup.sh --port 6000   # publish on another host port (default 5010)
./docker/local_setup.sh --agent xd    # serve PowerGrid with the xd agent (default t2.1)
./docker/local_setup.sh --rebuild     # build from scratch, ignoring the cache
```

`A3S_PORT` and `A3S_POWERGRID_AGENT` do the same as env vars; the flags win.
Reach for `--rebuild` when the cache is lying to you: a changed base image or
pinned dependency, a half-finished earlier build, or a container still running
code you know you edited.

### Without the script

`local_setup.sh` is only these four commands plus the checks. Run them by hand if
you need to change one:

```bash
# 1. resources are in place
./docker/check_agents.sh t2.1

# 2. build
docker build --build-arg A3S_POWERGRID_AGENT=t2.1 -f docker/Dockerfile -t caba3s-local .

# 3. run (the container always listens on 5010; -p moves the host side)
docker run -d --name caba3s-local -p 5010:5010 \
  -e "FLASK_APP=app:create_app('dev')" \
  -e A3S_POWERGRID_AGENT=t2.1 \
  caba3s-local

# 4. health
curl localhost:5010/api/v1/health     # {"message": "Ok"}
```

Then either keep using `./local_setup.sh --a3s <url>` at the repo root, or set

```sh
export RL_AGENT_API_URL=http://host.docker.internal:5010/api/v1/recommendation
export RL_AGENT_TIMEOUT=110   # the 30 s default cuts A3S off; --a3s sets this for you
```

in `config/dev/cab-standalone/.secrets` and run `./local_setup.sh` without the flag.
To offer A3S next to the other agents instead of in place of the first one, set
`RL_AGENT_4_API_URL` there instead (it already defaults to a 110 s timeout); see
InteractiveAI's README.

If it does not come up: `docker logs caba3s-local`. Skipping step 1 is the usual
cause — a missing resource file surfaces on the first recommendation request, not
at startup, so the container looks healthy and the panel stays empty.

## Railway

InteractiveAI's Railway simulator pauses at a conflict between trains and asks the
operator to decide. With A3S the options are an agent's plans instead of scripted
ones: the XGBoost policy of the
[Flatland starter kit](https://github.com/enliteai-maze/flatland-benchmarks-f3-starterkit/tree/xg-boost-policy)
drives all trains to the end of the run, once per plan. The three steps are the same
as for PowerGrid.

> InteractiveAI's side of this (`RAILWAY_AGENT_API_URL`, the KPI projection popup) is
> in [ainetus/InteractiveAI#45](https://github.com/ainetus/InteractiveAI/pull/45) and
> not merged yet: until it is, use that pull request's branch in step 3.

**1. Fetch the resources** (once per checkout — they are not committed):

```bash
cd a3s-service

# the agent's code: the starter kit
git clone --branch xg-boost-policy \
    https://github.com/enliteai-maze/flatland-benchmarks-f3-starterkit.git \
    resources/Railway/flatland-benchmarks-f3-starterkit

# the agent's model: train it on variants of the simulator's scenarios (about 4 minutes)
uv venv --python 3.11 && uv pip install ".[railway]"      # uv: https://docs.astral.sh/uv/
.venv/bin/python -m integrations.railway.training.train --simulator ../usecases_examples/Railway
```

The result must look like this; `local_setup.sh` refuses to build without it:

```
resources/Railway/
├── flatland-benchmarks-f3-starterkit/my_orga/   # the agent's code
└── model/xgboost.ubj                            # its trained model
```

Expect a model that brings every train to its target in all six scenarios and in about
97% of unseen variants (the starter kit's own model: 65%).

**2. Build and start A3S:**

```bash
./docker/local_setup.sh --use-case railway      # from a3s-service/
```

**3. Start InteractiveAI against it**, from the InteractiveAI repo root, then the
Railway simulator:

```bash
RAILWAY_AGENT_API_URL=http://host.docker.internal:5010/api/v1/recommendation ./local_setup.sh
docker compose -f usecases_examples/Railway/docker-compose.yml up -d --build
```

Log in at <http://localhost:3200> as `railway_user`, password `test`, and start a single
run in "Recommendation mode". When it pauses, open the card marked "Decision": R0, R1 and
R2 are A3S's plans, and "Show KPI projections" shows how each one develops. Apply one, and
the simulator plays it back. ("Co-learning" always keeps the scripted options.)

If the options are in German, they are the scripted ones and A3S gave no answer:
`docker logs cab_recommendation` says why.

**Stop:** `A3S_CONTAINER=caba3s-railway ./docker/local_stop.sh` here; at the repo root
`docker compose -f usecases_examples/Railway/docker-compose.yml down` and `./local_stop.sh`.

### Without Docker

Quicker to start, with InteractiveAI's Railway dev stack (Python 3.11 or 3.12, Node 20+)
in place of steps 2 and 3:

```bash
# A3S, from a3s-service/
A3S_USE_CASES=integrations.railway:RailwayUseCase FLASK_APP="app:create_app('dev')" \
    .venv/bin/python -m flask run --port 5010

# InteractiveAI, from its repo root in a second terminal; build the page once
(cd frontend && npm ci && VITE_RAILWAY_SIMU=/railway-simu npm run build-only)
RAILWAY_AGENT_API_URL=http://127.0.0.1:5010/api/v1/recommendation \
    usecases_examples/Railway/devstack/start.sh
```

Any name and password log in. The recommendation service's log is
`.cache/railway-devstack/logs/recommendation-service.log`.

## API

```
GET  /api/v1/health
POST /api/v1/recommendation[?use_case=PowerGrid]
```

`use_case` defaults to `PowerGrid`, so callers that do not send it keep working.
Both the native state envelope and the legacy `T2.1_deep_expert` body are
accepted; the shapes are in `docs/architecture.md`.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `A3S_USE_CASES` | `integrations.powergrid:PowerGridUseCase` | Comma-separated `module:Class` use cases to load |
| `A3S_DEFAULT_USE_CASE` | the first one loaded (`PowerGrid`) | Use case for requests without `?use_case=` |
| `A3S_POWERGRID_AGENT` | `t2.1` in the image, `xd` outside it | Policy serving PowerGrid: `t2.1` or `xd` (or `--agent`) |
| `A3S_T21_MODEL_PATH` / `A3S_T21_ACTION_SPACE_PATH` | the step 1 paths under `resources/PowerGrid/T2.1_deep_expert/` | T2.1 checkpoint + action list |
| `A3S_T21_ACT_TOP_K` / `A3S_T21_PROPOSE_SCAN_LIMIT` | 20 / 60 | T2.1 tuning |
| `A3S_RAILWAY_MODEL_PATH` / `A3S_RAILWAY_STARTERKIT_PATH` | the step 1 paths under `resources/Railway/` | Railway model + starter kit |

Both PowerGrid policies ship in the image and neither loads its model until its
first request, so switching is one variable plus a new container
(`./docker/local_setup.sh --agent xd`; a `docker restart` keeps the old value). `xd` is the
`XD_silly_repo` assistant (full planner for the fan-out); `t2.1` is the
`T2.1_deep_expert` PPO policy (one forward pass, then simulation down its
ranking). An unknown value fails at startup. What that comparison is and is not
is spelled out in `docs/architecture.md`.

For the exact-reconstruction path, producer and A3S must agree on scenario and
seed, on the basename of the Grid2Op env data directory
(`env_ICAPS_input_data_test`), and on the pinned Grid2Op / LightSim2Grid
versions — see `docs/architecture.md`.

## Adding an agent

An agent is another policy for an environment A3S already serves. For PowerGrid:

1. Subclass `a3s_core.Agent` in `integrations/powergrid/agent_implementations/`:
   - `agent_type` — source label shown on the recommendation in InteractiveAI
   - `propose(observation, n_actions)` — the candidates offered to the operator
   - `act(observation)` — one action, used to play each candidate forward.
     Must always return something valid (a do-nothing is fine).

   The constructor gets the `PowerGridEnvironment`. Load models on the first
   call, not in `__init__`, so an unselected agent costs nothing. Copy from
   `xd_agent.py` or `t2_1_agent.py`; `simulation.py` has the shared what-if helpers.
2. Register it under a short name in `RECOMMENDATION_ENGINES` in
   `integrations/powergrid/use_case.py`.
3. Add that name to `AGENTS` and its files to `agent_requires` in
   `docker/check_agents.sh`. Without this `local_setup.sh --agent` rejects it.
4. Put its assets under `resources/PowerGrid/` and its dependencies in
   `pyproject.toml` (the image installs the base deps plus the `t2-1` extra).

Run it with `./docker/local_setup.sh --agent <name>`. Nothing changes on the
InteractiveAI side — same URL, same response shape.

## Adding an environment

A new environment is a new package next to `integrations/powergrid/`. Nothing in
`a3s_core/` or `api/` changes.

1. Subclass `a3s_core.Environment`: `prepare` (rebuild the state from the
   request envelope), `step`, `fork` (an independent copy per candidate),
   `kpis`, `timestep`, and `format_recommendation` (native action → the dict
   InteractiveAI renders).
2. Write at least one `Agent` for it, as above.
3. Subclass `a3s_core.EnvironmentUseCase`: give it a `name` and return the two
   from `build_environment()` / `build_agent()`. Override `validate_envelope` to
   reject payloads you can't read. `integrations/powergrid/use_case.py` and
   `integrations/railway/use_case.py` are whole examples.
4. Load it via `A3S_USE_CASES`, e.g.
   `integrations.powergrid:PowerGridUseCase,integrations.myenv:MyEnvUseCase`.
   `local_setup.sh` sets it from `--use-case`, so add yours to the `case` there.

Callers pick the environment with `?use_case=<name>`; without it they get
`A3S_DEFAULT_USE_CASE` (or the first one loaded).

On the InteractiveAI side the environment needs its own use case (context,
event and recommendation managers, registered in
`resources/cabUsecases*/`). Its recommendation manager should POST to the A3S
URL with `?use_case=<name>` — the PowerGrid one in
`backend/recommendation-service/resources/PowerGrid/manager.py` does the same
call without the parameter. See InteractiveAI's own README for the rest.

More detail in [`docs/architecture.md`](docs/architecture.md#adding-an-environment).

## Tests

They need the Grid2Op stack, so run them inside the container:

```bash
docker exec caba3s-local python -m pytest tests -q
```

`tests/test_railway.py` needs the `railway` extra instead and is skipped without it:

```bash
.venv/bin/python -m pytest tests/test_railway.py -q
```

## Layout

| Path | Role |
| --- | --- |
| `a3s_core/` | Environment-agnostic core: contract, envelope, rollout, use-case registry |
| `integrations/powergrid/` | Grid2Op integration: environment, agents, formatting, KPIs |
| `integrations/railway/` | Flatland integration: environment, agent, training |
| `api/` | HTTP layer: schemas, use-case resolution |
| `resources/PowerGrid/` | Grid2Op env + chronics, agent assets — not committed, see [Run it](#run-it) |
| `resources/Railway/` | Starter kit and trained model — not committed, see [Railway](#railway) |
| `docs/` | Architecture |
| `docker/check_agents.sh` | Is an agent's `resources/PowerGrid/` layout complete? |


---

# Contacts

🌐 Website: [enlite.ai](https://www.enlite.ai/)
🔗 LinkedIn: [link](https://www.linkedin.com/company/enliteai)

---

# Acknowledgements

This work is partially supported by the **AI4REALNET** project, which has received funding from the European Union’s Horizon Europe Research and Innovation Programme under Grant Agreement No. **101119527**.
Views and opinions expressed are those of the author(s) only and do not necessarily reflect those of the European Union. Neither the European Union nor the granting authority can be held responsible for them.

# Shared GPU Job Broker

A Python 3.10+ simulated job broker using only the standard library. It does not run real workloads or contact a cloud provider.

## Run locally

```sh
python broker.py
python replay.py
python -m unittest -v
```

The HTTP API listens on port 8000. For example:

```sh
curl -X POST http://localhost:8000/jobs -H "Content-Type: application/json" -d '{"team":"vision","gpus":2,"estimated_minutes":30,"priority":"normal","key":"vision-001"}'
```

## HTTP API

- `POST /jobs`: submit `{team,gpus,estimated_minutes,priority,key}`. The `key` is optional and idempotent. Optional `actual_minutes` and `outcome` are for simulation/replay.
- `GET /jobs` and `GET /jobs/{id}`: list or get a job.
- `POST /jobs/{id}/cancel`: cancel queued or running jobs.
- `GET /queue`, `GET /nodes`: inspect queued jobs and live nodes.
- `GET /cost?start=0&end=100`: team cost and GPU-hours for a simulated-minute window. Omit `end` for current time.
- `POST /tick` with `{"minutes":10}`: advance the simulated clock without sleeping.
- `GET /health`: basic process health check.

## Scheduling and accounting choices

- Fair mode takes one job per team per round, rotating the team order; priority then FIFO choose within each team's turn. High priority does not preempt running work. `replay.py` compares this with global priority-first scheduling.
- A node is dedicated to one team, so another team's data never shares the machine. Jobs from that team can share free GPUs. Idle node cost is assigned to the team that caused the node to be launched. The cost report also shows the idle share separately.
- The fake provider has a reproducible capacity cooldown and a 1-in-33 never-ready launch (about 3%). Failed nodes are released after the simulated 15-minute startup timeout. Jobs stay queued and retry. At most 10 booting/ready nodes exist at once.
- Nodes take 4–8 simulated minutes to boot. `IDLE_MINUTES` controls reaping (default 10); reaping happens only after the threshold is exceeded. Rates and the 10-minute minimum bill are applied, and minimum-charge uplift is prorated across cost-report windows.
- Simulated time has one-minute resolution. Costs are prorated at that resolution, which is enough for the minute-based synthetic trace but is not a second-accurate cloud billing emulator.

## Trace data handling and replay

The supplied CSV is not chronological, has one 3-GPU request, and one 16-GPU request. Replay sorts by UTC timestamp, rounds 3 GPUs up to the next supported node size (4 GPUs), and treats 16 GPUs as an invalid submission that fails immediately with zero wait and cost. Failed and cancelled valid rows still occupy the requested resources for `actual_minutes`, as the exercise clarifies. The report prints per-team p50/p95 queue wait, total node cost, and both scheduling policies.

## Persistence and delivery

SQLite stores the full simulator state, including time, jobs, idempotency keys, provider nodes, and billing history. Set `BROKER_DB` to choose the database path and `PORT` to change the API port. `Dockerfile` packages the service and keeps its database under `/data`; mount that volume persistently. The GitHub Actions workflow compiles the Python files, runs unit tests, and replays the trace.

No credentials or external dependencies are needed. Interruptible nodes are optional in the exercise and are not implemented. Production authentication, backups, metrics/alerts, and second-level simulation are also outside this small take-home implementation.

## Exercise disclosure

AI tool: OpenAI ChatGPT assisted with implementation review, test-case design, debugging, and documentation. Before submitting, record your actual local start time, finish time, and total work hours (including AI time) here; those cannot be truthfully inferred from the code:

- Started (local time): `fill in`
- Finished (local time): `fill in`
- Total hours: `fill in`

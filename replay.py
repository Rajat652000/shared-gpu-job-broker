"""Replay 01a_trace.csv: python replay.py [optional-csv-path]."""
import csv
import math
import sys
from datetime import datetime

from broker import Broker


def percentile(values, p):
    if not values:
        return 0
    # Nearest-rank percentile avoids interpolating between integer-minute waits.
    values = sorted(values)
    return values[max(0, math.ceil(p * len(values)) - 1)]


def run(path, policy):
    broker = Broker(policy=policy)
    with open(path, newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise ValueError("trace has no rows")
    required = {"submitted_at", "team", "gpus", "estimated_minutes", "actual_minutes", "priority", "outcome"}
    if not required.issubset(rows[0]):
        raise ValueError("trace is missing required columns")
    # Source intentionally isn't ordered by timestamp; normalize before replay.
    rows = sorted(enumerate(rows), key=lambda pair: (datetime.fromisoformat(pair[1]["submitted_at"].replace("Z", "+00:00")), pair[0]))
    rows = [row for _, row in rows]
    origin = datetime.fromisoformat(rows[0]["submitted_at"].replace("Z", "+00:00"))
    metrics = {team: [] for team in sorted({r["team"] for r in rows})}
    invalid = 0
    normalized = 0
    for index, row in enumerate(rows):
        submitted = datetime.fromisoformat(row["submitted_at"].replace("Z", "+00:00"))
        if submitted.tzinfo is None:
            raise ValueError(f"row {index + 2}: timestamp must include a timezone")
        minute = int((submitted - origin).total_seconds() // 60)
        if minute < broker.state["now"]:
            raise ValueError(f"row {index + 2}: trace is not chronological")
        broker.advance(minute - broker.state["now"])
        gpus = int(row["gpus"])
        # Deliberately imperfect data: ceil 3 GPUs to the supported 4-GPU node;
        # reject 16-GPU request as an immediate failed submission (zero wait/cost).
        if gpus == 3:
            gpus = 4
            normalized += 1
        if gpus > 8 or gpus not in (1, 2, 4, 8):
            invalid += 1
            metrics[row["team"]].append(0)
            continue
        job, _ = broker.submit({"key": f"trace-{index}", "team": row["team"], "gpus": gpus,
                                "estimated_minutes": int(row["estimated_minutes"]),
                                "actual_minutes": int(row["actual_minutes"]),
                                "priority": row["priority"], "outcome": row["outcome"]})
        # Wait is measured when it starts; terminal trace jobs still run their actual duration.
        metrics[row["team"]].append(job)
    broker.advance(max(int(r["actual_minutes"]) for r in rows) + 30)
    # Drain queued work and reap final idle nodes using the next known event.
    for _ in range(100000):
        pending = [j for j in broker.jobs() if j["status"] in ("queued", "running")]
        if not pending and not broker.nodes():
            break
        now = broker.state["now"]
        events = [j["ends"] for j in pending if j["status"] == "running"]
        events += [n["ready_at"] for n in broker.nodes() if n["status"] == "booting"]
        if broker.state["capacity_until"] > now:
            events.append(broker.state["capacity_until"])
        for n in broker.nodes():
            if n["status"] == "ready" and not broker._active_jobs(n):
                events.append(n["last_busy"] + broker.idle_minutes + 1)
        if not events:
            raise RuntimeError("trace replay stalled with pending jobs")
        broker.advance(max(1, min(events) - now))
    else:
        raise RuntimeError("trace replay exceeded safety limit")
    waits = {}
    for team, items in metrics.items():
        values = [item if isinstance(item, int) else
                  (item["started"] - item["submitted"] if item["started"] is not None else broker.state["now"] - item["submitted"])
                  for item in items]
        waits[team] = {"jobs": len(values), "p50_minutes": percentile(values, .50),
                       "p95_minutes": percentile(values, .95)}
    return {"policy": policy, "wait": waits, "cost": broker.cost_report(),
            "invalid_rows": invalid, "normalized_rows": normalized}


if __name__ == "__main__":
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "01a_trace.csv"
    results = {selected: run(csv_path, selected) for selected in ("fair", "priority")}
    for selected, result in results.items():
        print(f"\nPolicy: {selected} (3-GPU rows rounded up: {result['normalized_rows']}; invalid submissions failed immediately: {result['invalid_rows']})")
        for team, values in result["wait"].items():
            print(f"{team:10} n={values['jobs']:3} p50={values['p50_minutes']:4}m p95={values['p95_minutes']:4}m")
        print(f"Total node cost: ${result['cost']['total_cost']:.2f}")
    fair_cost = results["fair"]["cost"]["total_cost"]
    priority_cost = results["priority"]["cost"]["total_cost"]
    print(f"\nComparison: fair rotation costs ${fair_cost:.2f}; priority-first costs ${priority_cost:.2f}; "
          f"fair rotation is ${priority_cost - fair_cost:.2f} cheaper for this trace.")

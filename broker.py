"""Persistent simulated GPU job broker. Python 3.10+, standard library only."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

NODE_TYPES = {"gpu-s": (1, 1.00), "gpu-m": (4, 4.50), "gpu-l": (8, 8.50)}
# A 2-GPU job needs the smallest node that can hold it: gpu-m has 4 GPUs.
NODE_FOR = {1: "gpu-s", 2: "gpu-m", 4: "gpu-m", 8: "gpu-l"}
PRIORITY = {"high": 0, "normal": 1, "low": 2}
TERMINAL = {"succeeded", "failed", "cancelled"}


def initial_state():
    # One serialized snapshot keeps jobs, clock, idempotency, and provider billing in sync on restart.
    return {"now": 0, "jobs": [], "nodes": [], "keys": {}, "launches": 0,
            "capacity_until": 0, "capacity_failures": 0, "last_team": ""}


class Broker:
    """Minute-resolution simulator; state is stored atomically as one SQLite record."""

    def __init__(self, db_path=":memory:", idle_minutes=10, policy="fair", seed=1):
        if idle_minutes < 0:
            raise ValueError("idle_minutes cannot be negative")
        if policy not in ("fair", "priority"):
            raise ValueError("policy must be 'fair' or 'priority'")
        self.idle_minutes, self.policy, self.seed = idle_minutes, policy, seed
        self.lock = threading.RLock()
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY CHECK(id=1), data TEXT NOT NULL)")
        self.db.execute("INSERT OR IGNORE INTO state VALUES (1, ?)", (json.dumps(initial_state()),))
        self.db.commit()
        self.state = json.loads(self.db.execute("SELECT data FROM state WHERE id=1").fetchone()[0])

    def save(self):
        with self.db:
            self.db.execute("UPDATE state SET data=? WHERE id=1", (json.dumps(self.state),))

    def _node(self, node_id):
        return next((n for n in self.state["nodes"] if n["id"] == node_id), None)

    def _job(self, job_id):
        return next((j for j in self.state["jobs"] if j["id"] == job_id), None)

    def _active_jobs(self, node):
        return [j for j in self.state["jobs"] if j.get("node_id") == node["id"] and j["status"] in ("queued", "running")]

    def launch_node(self, team, kind):
        """Fake provider. Capacity errors burst; every 33rd accepted launch never boots."""
        s = self.state
        if sum(n["status"] in ("booting", "ready") for n in s["nodes"]) >= 10:
            return None
        if s["now"] < s["capacity_until"]:
            return None
        s["launches"] += 1
        if s["launches"] % 19 == 0:
            # A timed cooldown models bursty capacity loss without retrying on every tick.
            s["capacity_failures"] += 1
            s["capacity_until"] = s["now"] + min(16, 2 ** min(s["capacity_failures"], 4))
            return None
        failed = s["launches"] % 33 == 0
        # One in 33 accepted launches fails after 15 minutes (about the requested 3%).
        delay = 15 if failed else 4 + ((s["launches"] + self.seed) % 5)
        node = {"id": str(uuid.uuid4()), "team": team, "type": kind,
                "gpus": NODE_TYPES[kind][0], "started": s["now"],
                "ready_at": s["now"] + delay, "status": "booting",
                "boot_failed": failed, "stopped": None, "last_busy": s["now"]}
        s["nodes"].append(node)
        return node

    def terminate_node(self, node):
        if node["status"] in ("booting", "ready"):
            node["status"], node["stopped"] = "terminated", self.state["now"]

    def submit(self, data):
        with self.lock:
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            key = data.get("key")
            if key is not None and (not isinstance(key, str) or not key.strip()):
                raise ValueError("key must be a non-empty string")
            # Idempotency wins over payload validation: a retry returns its original job.
            if key in self.state["keys"]:
                return self._job(self.state["keys"][key]), True
            team = data.get("team")
            if not isinstance(team, str) or not team.strip():
                raise ValueError("team is required")
            try:
                gpus = data["gpus"]
                estimate = data.get("estimated_minutes", 60)
                actual = data.get("actual_minutes", estimate)
                if any(isinstance(v, bool) or not isinstance(v, int) for v in (gpus, estimate, actual)):
                    raise ValueError
            except (KeyError, TypeError, ValueError):
                raise ValueError("gpus and integer estimated_minutes are required")
            if gpus not in (1, 2, 4, 8):
                raise ValueError("gpus must be 1, 2, 4, or 8")
            if estimate <= 0 or actual < 0:
                raise ValueError("estimated_minutes must be positive; actual_minutes cannot be negative")
            priority, outcome = data.get("priority", "normal"), data.get("outcome", "succeeded")
            if priority not in PRIORITY or outcome not in TERMINAL:
                raise ValueError("invalid priority or outcome")
            job = {"id": str(uuid.uuid4()), "team": team.strip(), "gpus": gpus,
                   "sequence": len(self.state["jobs"]),
                   "estimate": estimate, "actual": actual, "priority": priority,
                   "outcome": outcome, "submitted": self.state["now"],
                   "status": "queued", "node_id": None, "started": None, "finished": None}
            self.state["jobs"].append(job)
            if key is not None:
                self.state["keys"][key] = job["id"]
            self.schedule()
            self.save()
            return job, False

    def _queue_order(self):
        queued = [j for j in self.state["jobs"] if j["status"] == "queued" and not j["node_id"]]
        if self.policy == "priority":
            # Comparison policy: global priority order, without team rotation.
            return sorted(queued, key=lambda j: (PRIORITY[j["priority"]], j["submitted"], j.get("sequence", j["id"])))
        # Round-robin across teams; priority/FIFO within each team's queue.
        # Sequence gives stable ordering when several jobs arrive in the same minute.
        groups = {}
        for job in queued:
            groups.setdefault(job["team"], []).append(job)
        for group in groups.values():
            group.sort(key=lambda j: (PRIORITY[j["priority"]], j["submitted"], j.get("sequence", j["id"])))
        teams = sorted(groups)
        last = self.state["last_team"]
        teams = [t for t in teams if t > last] + [t for t in teams if t <= last]
        ordered = []
        for depth in range(max(map(len, groups.values()), default=0)):
            ordered.extend(groups[t][depth] for t in teams if depth < len(groups[t]))
        return ordered

    def schedule(self):
        for job in self._queue_order():
            # Nodes belong to one team for data isolation; queued jobs reserve GPUs on booting nodes.
            options = [n for n in self.state["nodes"] if n["status"] in ("booting", "ready")
                       and n["team"] == job["team"]
                       and n["gpus"] - sum(j["gpus"] for j in self._active_jobs(n)) >= job["gpus"]]
            node = min(options, key=lambda n: (n["gpus"], n["started"])) if options else None
            if node is None:
                node = self.launch_node(job["team"], NODE_FOR[job["gpus"]])
                if node is None:
                    continue
            job["node_id"] = node["id"]
            self.state["last_team"] = job["team"]
            if node["status"] == "ready":
                self._start(job, node)

    def _start(self, job, node):
        # Estimates guide callers; replay's actual duration controls simulated completion.
        job.update(status="running", started=self.state["now"],
                   ends=self.state["now"] + job["actual"])

    def cancel(self, job_id):
        with self.lock:
            job = self._job(job_id)
            if not job:
                return None, "missing"
            if job["status"] not in ("queued", "running"):
                return job, "terminal"
            job.update(status="cancelled", finished=self.state["now"])
            self._release_idle([job.get("node_id")])
            self.schedule()
            self.save()
            return job, None

    def _release_idle(self, node_ids):
        for node_id in filter(None, node_ids):
            node = self._node(node_id)
            if node and node["status"] == "ready" and not self._active_jobs(node):
                node["last_busy"] = self.state["now"]

    def advance(self, minutes):
        with self.lock:
            if isinstance(minutes, bool) or not isinstance(minutes, int) or minutes < 0:
                raise ValueError("minutes must be a non-negative integer")
            for _ in range(minutes):
                self.state["now"] += 1
                now = self.state["now"]
                # Only reschedule on an event (boot, completion, reaping, or capacity retry).
                should_schedule = now == self.state["capacity_until"]
                for node in self.state["nodes"]:
                    if node["status"] == "booting" and now >= node["ready_at"]:
                        should_schedule = True
                        if node["boot_failed"]:
                            node["status"], node["stopped"] = "failed", now
                            # Failed launches release their queued jobs to be placed elsewhere.
                            for job in self._active_jobs(node):
                                job["node_id"] = None
                        else:
                            node["status"] = "ready"
                            waiting = self._active_jobs(node)
                            for job in waiting:
                                self._start(job, node)
                            if not waiting:
                                node["last_busy"] = now
                released = []
                for job in self.state["jobs"]:
                    if job["status"] == "running" and job["ends"] <= now:
                        released.append(job.get("node_id"))
                        # Keep node_id after completion so reports can attribute its compute cost.
                        job.update(status=job["outcome"], finished=job["ends"])
                        should_schedule = True
                self._release_idle(released)
                for node in self.state["nodes"]:
                    # The requirement says "more than N", so a node survives at exactly N idle minutes.
                    if node["status"] == "ready" and not self._active_jobs(node) and now - node["last_busy"] > self.idle_minutes:
                        self.terminate_node(node)
                        should_schedule = True
                if should_schedule:
                    self.schedule()
            self.save()

    def jobs(self):
        return self.state["jobs"]

    def nodes(self, alive_only=True):
        return [n for n in self.state["nodes"] if not alive_only or n["status"] in ("booting", "ready")]

    def cost_report(self, start=0, end=None):
        """Team allocation: node rental to its dedicated team, usage GPU-hours to job team."""
        end = self.state["now"] if end is None else min(int(end), self.state["now"])
        start = max(0, int(start))
        if start > end:
            raise ValueError("start must not be after end")
        by_team = {}
        for node in self.state["nodes"]:
            actual_end = node["stopped"] if node["stopped"] is not None else self.state["now"]
            overlap = max(0, min(end, actual_end) - max(start, node["started"]))
            if not overlap:
                continue
            capacity, price = NODE_TYPES[node["type"]]
            # A node's minimum bill is applied once over its full lifetime, to its owner.
            actual_lifetime = max(0, actual_end - node["started"])
            lifetime = max(10, actual_lifetime)
            # Spread any minimum-billing uplift proportionally over the rented interval,
            # so adjacent time-window reports add up to the lifetime bill.
            billable_overlap = overlap * lifetime / max(1, actual_lifetime)
            row = by_team.setdefault(node["team"], {"gpu_hours": 0.0, "cost": 0.0, "idle_cost": 0.0})
            row["cost"] += billable_overlap * price / 60
        for job in self.state["jobs"]:
            if job["started"] is None or job["finished"] is None:
                continue
            used = max(0, min(end, job["finished"]) - max(start, job["started"]))
            if used:
                row = by_team.setdefault(job["team"], {"gpu_hours": 0.0, "cost": 0.0, "idle_cost": 0.0})
                row["gpu_hours"] += job["gpus"] * used / 60
                node = self._node(job.get("node_id"))
                if node:
                    cap, price = NODE_TYPES[node["type"]]
                    # Charge active GPU share proportionally; the remainder is idle cost for that team.
                    row["idle_cost"] -= price * (job["gpus"] * used / cap) / 60
        # Idle cost is the node rental left after allocating proportional active GPU cost.
        for team, row in by_team.items():
            row["gpu_hours"] = round(row["gpu_hours"], 4)
            row["cost"] = round(row["cost"], 4)
            row["idle_cost"] = round(max(0, row["cost"] + row["idle_cost"]), 4)
        return {"start_minute": start, "end_minute": end, "teams": by_team,
                "total_cost": round(sum(v["cost"] for v in by_team.values()), 4)}


class Handler(BaseHTTPRequestHandler):
    broker = None

    def _send(self, code, body):
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _body(self):
        size = int(self.headers.get("Content-Length", "0"))
        if size > 1_000_000:
            raise ValueError("request body too large")
        body = json.loads(self.rfile.read(size) or b"{}")
        if not isinstance(body, dict):
            raise ValueError("JSON body must be an object")
        return body

    def do_GET(self):
        parsed = urlparse(self.path)
        parts = parsed.path.strip("/").split("/")
        b = self.broker
        if parts == ["jobs"]:
            self._send(200, b.jobs())
        elif len(parts) == 2 and parts[0] == "jobs":
            job = b._job(parts[1]); self._send(200 if job else 404, job or {"error": "job not found"})
        elif parts == ["queue"]:
            self._send(200, [j for j in b.jobs() if j["status"] == "queued"])
        elif parts == ["nodes"]:
            self._send(200, b.nodes())
        elif parts == ["cost"]:
            q = parse_qs(parsed.query)
            try:
                report = b.cost_report(int(q.get("start", [0])[0]), int(q["end"][0]) if "end" in q else None)
                self._send(200, report)
            except ValueError as exc:
                self._send(400, {"error": str(exc)})
        elif parts == ["health"]:
            self._send(200, {"status": "ok", "time_minute": b.state["now"]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        parts = urlparse(self.path).path.strip("/").split("/")
        b = self.broker
        try:
            data = self._body()
            if parts == ["jobs"]:
                job, duplicate = b.submit(data)
                self._send(200 if duplicate else 201, job)
            elif parts == ["tick"]:
                b.advance(data.get("minutes", 1)); self._send(200, {"time_minute": b.state["now"]})
            elif len(parts) == 3 and parts[0] == "jobs" and parts[2] == "cancel":
                job, error = b.cancel(parts[1])
                self._send(404 if error == "missing" else 409 if error else 200, job or {"error": "job not found"})
            else:
                self._send(404, {"error": "not found"})
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._send(400, {"error": str(exc)})

    def log_message(self, *_):
        pass


def serve():
    broker = Broker(os.getenv("BROKER_DB", "broker.db"), int(os.getenv("IDLE_MINUTES", "10")))
    Handler.broker = broker
    port = int(os.getenv("PORT", "8000"))
    print(f"Job Broker listening on 0.0.0.0:{port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    serve()

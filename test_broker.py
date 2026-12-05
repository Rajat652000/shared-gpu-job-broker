import json
import os
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen

from broker import Broker, Handler


def payload(team="alpha", gpus=1, **extra):
    return {"team": team, "gpus": gpus, "estimated_minutes": 20, **extra}


class BrokerTests(unittest.TestCase):
    def setUp(self):
        self.b = Broker(idle_minutes=2)

    def test_submit_idempotency_and_validation(self):
        first, duplicate = self.b.submit(payload(key="once"))
        again, was_duplicate = self.b.submit(payload(team="different", key="once"))
        self.assertFalse(duplicate)
        self.assertTrue(was_duplicate)
        self.assertEqual(first["id"], again["id"])
        self.assertEqual(1, len(self.b.jobs()))
        for bad in (0, 3, 9, 16):
            with self.assertRaises(ValueError):
                self.b.submit(payload(gpus=bad))

    def test_boot_and_job_completion(self):
        job, _ = self.b.submit(payload(actual_minutes=3))
        node = self.b.nodes()[0]
        self.assertEqual("gpu-s", node["type"])
        self.b.advance(node["ready_at"])
        self.assertEqual("running", job["status"])
        self.b.advance(3)
        self.assertEqual("succeeded", job["status"])

    def test_dedicated_team_nodes(self):
        self.b.submit(payload(team="one", gpus=1))
        self.b.submit(payload(team="two", gpus=1))
        self.assertEqual({"one", "two"}, {n["team"] for n in self.b.nodes()})

    def test_same_team_shares_node_but_other_team_does_not(self):
        self.b.submit(payload(team="one", gpus=2))
        self.b.submit(payload(team="one", gpus=2))
        self.b.submit(payload(team="two", gpus=1))
        by_team = {}
        for node in self.b.nodes():
            by_team.setdefault(node["team"], []).append(node)
        self.assertEqual(1, len(by_team["one"]))
        self.assertEqual(1, len(by_team["two"]))
        self.assertEqual("gpu-m", by_team["one"][0]["type"])

    def test_ten_node_limit_leaves_overflow_queued(self):
        for i in range(11):
            self.b.submit(payload(team=f"team-{i}", gpus=8))
        self.assertEqual(10, len(self.b.nodes()))
        self.assertEqual(1, len([j for j in self.b.jobs() if j["status"] == "queued" and j["node_id"] is None]))

    def test_fair_queue_rotates_teams_and_priority_within_team(self):
        self.b.state["jobs"] = [
            {"id":"a1", "team":"a", "priority":"low", "submitted":0, "status":"queued", "node_id":None},
            {"id":"a2", "team":"a", "priority":"high", "submitted":1, "status":"queued", "node_id":None},
            {"id":"b1", "team":"b", "priority":"normal", "submitted":2, "status":"queued", "node_id":None},
            {"id":"c1", "team":"c", "priority":"normal", "submitted":3, "status":"queued", "node_id":None},
        ]
        self.b.state["last_team"] = "a"
        self.assertEqual(["b1", "c1", "a2", "a1"], [j["id"] for j in self.b._queue_order()])

    def test_cancel_queued_and_running(self):
        queued, _ = self.b.submit(payload(team="first", gpus=8))
        self.b.submit(payload(team="first", gpus=8))
        self.assertEqual("queued", queued["status"])
        got, err = self.b.cancel(queued["id"])
        self.assertIsNone(err)
        self.assertEqual("cancelled", got["status"])
        running = self.b.jobs()[1]
        self.b.advance(8)
        self.assertEqual("running", running["status"])
        self.b.cancel(running["id"])
        self.assertEqual("cancelled", running["status"])

    def test_capacity_burst_retries_and_boot_failure_recovers(self):
        self.b.state["launches"] = 18
        job, _ = self.b.submit(payload())
        self.assertFalse(self.b.nodes())
        self.b.advance(2)
        self.assertTrue(self.b.nodes())
        self.assertEqual("queued", job["status"])
        self.b.advance(5)
        self.assertEqual("running", job["status"])
        # Force the next accepted node request to be the deterministic 3% boot failure.
        self.b2 = Broker()
        self.b2.state["launches"] = 32
        failed_job, _ = self.b2.submit(payload())
        first = self.b2.nodes()[0]
        self.assertTrue(first["boot_failed"])
        self.b2.advance(15)
        self.assertEqual("failed", first["status"])
        self.assertIsNotNone(failed_job["node_id"])
        self.assertGreaterEqual(len(self.b2.nodes()), 1)

    def test_idle_reaper_uses_strictly_more_than_threshold(self):
        job, _ = self.b.submit(payload(actual_minutes=1))
        node = self.b.nodes()[0]
        self.b.advance(node["ready_at"] + 1)
        self.assertEqual("succeeded", job["status"])
        self.b.advance(2)
        self.assertIn(node, self.b.nodes())
        self.b.advance(1)
        self.assertNotIn(node, self.b.nodes())
        self.assertEqual("terminated", node["status"])

    def test_cost_gpu_hours_idle_and_minimum(self):
        b = Broker(idle_minutes=0)
        job, _ = b.submit(payload(actual_minutes=2))
        node = b.nodes()[0]
        b.advance(node["ready_at"] + 2)
        b.advance(1)  # reap after more than zero idle minutes
        report = b.cost_report()
        self.assertAlmostEqual(2 / 60, report["teams"]["alpha"]["gpu_hours"], places=4)
        self.assertAlmostEqual(10 / 60, report["total_cost"], places=4)
        self.assertGreaterEqual(report["teams"]["alpha"]["idle_cost"], 0)
        first_half = b.cost_report(0, b.state["now"] // 2)
        second_half = b.cost_report(b.state["now"] // 2, b.state["now"])
        self.assertAlmostEqual(report["total_cost"], first_half["total_cost"] + second_half["total_cost"], places=3)

    def test_failed_job_finishes_on_simulated_clock(self):
        job, _ = self.b.submit(payload(actual_minutes=1, outcome="failed"))
        self.b.advance(self.b.nodes()[0]["ready_at"] + 1)
        self.assertEqual("failed", job["status"])
        _, err = self.b.cancel(job["id"])
        self.assertEqual("terminal", err)

    def test_restart_keeps_nodes_jobs_and_clock(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "state.db")
            first = Broker(path)
            job, _ = first.submit(payload(key="persist"))
            first.advance(2)
            first.db.close()
            restarted = Broker(path)
            self.assertEqual(2, restarted.state["now"])
            self.assertEqual(job["id"], restarted.jobs()[0]["id"])
            self.assertEqual("booting", restarted.nodes()[0]["status"])
            restarted.db.close()

    def test_http_endpoints_and_bad_input(self):
        Handler.broker = self.b
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            request = Request(base + "/jobs", data=json.dumps(payload(key="http")).encode(),
                              headers={"Content-Type": "application/json"}, method="POST")
            with urlopen(request) as response:
                created = json.load(response)
                self.assertEqual(201, response.status)
            with urlopen(base + "/jobs/" + created["id"]) as response:
                self.assertEqual(created["id"], json.load(response)["id"])
            bad = Request(base + "/jobs", data=b'{"team":"a","gpus":3}', method="POST")
            with self.assertRaises(Exception) as caught:
                urlopen(bad)
            self.assertEqual(400, caught.exception.code)
            with urlopen(base + "/health") as response:
                self.assertEqual("ok", json.load(response)["status"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()

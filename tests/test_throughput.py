"""Tests for cluster.throughput (per-model token throughput sampler).

Every source is faked: HTTP answers, the /proc runner list and both clocks
are injected, so no network, process table or live model is touched.  The
slot and metric sequences follow what the real Ollama runners and the
TensorFold engine reported during probe requests.
"""

import os
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cluster.throughput import (ThroughputSampler, build_sampler,
                                find_llama_runners, parse_prometheus)

BLOB_Q = "/usr/share/ollama/.ollama/models/blobs/sha256-qwen"
BLOB_G = "/usr/share/ollama/.ollama/models/blobs/sha256-gemma"
MODELS = {"qwen": "qwen3.8-orca:q8-qwen38", "gemma": "gemma4-31b-heretic:q8"}


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


class FakeHttp:
    """Answers the few read-only endpoints the sampler uses."""

    def __init__(self):
        self.show = {MODELS["qwen"]: "FROM %s\nPARAMETER x 1\n" % BLOB_Q,
                     MODELS["gemma"]: "FROM %s\nFROM /blobs/projector\n" % BLOB_G}
        self.slots = {}
        self.metrics = None
        self.health = None
        self.calls = []

    def json(self, url, body=None):
        self.calls.append(url)
        if url.endswith("/api/show"):
            modelfile = self.show.get(body["model"])
            if modelfile is None:
                raise OSError("model not found")
            return {"modelfile": modelfile}
        if url.endswith("/slots"):
            port = int(url.rsplit(":", 1)[1].split("/")[0])
            value = self.slots.get(port)
            if value is None or isinstance(value, Exception):
                raise value or OSError("connection refused")
            return value
        if url.endswith("/health"):
            if self.health is None:
                raise OSError("connection refused")
            return self.health
        raise AssertionError("unexpected URL %s" % url)

    def text(self, url, body=None):
        self.calls.append(url)
        if url.endswith("/metrics"):
            if self.metrics is None or isinstance(self.metrics, Exception):
                raise self.metrics or OSError("connection refused")
            return self.metrics
        raise AssertionError("unexpected URL %s" % url)


def slot(task, busy, pre=0, dec=0, sid=0):
    return {"id": sid, "id_task": task, "is_processing": busy,
            "n_ctx": 131072, "n_prompt_tokens_processed": pre,
            "next_token": [{"has_next_token": busy, "n_decoded": dec}]}


def tf_metrics(total, running, busy_s, requests):
    return ("# HELP tensorfold:generation_tokens_total tokens\n"
            "tensorfold:generation_tokens_total %s\n"
            "tensorfold:generation_tokens_running %s\n"
            "tensorfold:prefill_busy_seconds_total %s\n"
            "tensorfold:requests_running %s\n"
            'tensorfold:requests_waiting_by_reason{reason="kv"} 0\n'
            % (total, running, busy_s, requests))


class SamplerCase(unittest.TestCase):
    def make(self, runners=None, pool=True, ollama=True):
        self.clock = Clock(0.0)
        self.http = FakeHttp()
        self.runners = [(BLOB_Q, 5001), (BLOB_G, 5002)] if runners is None \
            else runners
        return ThroughputSampler(
            ollama_url="http://127.0.0.1:11434" if ollama else None,
            ollama_models=MODELS,
            pool_url="http://192.168.0.2:8888" if pool else None,
            http=self.http, runner_finder=lambda: list(self.runners),
            clock=self.clock, wall=lambda: 1_700_000_000.0 + self.clock.t)

    def at(self, sampler, t):
        self.clock.t = t
        sampler.tick()


class TestOllamaAccounting(SamplerCase):
    def test_prefill_steps_and_decode_rate(self):
        s = self.make(pool=False)
        seq = [
            (0, slot(7, False)),                 # idle: baseline only
            (1, slot(8, True)),                  # new task, started ~0.5 s
            (2, slot(8, True, pre=2048)),        # first batch: 2048 / 1.5 s
            (3, slot(8, True, pre=2048)),
            (4, slot(8, True, pre=4096)),        # 2048 / 2 s
            (5, slot(8, True, pre=4100, dec=5)),  # tail 4 / 1 s; decode baseline
            (6, slot(8, True, pre=4100, dec=20)),
            (7, slot(8, True, pre=4100, dec=35)),
            (8, slot(8, False)),                 # released: counters reset to 0
        ]
        for t, state in seq:
            self.http.slots[5001] = [state]
            self.http.slots[5002] = [slot(1, False)]
            self.at(s, t)
        w = s.window()
        q = w["models"]["qwen"]
        self.assertAlmostEqual(q["prefill_tps"], round(4100 / 4.5, 1))
        self.assertEqual(q["decode_tps"], 15.0)
        self.assertEqual(q["tokens_out"], 35)
        self.assertEqual(q["state"], "idle")
        self.assertTrue(q["active"])
        g = w["models"]["gemma"]
        self.assertIsNone(g["decode_tps"])
        self.assertIsNone(g["prefill_tps"])
        self.assertEqual(g["tokens_out"], 0)
        self.assertFalse(g["active"])
        self.assertEqual(w["seconds"], 8.0)

        # next window: idle, but the last measured speeds are kept
        self.at(s, 9)
        self.at(s, 10)
        w2 = s.window()["models"]["qwen"]
        self.assertIsNone(w2["decode_tps"])
        self.assertEqual(w2["tokens_out"], 0)
        self.assertEqual(w2["last_decode_tps"], 15.0)
        self.assertEqual(w2["last_decode_ts"], 1_700_000_008.0)
        self.assertAlmostEqual(w2["last_prefill_tps"], round(4100 / 4.5, 1))

    def test_first_sight_mid_request_is_only_a_baseline(self):
        s = self.make(pool=False)
        self.http.slots[5002] = [slot(1, False)]
        self.http.slots[5001] = [slot(3, True, pre=90000, dec=500)]
        self.at(s, 0)
        self.http.slots[5001] = [slot(3, True, pre=90000, dec=520)]
        self.at(s, 1)
        q = s.window()["models"]["qwen"]
        self.assertEqual(q["decode_tps"], 20.0)      # no 500-token spike
        self.assertEqual(q["tokens_out"], 20)
        self.assertIsNone(q["prefill_tps"])

    def test_back_to_back_requests_switch_tasks(self):
        s = self.make(pool=False)
        self.http.slots[5002] = [slot(1, False)]
        for t, state in [(0, slot(4, True, pre=100, dec=10)),
                         (1, slot(4, True, pre=100, dec=30)),
                         (2, slot(5, True, pre=600, dec=0)),   # next request
                         (3, slot(5, True, pre=600, dec=8)),
                         (4, slot(5, True, pre=600, dec=28))]:
            self.http.slots[5001] = [state]
            self.at(s, t)
        q = s.window()["models"]["qwen"]
        # task 4: 20 tokens / 1 s; task 5: 20 tokens / 1 s (first 8 = baseline)
        self.assertEqual(q["decode_tps"], 20.0)
        self.assertEqual(q["tokens_out"], 48)
        self.assertEqual(q["prefill_tps"], round(600 / 0.5, 1))

    def test_prompt_counter_moving_during_decode_is_not_prefill(self):
        s = self.make(pool=False)
        self.http.slots[5002] = [slot(1, False)]
        for t, state in [(0, slot(6, True, pre=3000, dec=40)),   # baseline
                         (1, slot(6, True, pre=3000, dec=45)),
                         (20, slot(6, True, pre=3004, dec=140))]:
            self.http.slots[5001] = [state]
            self.at(s, t)
        q = s.window()["models"]["qwen"]
        self.assertIsNone(q["prefill_tps"])        # not 4 tokens / 20 s
        self.assertIsNone(q["last_prefill_tps"])
        self.assertEqual(q["decode_tps"], 5.0)     # 100 tokens / 20 s

    def test_a_prompt_tail_alone_reports_no_prefill_rate(self):
        s = self.make(pool=False)
        self.http.slots[5002] = [slot(1, False)]
        self.http.slots[5001] = [slot(9, True, pre=4096, dec=0)]
        self.at(s, 0)
        s.window()                                  # window ends mid-prompt
        self.http.slots[5001] = [slot(9, True, pre=4100, dec=0)]
        self.at(s, 3)
        self.assertIsNone(s.window()["models"]["qwen"]["prefill_tps"])

    def test_unloaded_unreachable_and_unknown_runners(self):
        s = self.make(runners=[(BLOB_Q, 5001), ("/blobs/other", 5009)],
                      pool=False)
        self.http.slots[5001] = OSError("refused")
        self.at(s, 0)
        w = s.window()["models"]
        self.assertEqual(w["qwen"]["state"], "unreachable")
        self.assertEqual(w["gemma"]["state"], "unloaded")
        self.assertNotIn("http://127.0.0.1:5009/slots", self.http.calls)

    def test_projector_line_does_not_replace_the_model_blob(self):
        s = self.make(runners=[(BLOB_G, 5002)], pool=False)
        self.http.slots[5002] = [slot(2, True)]
        self.at(s, 0)
        self.assertEqual(s.window()["models"]["gemma"]["state"], "busy")

    def test_rescan_finds_a_model_loaded_later(self):
        s = self.make(runners=[], pool=False)
        self.at(s, 0)
        self.assertEqual(s.window()["models"]["qwen"]["state"], "unloaded")
        self.runners.append((BLOB_Q, 5001))
        self.http.slots[5001] = [slot(1, False)]
        self.at(s, 5)                       # before the rescan interval
        self.assertEqual(s.window()["models"]["qwen"]["state"], "unloaded")
        self.at(s, 11)
        self.assertEqual(s.window()["models"]["qwen"]["state"], "idle")


class TestPoolAccounting(SamplerCase):
    def test_live_decode_and_prefill_from_health(self):
        s = self.make(ollama=False)
        self.http.health = {"live": {"prefill_tokens_per_second": 1500.0}}
        for t, metrics in [(0, tf_metrics(100, 0, 10.0, 0)),
                           (1, tf_metrics(100, 0, 10.0, 1)),   # prefilling
                           (2, tf_metrics(100, 0, 12.0, 1)),   # prefill ended
                           (3, tf_metrics(100, 18, 12.0, 1)),  # decode started
                           (4, tf_metrics(100, 58, 12.0, 1)),
                           (5, tf_metrics(160, 0, 12.0, 0))]:  # request done
            self.http.metrics = metrics
            self.at(s, t)
        glm = s.window()["models"]["glm"]
        self.assertEqual(glm["prefill_tps"], 1500.0)
        self.assertEqual(glm["decode_tps"], 21.0)   # (40 + 2) tokens / 2 s
        self.assertEqual(glm["tokens_out"], 60)
        self.assertEqual(glm["state"], "idle")
        self.assertEqual(self.http.calls.count("http://192.168.0.2:8888/health"), 1)

    def test_engine_restart_rebases_instead_of_counting(self):
        s = self.make(ollama=False)
        self.http.metrics = tf_metrics(5000, 0, 90.0, 0)
        self.at(s, 0)
        self.http.metrics = tf_metrics(0, 0, 0.0, 0)
        self.at(s, 1)
        self.http.metrics = tf_metrics(0, 0, 0.0, 0)
        self.at(s, 2)
        glm = s.window()["models"]["glm"]
        self.assertEqual(glm["tokens_out"], 0)
        self.assertIsNone(glm["decode_tps"])
        self.assertIsNone(glm["prefill_tps"])

    def test_unreachable_pool(self):
        s = self.make(ollama=False)
        self.http.metrics = OSError("refused")
        self.at(s, 0)
        self.assertEqual(s.window()["models"]["glm"]["state"], "unreachable")


class TestHelpers(unittest.TestCase):
    def test_parse_prometheus_sums_labels_and_skips_comments(self):
        body = ("# TYPE a counter\na 3\nb{x=\"1\"} 2\nb{x=\"2\"} 5\n"
                "c NaN\nbad line\n")
        self.assertEqual(parse_prometheus(body), {"a": 3.0, "b": 7.0})

    def test_find_llama_runners_matches_the_executable_only(self):
        with tempfile.TemporaryDirectory() as root:
            def proc(pid, args):
                os.mkdir(os.path.join(root, pid))
                with open(os.path.join(root, pid, "cmdline"), "wb") as fh:
                    fh.write(b"\0".join(args) + b"\0")
            proc("101", [b"/usr/local/lib/ollama/llama-server", b"--model",
                         BLOB_Q.encode(), b"--port", b"36859", b"-c", b"131072"])
            proc("102", [b"/usr/bin/earlyoom", b"--prefer",
                         b"(llama-server|vllm)", b"--port", b"1"])
            proc("103", [b"/usr/local/lib/ollama/llama-server", b"--port", b"x"])
            os.mkdir(os.path.join(root, "104"))           # no cmdline
            os.mkdir(os.path.join(root, "self"))
            self.assertEqual(find_llama_runners(root), [(BLOB_Q, 36859)])
        self.assertEqual(find_llama_runners("/nonexistent/proc"), [])

    def test_build_sampler_config(self):
        self.assertIsNone(build_sampler({"enabled": False}))
        default = build_sampler(None)
        self.assertEqual(default.aliases, ("qwen", "glm"))
        custom = build_sampler({"ollama_models": {"qwen": "a:b"},
                                "pool_url": None})
        self.assertEqual(custom.aliases, ("qwen",))
        for bad in ([], {"ollama_models": {"qwen": 3}}, {"pool_url": 5},
                    {"servers": {"qwen": "18090"}}, {"servers": {"qwen": 0}}):
            with self.assertRaises(ValueError):
                build_sampler(bad)

    def test_thread_starts_polls_and_stops(self):
        http = FakeHttp()
        http.metrics = tf_metrics(1, 0, 0.0, 0)
        s = ThroughputSampler(ollama_url=None, pool_url="http://192.168.0.2:8888",
                              interval_seconds=0.01, http=http)
        s.start()
        deadline = time.monotonic() + 5
        while len(http.calls) < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        s.stop()
        self.assertGreaterEqual(len(http.calls), 3)
        self.assertNotIn("syslume-throughput",
                         [t.name for t in threading.enumerate()])


if __name__ == "__main__":
    unittest.main()

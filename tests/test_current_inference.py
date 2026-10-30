"""Current modes reuse controller observations without probing retired APIs."""
import copy
import unittest
from unittest.mock import patch
from cluster.service_metrics import _controller_inference_component, collect_service_metrics


def independent():
    return {"mode": "independent", "heavy_api": {"models": ["qwen-trial117"]},
            "independent_vllm": {
                "dgx02": {"health": "200", "model": "qwen-trial117"},
                "dgx03": {"health": "200", "model": "GLM-5.3-Flash-EXL3-2.05,",
                          "model_expected": "GLM-5.3-Flash-EXL3-2.05"}}}


class CurrentInferenceTests(unittest.TestCase):
    def test_existing_independent_schema_verifies_both_identities(self):
        state = independent()
        sample = _controller_inference_component("independent", state, 1000)
        self.assertEqual(sample["status"], "ok")
        self.assertTrue(sample["health"])
        self.assertEqual(sample["model_identity"], "verified")
        self.assertNotIn("vllm_kv_cache_usage", sample["metrics"])
        state["heavy_api"]["models"] = ["wrong-model"]
        self.assertFalse(_controller_inference_component("independent", state, 1000)["health"])

    def test_missing_node_observation_is_unknown(self):
        state = independent()
        del state["independent_vllm"]["dgx03"]
        sample = _controller_inference_component("independent", state, 1000)
        self.assertEqual(sample["status"], "unknown")
        self.assertIsNone(sample["health"])

    def test_pool_requires_both_ranks_and_identity(self):
        state = {"mode": "pooled", "pooled": {"health": "200", "models": ["DeepSeek-V4.1-Flash-1017"],
                 "model_expected": "DeepSeek-V4.1-Flash-1017", "both_ranks_present": True}}
        self.assertTrue(_controller_inference_component("pooled", state, 1000)["health"])
        for field, value in [("both_ranks_present", False), ("models", ["wrong"]), ("health", "000")]:
            bad = copy.deepcopy(state)
            bad["pooled"][field] = value
            self.assertFalse(_controller_inference_component("pooled", bad, 1000)["health"])

    def test_new_modes_do_not_probe_the_retired_api(self):
        raw = independent()
        state = {"cluster": {"mode": "independent", "raw": raw}}
        with patch("cluster.service_metrics.VllmReader") as reader:
            sample = collect_service_metrics(model_state=state, clock=lambda: 1000,
                                             gateway_metrics_path="/nonexistent/syslume-test-metrics")
        reader.assert_not_called()
        self.assertEqual(sample["vllm"]["status"], "ok")
        self.assertFalse(any("non-heavy mode" in w for w in sample["warnings"]))
        raw["transitioning"] = True
        sample = _controller_inference_component("independent", state, 1000)
        self.assertEqual(sample["status"], "starting")
        self.assertIsNone(sample["health"])

if __name__ == "__main__":
    unittest.main()

import unittest
from pathlib import Path
from unittest import mock

from bc250_local import registry, server


class RegistryTest(unittest.TestCase):
    def test_aliases_resolve(self):
        for name in ("qwen4", "QWEN4:35B", "qwen4-35b-a3b"):
            self.assertEqual(registry.resolve(name).name, "qwen4-35b-a3b")

    def test_unknown_model_exits(self):
        with self.assertRaises(SystemExit):
            registry.resolve("nope")

    def test_files_are_pinned(self):
        for m in registry.MODELS.values():
            self.assertEqual(len(m.revision), 40)
            for f in m.files:
                self.assertEqual(len(f.sha256), 64)
                self.assertGreater(f.size, 0)


class CommandTest(unittest.TestCase):
    def test_expert_offload_flags(self):
        m = registry.resolve("qwen4")
        with mock.patch("bc250_local.runtime.require_server", return_value=Path("/bin/llama-server")), \
             mock.patch("bc250_local.models.model_path", return_value=Path("/m/a-00001-of-00002.gguf")):
            cmd = server.command(m, "127.0.0.1", 1234, None, ["--foo"])
        joined = " ".join(cmd)
        for flag in ("--load-mode mmap", "--cpu-moe", "--moe-cache-cpu-share 0", "-ub 32", "--no-warmup", "-c 32768", "--port 1234"):
            self.assertIn(flag, joined)
        self.assertEqual(cmd[-1], "--foo")


class StatsTest(unittest.TestCase):
    def test_hit_rate(self):
        from bc250_local import stats
        before = {"cache_hits": 10, "ssd_fetches": 0, "ssd_bytes": 0, "ssd_read_us": 0,
                  "fallback": 0, "bypass": 0}
        after = {"cache_hits": 90, "ssd_fetches": 20, "ssd_bytes": 2**20, "ssd_read_us": 500000,
                 "fallback": 0, "bypass": 0, "cache_bytes": 2**30}
        m = stats.summary(stats.delta(before, after))
        self.assertEqual(m["lookups"], 100)
        self.assertAlmostEqual(m["hit_rate"], 0.80)
        self.assertAlmostEqual(m["ssd_mib_s"], 2.0)


if __name__ == "__main__":
    unittest.main()

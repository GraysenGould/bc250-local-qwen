"""Small meaningful tests for experimental acceptance and hook restoration."""
import unittest
from types import SimpleNamespace
import mlx.core as mx
from mlx_vlm.speculative import mtp
from qwen_experiments import RelaxedMTP


class AcceptanceTests(unittest.TestCase):
    def walk(self, gap, budget=10):
        logits = mx.array([[[3., 2.8, 0.], [0., 3., 1.], [0., 0., 3.]]])
        lm = SimpleNamespace(speculative_logits_from_hidden=lambda hidden: logits)
        verified = SimpleNamespace(hidden=mx.zeros((1,3,1)), target_tokens=mx.argmax(logits, axis=-1))
        with RelaxedMTP(gap) as relaxed:
            accepted, tokens = mtp._mtp_acceptance_walk(lm, verified, mx.array([[1,1]]), None, budget)
            return accepted, tokens, relaxed.relaxed

    def test_exact_rejects_first_mismatch(self):
        self.assertEqual(self.walk(0), (0, [0], 0))

    def test_zero_gap_leaves_exact_implementation_untouched(self):
        original_walk = mtp._mtp_acceptance_walk
        original_verify = mtp._mtp_verify_target
        with RelaxedMTP(0):
            self.assertIs(mtp._mtp_acceptance_walk, original_walk)
            self.assertIs(mtp._mtp_verify_target, original_verify)

    def test_near_best_acceptance_and_bonus(self):
        self.assertEqual(self.walk(.25), (2, [1,1,2], 1))

    def test_budget(self):
        self.assertEqual(self.walk(.25, 1), (2, [1], 1))

    def test_restore_on_exception(self):
        original = mtp._mtp_acceptance_walk
        try:
            with RelaxedMTP(.5):
                raise RuntimeError("test")
        except RuntimeError:
            pass
        self.assertIs(mtp._mtp_acceptance_walk, original)

    def test_invalid_gap(self):
        for gap in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                RelaxedMTP(gap)


if __name__ == "__main__":
    unittest.main()

import unittest
import mlx.core as mx
from dflash_mlx.engine import spec_epoch
from relaxed_dflash import RelaxedDFlash


class AcceptanceTests(unittest.TestCase):
    def check(self, logits, draft, **kwargs):
        with RelaxedDFlash(**kwargs) as policy:
            posterior = spec_epoch.greedy_tokens_with_mask(mx.array(logits))
            result = spec_epoch._match_acceptance_length(mx.array(draft), posterior[:-1])
            return result.item(), policy.relaxed, policy.spent

    def test_zero_exact_including_ties(self):
        self.assertEqual(self.check([[2,2],[0,3]], [1], gap=0)[0], 0)
        self.assertEqual(self.check([[2,2],[0,3]], [1], gap=2, budget=0)[0], 0)

    def test_near_best_and_suffix(self):
        self.assertEqual(self.check([[2,1.5],[0,3],[1,0]], [1,1], gap=1), (2,1,0.5))

    def test_first_rejection_stops(self):
        self.assertEqual(self.check([[3,0],[0,3],[1,0]], [1,1], gap=1)[0], 0)

    def test_cap(self):
        self.assertEqual(self.check([[2,1.5],[2,1.5],[1,0]], [1,1], gap=1, block_cap=1)[0], 1)

    def test_persistent_budget(self):
        with RelaxedDFlash(gap=1, budget=0.75) as policy:
            for expected in (1,0):
                posterior = spec_epoch.greedy_tokens_with_mask(mx.array([[2,1.5],[1,0]]))
                got = spec_epoch._match_acceptance_length(mx.array([1]), posterior[:-1])
                self.assertEqual(got.item(), expected)
            self.assertEqual(policy.spent, 0.5)

    def test_normalized_gate(self):
        logits = [[2,1.5],[0,3],[1,0]]
        self.assertEqual(self.check(logits,[1,1],gap=0.25,normalized=True)[0],2)
        self.assertEqual(self.check(logits,[1,1],gap=0.25)[0],0)

    def test_special_tokens_strict(self):
        self.assertEqual(self.check([[2,1.5],[1,0]], [1],gap=1,protected_ids=[1])[0],0)
        self.assertEqual(self.check([[2,1.5],[1,0]], [1],gap=1,protected_ids=[0])[0],0)

    def test_suppression(self):
        with RelaxedDFlash(gap=100) as policy:
            posterior = spec_epoch.greedy_tokens_with_mask(mx.array([[2,3],[1,0]]),mx.array([False,True]))
            self.assertEqual(spec_epoch._match_acceptance_length(mx.array([1]),posterior[:-1]).item(),0)

    def test_restore_on_exception(self):
        original = spec_epoch._match_acceptance_length
        with self.assertRaises(RuntimeError):
            with RelaxedDFlash(gap=1):
                raise RuntimeError()
        self.assertIs(original,spec_epoch._match_acceptance_length)

    def test_invalid(self):
        for kwargs in ({"gap":-1},{"gap":float("nan")},{"budget":-1},{"block_cap":1.5}):
            with self.assertRaises(ValueError):
                RelaxedDFlash(**kwargs)


if __name__ == "__main__":
    unittest.main()

"""Request-scoped lossy greedy verification for dflash-mlx 0.1.8.

No installed package is edited. Single request/thread only; NOT sampling-safe.
The original engine retains responsibility for contiguous-prefix cache rollback.
"""
import importlib.metadata
import math
import mlx.core as mx


class RelaxedDFlash:
    def __init__(self, gap=0.0, *, budget=None, block_cap=None,
                 normalized=False, protected_ids=()):
        if not math.isfinite(gap) or gap < 0:
            raise ValueError("gap must be finite and nonnegative")
        if budget is not None and (not math.isfinite(budget) or budget < 0):
            raise ValueError("budget must be finite and nonnegative")
        if block_cap is not None and (not isinstance(block_cap, int) or block_cap < 0):
            raise ValueError("block_cap must be a nonnegative integer")
        self.gap, self.budget, self.block_cap = gap, budget, block_cap
        self.normalized = normalized
        self.protected_ids = frozenset(protected_ids)
        self.spent = 0.0
        self.relaxed = 0
        self.cycles = 0
        self.saved_logits = None
        self.saved_mask = None

    @property
    def strict(self):
        return self.gap == 0 or self.budget == 0 or self.block_cap == 0

    def __enter__(self):
        from dflash_mlx.engine import spec_epoch
        if importlib.metadata.version("dflash-mlx") != "0.1.8":
            raise RuntimeError("Private hooks audited only for dflash-mlx 0.1.8")
        self.module = spec_epoch
        self.original_greedy = spec_epoch.greedy_tokens_with_mask
        self.original_match = spec_epoch._match_acceptance_length
        if not self.strict:
            def capture(logits, mask=None):
                self.saved_logits, self.saved_mask = logits, mask
                return self.original_greedy(logits, mask)
            spec_epoch.greedy_tokens_with_mask = capture
            spec_epoch._match_acceptance_length = self.accept
        return self

    def accept(self, drafted, posterior):
        self.cycles += 1
        n = int(drafted.shape[0])
        if n == 0 or self.strict:
            return self.original_match(drafted, posterior)
        if self.saved_logits is None or self.saved_logits.ndim != 2:
            raise RuntimeError("Expected fresh, batch-one verification logits")
        logits = self.saved_logits[:n]
        self.saved_logits = None
        # Gather just two logits per row; no extra softmax/full-vocab copy.
        best = mx.take_along_axis(logits, posterior[:, None], axis=-1)[:, 0].astype(mx.float32)
        proposed = mx.take_along_axis(logits, drafted[:, None], axis=-1)[:, 0].astype(mx.float32)
        regrets = mx.maximum(best - proposed, 0)
        blocked = (mx.take(self.saved_mask, drafted) if self.saved_mask is not None
                   else mx.zeros((n,), dtype=mx.bool_))
        mx.eval(drafted, posterior, regrets, blocked)
        accepted = exceptions = 0
        for i, (draft, target, regret, suppressed) in enumerate(zip(
                drafted.tolist(), posterior.tolist(), regrets.tolist(), blocked.tolist())):
            if draft != target:
                gate = self.gap * (n - i if self.normalized else 1)
                if (suppressed or draft in self.protected_ids or target in self.protected_ids
                        or not math.isfinite(regret) or regret > gate
                        or (self.block_cap is not None and exceptions >= self.block_cap)
                        or (self.budget is not None and self.spent + regret > self.budget)):
                    break
                exceptions += 1
                self.relaxed += 1
                self.spent += regret
            accepted += 1
            # Do not account for or accept a speculative tail after EOS.
            if draft in self.protected_ids:
                break
        return mx.array(accepted, dtype=mx.int32)

    def __exit__(self, *exc):
        self.module.greedy_tokens_with_mask = self.original_greedy
        self.module._match_acceptance_length = self.original_match
        self.saved_logits = None


POLICIES = {
    "strict": dict(gap=0),
    "gap0.5": dict(gap=0.5),
    "gap1": dict(gap=1),
    "gap2": dict(gap=2),
    "asd8": dict(gap=0.25, budget=8, block_cap=2, normalized=True),
}

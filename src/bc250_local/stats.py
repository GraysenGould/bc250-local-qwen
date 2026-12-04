"""Expert hit rate.

The patched llama-server (patches/0001-moe-cache-ssd-backing-store.patch) keeps the hot
experts in a fixed GPU expert cache and reads every miss straight from the GGUF on the SSD
(O_DIRECT, bypassing the page cache). It writes cumulative counters to a JSON file:

- cache_hits:  experts a generated token needed that were already in the expert cache
- ssd_fetches: experts that had to be read from the SSD
- fallback:    misses served from the mmapped file instead (should stay 0)
- bypass:      lookups that skipped the cache because the batch was too large (should stay 0)
"""
import json
from pathlib import Path

from . import paths

KEYS = ("cache_hits", "ssd_fetches", "ssd_bytes", "ssd_read_us", "fallback", "bypass")


def stats_file(model: str) -> Path:
    return paths.STATE / "stats" / f"{model}.json"


def read(model: str) -> dict | None:
    try:
        s = json.loads(stats_file(model).read_text())
    except (OSError, ValueError):
        return None
    return s if "cache_hits" in s else None


def delta(before: dict | None, after: dict | None) -> dict | None:
    if after is None:
        return None
    before = before or {}
    d = {k: after.get(k, 0) - before.get(k, 0) for k in KEYS}
    d["cache_bytes"] = after.get("cache_bytes", 0)
    return d


def summary(s: dict) -> dict:
    hits, ssd = s["cache_hits"], s["ssd_fetches"]
    total = hits + ssd
    secs = s["ssd_read_us"] / 1e6
    return {
        "lookups": total, "hits": hits, "ssd": ssd,
        "hit_rate": hits / total if total else None,
        "ssd_mib": s["ssd_bytes"] / 2**20,
        "ssd_secs": secs,
        "ssd_mib_s": s["ssd_bytes"] / 2**20 / secs if secs else None,
        "fallback": s["fallback"], "bypass": s["bypass"],
        "cache_gib": s.get("cache_bytes", 0) / 2**30,
    }


def _pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def one_line(s: dict) -> str:
    m = summary(s)
    if not m["lookups"]:
        return "experts: no cached lookups"
    line = (f"experts: {m['lookups']} | hit rate {_pct(m['hit_rate'])} | SSD {m['ssd']} "
            f"({m['ssd_mib']:.0f} MiB in {m['ssd_secs']:.1f} s)")
    if m["fallback"] or m["bypass"]:
        line += f" | WARNING fallback {m['fallback']} bypass {m['bypass']}"
    return line


def report(s: dict) -> str:
    m = summary(s)
    t = m["lookups"] or 1
    rate = f"{m['ssd_mib_s']:.0f} MiB/s" if m["ssd_mib_s"] else "-"
    out = [
        f"Expert cache:                 {m['cache_gib']:.1f} GiB (GPU, pinned)",
        f"Expert lookups:               {m['lookups']}",
        f"  cache hits:                 {m['hits']:>10}  {100 * m['hits'] / t:5.1f}%",
        f"  SSD fetches:                {m['ssd']:>10}  {100 * m['ssd'] / t:5.1f}%",
        f"Expert hit rate:              {_pct(m['hit_rate'])}",
        f"SSD reads:                    {m['ssd_mib']:.0f} MiB in {m['ssd_secs']:.1f} s ({rate})",
    ]
    if m["fallback"] or m["bypass"]:
        out.append(f"WARNING: {m['fallback']} misses read through the page cache, "
                   f"{m['bypass']} lookups bypassed the cache")
    return "\n".join(out)

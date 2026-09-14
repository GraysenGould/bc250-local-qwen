"""Compare completed battery/AC benchmark pairs without pooling conditions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

from summarize_experiments import normalized_ids, normalized_tps


def groups(path):
    result = defaultdict(list)
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        result[(row["config"], row["prompt_name"])].append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, action="append", required=True,
                        metavar=("BATTERY_JSONL", "AC_JSONL"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    lines = ["# Battery vs AC power", "",
             "Decode tok/s medians of three runs per condition. Same prompts, greedy decoding, thinking off, "
             "768-token ceiling, excluded warmups and configuration order. Runs are sequential, not a "
             "temperature-controlled crossover: differences cannot be attributed solely to the charger.", "",
             "| Configuration | Prompt | Battery tok/s | AC tok/s | Change | AC range | Same tokens as battery |",
             "| --- | --- | ---: | ---: | ---: | --- | --- |"]
    for battery_file, ac_file in args.pair:
        battery, ac = groups(battery_file), groups(ac_file)
        assert battery.keys() == ac.keys(), "Configuration/prompt groups differ"
        for (config, prompt), b in battery.items():
            a = ac[(config, prompt)]
            assert len(a) == len(b) == 3, "Expected three completed runs per condition"
            for row in a:
                for key in ("prompt", "target", "settings", "mlx", "mlx_vlm",
                            "runtime", "mlx_lm", "draft_quant", "force_verify_qmm", "block"):
                    assert row.get(key) == b[0].get(key), f"Changed {key}: {config}"
            old = statistics.median(normalized_tps(r) for r in b)
            rates = [normalized_tps(r) for r in a]
            new = statistics.median(rates)
            matches = sum(normalized_ids(r) == normalized_ids(b[0]) for r in a)
            lines.append(f"| {config} | {prompt} | {old:.2f} | {new:.2f} | "
                         f"{(new / old - 1) * 100:+.1f}% | {min(rates):.2f}–{max(rates):.2f} | {matches}/3 |")
    lines += ["", "## Source files", ""]
    for pair in args.pair:
        lines.append(f"- Battery: `{pair[0]}`; AC: `{pair[1]}`.")
    text = "\n".join(lines) + "\n"
    Path(args.output).write_text(text)
    print(text)


if __name__ == "__main__":
    main()

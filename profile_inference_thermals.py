"""Record macmon sensors before, during and after a short inference check."""
import json
from pathlib import Path
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parent


def main():
    command = [str(ROOT / ".venv-mlx/bin/python"), str(ROOT / "qwen_experiments.py"),
               "--configs", "mtp-q4-b2-v32768", "--prompts", "code",
               "--repeat", "3", "--max-tokens", "768",
               "--output", "results/thermal-inference.jsonl"]
    monitor = None
    benchmark = None
    rows = []
    finished = None
    try:
        with (ROOT / "results/thermal-samples.jsonl").open("x") as handle:
            monitor = subprocess.Popen(["macmon", "pipe", "-s", "120", "-i", "1000"],
                                       stdout=subprocess.PIPE, text=True)
            for line in monitor.stdout:
                row = json.loads(line)
                if len(rows) == 5:
                    benchmark = subprocess.Popen(command, cwd=ROOT, text=True,
                                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                if benchmark is None:
                    phase = "before_inference"
                elif benchmark.poll() is None:
                    phase = "inference_process"
                else:
                    phase = "after_inference"
                    finished = finished or time.monotonic()
                row.update(phase=phase, received_unix=time.time())
                rows.append(row)
                handle.write(json.dumps(row) + "\n")
                handle.flush()
                if len(rows) % 5 == 0:
                    print(json.dumps({"phase": phase, "temp": row["temp"],
                                      "gpu_freq_mhz": row["gpu_freq_mhz"],
                                      "gpu_active_ratio": row["gpu_active_ratio"]}), flush=True)
                if finished and time.monotonic() - finished >= 10:
                    break
        if benchmark is None or benchmark.poll() is None:
            raise RuntimeError("Benchmark did not complete inside the 120-s monitoring window")
        output, _ = benchmark.communicate()
        print(output, flush=True)
        if benchmark.returncode:
            raise RuntimeError(f"Benchmark exited with {benchmark.returncode}")
        for phase in ("before_inference", "inference_process", "after_inference"):
            subset = [r for r in rows if r["phase"] == phase]
            stats = {"phase": phase, "samples": len(subset)}
            for key in ("cpu_temp_avg", "gpu_temp_avg"):
                values = [r["temp"][key] for r in subset]
                stats[key] = {"min": min(values), "median": statistics.median(values), "max": max(values)}
            print(json.dumps(stats), flush=True)
    finally:
        for process in (monitor, benchmark):
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == "__main__":
    main()

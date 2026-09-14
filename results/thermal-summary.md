# CPU/GPU temperatures during inference — AC power

Measured with macmon 0.8.2 at one-second intervals: 56 samples across five seconds
before inference, about 40 seconds with the inference process running, and
about 11 seconds afterward. These are the tool's reported CPU/GPU sensor
averages, not the hottest individual core/sensor readings.

| Measurement | CPU | GPU |
| --- | ---: | ---: |
| Before inference, median | 42.3°C | 43.0°C |
| While inference process ran, median | 76.8°C | 92.6°C |
| While inference process ran, maximum | 84.7°C | 99.7°C |
| Entire profile, maximum | 84.9°C | 99.7°C |
| Last sample, about 10 seconds after process exit | 60.4°C | 62.5°C |

The first sample at >=99% GPU active residency reported 1,565 MHz, CPU 54.9°C,
GPU 62.0°C. The last such sample reported 1,431 MHz, CPU 84.5°C, GPU 99.6°C,
and 99.98% GPU active residency. This clock reduction during continued activity
and rising temperatures is consistent with thermal limiting, but does not
prove the cause of the earlier, longer benchmark's slowdown.

After the idle interval used to obtain/install the monitor, the default
`mtp-q4-b2-v32768` setup completed three identical 477-token code answers at
44.20, 44.22 and 44.12 tok/s (median 44.20). These short diagnostic runs are
separate from the full sustained AC comparison, whose same configuration
measured a 28.11 tok/s median. The short profile did not reproduce the full
long-duration speed decline. All three answers matched the earlier target
baseline token-for-token and passed the existing local function probe.

Raw data: `thermal-samples.jsonl` and `thermal-inference.jsonl` in this directory.
Reproducer: `../profile_inference_thermals.py`. No monitoring service was started;
all profiling child processes ended. The macmon package remains installed.

Field definitions and sensor-access background:
[macmon documentation](https://github.com/vladkens/macmon#-metrics).

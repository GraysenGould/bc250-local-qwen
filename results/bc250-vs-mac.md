# Matched saved Mac subset versus BC-250

The same 46 completed tasks from the saved Mac comparison. Different runtimes, target/draft quantizations, and tuned draft lengths; this is a comparison of the tested setups, not an isolated hardware comparison. Decode rates use each runtime’s reported timing convention.

| Policy | Mac passes / 46 | BC-250 passes / 46 | Mac decode tok/s | BC-250 decode tok/s | BC / Mac |
|---|---:|---:|---:|---:|---:|
| ar | 35 | 39 | 19.61 | 51.06 | 2.60× |
| strict | 38 | 39 | 42.93 | 72.72 | 1.69× |
| gap1 | 41 | 42 | 48.80 | 73.44 | 1.51× |

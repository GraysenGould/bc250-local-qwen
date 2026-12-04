"""Known models: pinned Hugging Face files plus the llama-server flags tuned for the BC-250.

Every file is pinned to a revision, size and SHA-256 so everyone gets the same bytes.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class File:
    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class Model:
    name: str
    description: str
    repo: str
    revision: str
    files: tuple[File, ...]
    ctx: int
    # llama-server flags that place the weights and size the expert cache.
    args: tuple[str, ...]
    sampling: dict = field(default_factory=dict)
    aliases: tuple[str, ...] = ()

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)


# Experts stay on the SSD. The GPU expert cache (pinned, never swapped) holds the hot ones;
# misses are read from the GGUF with O_DIRECT (patches/0001), never through the page cache.
QWEN4_ARGS = (
    "--load-mode", "mmap",              # experts are only addressed, never read, through the map
    "--cpu-moe",                        # expert tensors stay out of the regular GPU weights
    "--moe-cache-mib", "8192",          # the pinned GPU expert cache
    "--moe-cache-cpu-share", "0",       # every expert runs on the GPU
    "-ub", "32",                        # batches above 32 tokens would bypass the cache
    "--no-warmup",                      # warmup would pull every expert through the cache
    "--lazy-mode", "on",                # read engram rows on demand
    "-ot", "per_layer_token_embd=CPU",  # engram never goes to the GPU
    "--fit", "off",
)
QWEN4_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
QWEN4_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
QWEN4_REVISION = "85a51187d937d87d799be9a10fa30732ee31432c"
# The second shard is Qwen4's n-gram "engram" table, read lazily from disk; it is the same for every quant.
QWEN4_ENGRAM_SHA = "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"
QWEN4_ENGRAM_SIZE = 11520258240

MODELS = {
    m.name: m
    for m in [
        Model(
            name="qwen4-35b-a3b",
            aliases=("qwen4", "qwen4:35b"),
            description="Qwen4 35B-A3B MoE, 4-bit (Unsloth UD-IQ4_XS); experts stream from SSD",
            repo=QWEN4_REPO,
            revision=QWEN4_REVISION,
            files=(
                File("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", 20516282464,
                     "513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c"),
                File("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
                     QWEN4_ENGRAM_SIZE, QWEN4_ENGRAM_SHA),
            ),
            ctx=32768,
            args=QWEN4_ARGS,
            sampling=QWEN4_SAMPLING,
        ),
        Model(
            name="qwen4-35b-a3b-q3",
            aliases=("qwen4:3bit", "qwen4:q3"),
            description="Qwen4 35B-A3B MoE, 3-bit (Unsloth UD-Q3_K_XL); experts stream from SSD",
            repo=QWEN4_REPO,
            revision=QWEN4_REVISION,
            files=(
                File("UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf", 19360743520,
                     "3ecae346a732f093669d01389afa4f2c3a2cf5cc0642a4fc58e4cc2733050967"),
                File("UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf",
                     QWEN4_ENGRAM_SIZE, QWEN4_ENGRAM_SHA),
            ),
            ctx=32768,
            args=QWEN4_ARGS,
            sampling=QWEN4_SAMPLING,
        ),
    ]
}


def resolve(name: str) -> Model:
    key = name.lower()
    for m in MODELS.values():
        if key == m.name or key in m.aliases:
            return m
    known = ", ".join(MODELS)
    raise SystemExit(f"Unknown model '{name}'. Known models: {known}")

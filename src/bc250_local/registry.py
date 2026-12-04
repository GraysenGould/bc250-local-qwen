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
    # Flags that place the weights. Experts stay in the mmapped GGUF on disk;
    # the Linux page cache acts as the RAM cache for them.
    args: tuple[str, ...]
    sampling: dict = field(default_factory=dict)
    aliases: tuple[str, ...] = ()

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)


MODELS = {
    m.name: m
    for m in [
        Model(
            name="qwen4-35b-a3b",
            aliases=("qwen4", "qwen4:35b"),
            description="Qwen4 35B-A3B MoE, 4-bit (Unsloth UD-IQ4_XS); experts stream from SSD",
            repo="unsloth/Qwen4-35B-A3B-GGUF",
            revision="85a51187d937d87d799be9a10fa30732ee31432c",
            files=(
                File("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", 20516282464,
                     "513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c"),
                # The second shard is Qwen4's n-gram "engram" table, read lazily from disk.
                File("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf", 11520258240,
                     "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
            ),
            ctx=32768,
            args=(
                "--load-mode", "mmap",              # weights stay in the file; page cache = RAM cache
                "--lazy-mode", "on",                # read engram rows on demand
                "-ot", "per_layer_token_embd=CPU",  # engram never goes to the GPU
                "--cpu-moe",                        # routed experts live in host (mmapped) memory
                "--moe-cache-mib", "2048",          # hot experts cached on the GPU
                "--fit", "off",
            ),
            sampling={"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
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

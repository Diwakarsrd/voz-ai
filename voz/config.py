"""Tuning knobs for the voice pipeline, plus named presets.

The defaults are the lowest-latency configuration that still uses safe
turn-taking. Use a preset to compare strategies in the benchmark.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace


@dataclass
class PipelineConfig:
    sample_rate: int = 16000

    # --- VAD / endpointer -------------------------------------------------
    vad_noise_floor_db: float = -55.0
    vad_energy_margin_db: float = 9.0
    vad_absolute_floor_db: float = -45.0
    vad_onset_ms: int = 60          # voiced time that confirms speech start
    vad_min_silence_ms: int = 280   # silence that marks end of turn
    vad_pre_roll_ms: int = 100      # audio kept before speech onset for STT

    # --- Clause / sentence chunking --------------------------------------
    fast_first_chunk: bool = True   # emit the first short clause as soon as possible
    first_chunk_min_chars: int = 4  # minimum size of a clause split for chunk 0
    first_chunk_max_chars: int = 40 # force chunk 0 out at this size
    chunk_max_chars: int = 140      # maximum size of later chunks
    stream_chunks: bool = True      # False = wait for full reply, then speak it

    # --- Overlap / speculation -------------------------------------------
    speculative_llm: bool = True    # start LLM (and TTS) on a partial transcript
    speculative_min_chars: int = 8  # partial must be at least this long
    speculative_similarity: float = 0.9  # final must match partial at least this much
    speculative_tts: bool = True    # also prefetch the first TTS audio before final
    parallel_tts: int = 2           # concurrent TTS jobs (0 = one at a time)
    prompt_cache: bool = True       # send cache-friendly prompt layout

    # --- Turn taking / barge-in ------------------------------------------
    allow_interrupt: bool = True    # user speech cancels the active reply
    max_history_turns: int = 8
    system_prompt: str = (
        "You are VOZ, a low-latency voice assistant demo. Answer in one or two short "
        "sentences. Use plain spoken language. If asked what Ultra is, explain that "
        "Ultra is VOZ's fastest preset: it streams clause chunks, runs TTS in "
        "parallel, and speculates on partial transcripts."
    )

    def replace(self, **kwargs) -> "PipelineConfig":
        return replace(self, **kwargs)

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT = PipelineConfig()

# "naive": no streaming at all. Wait for the whole reply, then synthesize it.
NAIVE = replace(
    DEFAULT,
    fast_first_chunk=False,
    stream_chunks=False,
    speculative_llm=False,
    speculative_tts=False,
    parallel_tts=0,
    prompt_cache=False,
)

# "streaming": sentence chunks, sequential TTS, no speculation, no cache.
STREAMING = replace(
    DEFAULT,
    fast_first_chunk=False,
    stream_chunks=True,
    speculative_llm=False,
    speculative_tts=False,
    parallel_tts=0,
    prompt_cache=False,
)

# "fast": clause chunking + parallel TTS prefetch + prompt cache.
FAST = replace(
    DEFAULT,
    fast_first_chunk=True,
    stream_chunks=True,
    speculative_llm=False,
    speculative_tts=False,
    parallel_tts=2,
    prompt_cache=True,
)

# "ultra": everything on, including speculative LLM + TTS on partial transcripts.
ULTRA = replace(
    DEFAULT,
    fast_first_chunk=True,
    stream_chunks=True,
    speculative_llm=True,
    speculative_tts=True,
    parallel_tts=2,
    prompt_cache=True,
)

PRESETS: dict[str, PipelineConfig] = {
    "naive": NAIVE,
    "streaming": STREAMING,
    "fast": FAST,
    "ultra": ULTRA,
    "default": DEFAULT,
}


def preset(name: str) -> PipelineConfig:
    try:
        return replace(PRESETS[name])
    except KeyError as exc:
        raise ValueError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}") from exc

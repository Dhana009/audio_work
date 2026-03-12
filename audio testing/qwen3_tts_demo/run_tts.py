"""
Qwen3-TTS 1.7B CustomVoice: Text-to-speech generation script.
Runs on GPU (CUDA), MPS (Mac M1/M2), or CPU.
Optimized for Mac to reduce CPU bloat: SDPA attention on Metal, limited CPU threads.
"""
import os
import sys
import time
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

# Unbuffer stdout so progress messages appear immediately
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, "reconfigure") else None

_script_start = time.time()

def log(msg: str) -> None:
    elapsed = time.time() - _script_start
    print(f"[{elapsed:6.1f}s] {msg}", flush=True)

def timer(label: str):
    """Context manager that prints elapsed time for a block."""
    class _T:
        def __enter__(self):
            self._t = time.time()
            return self
        def __exit__(self, *_):
            secs = time.time() - self._t
            mins, s = divmod(int(secs), 60)
            log(f"  ✓ {label} done in {mins}m {s:02d}s")
    return _T()

# --- Reduce CPU bloat: limit threads before any tensor ops ---
torch.set_num_threads(4)
torch.set_num_interop_threads(2)

MODEL_NAME = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"

# Device: prefer MPS (Mac M1/M2), then CUDA, then CPU
if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda:0"
else:
    device = "cpu"
log(f"Device: {device}")

# Attention: SDPA on Mac (Metal-backed, less CPU than eager); FlashAttn2 on CUDA only
kwargs = dict(
    device_map=device,
    dtype=torch.bfloat16 if device != "cpu" else torch.float32,
)
if device.startswith("cuda") and torch.cuda.is_bf16_supported():
    kwargs["attn_implementation"] = "flash_attention_2"
elif device == "mps":
    kwargs["attn_implementation"] = "sdpa"
else:
    kwargs["attn_implementation"] = "eager"

os.makedirs("output", exist_ok=True)

# ── Step 1: Load model ──────────────────────────────────────────────────────
log("Step 1/3 — Loading model (1.7B CustomVoice)...")
log("  (Subsequent runs use the local cache and are much faster, ~30-60s)")
with timer("Model load"):
    model = Qwen3TTSModel.from_pretrained(MODEL_NAME, **kwargs)

# ── Step 2: Generate speech ─────────────────────────────────────────────────
text = (
    # Opening hook — short, punchy, draws the listener in immediately
    "Here is something worth thinking about.\n"
    "What if the secret to long-term success... is almost embarrassingly small?\n"
    "That is exactly what James Clear argues in this chapter.\n"
    # Core idea build-up
    "Most of us believe that real change requires big, dramatic action. "
    "A complete overhaul. A life-changing decision.\n"
    "But Clear says the opposite is true.\n"
    "Real change — the kind that actually lasts — comes from tiny improvements, repeated every single day.\n"
    # The analogy
    "Think about it this way... "
    "Imagine getting just one percent better every day. "
    "One percent. That is almost nothing.\n"
    "But over months and years... those tiny gains compound. "
    "They multiply into something you never thought possible.\n"
    # The lesson landing
    "Habits, Clear says, work exactly like compound interest. "
    "The results are slow at first. Barely noticeable. "
    "And most people quit before they see them.\n"
    "But the ones who stay consistent? "
    "Eventually — they become unstoppable.\n"
    # Takeaway
    "The key lesson here is simple: "
    "stop waiting for the big breakthrough. "
    "Focus on getting just a little bit better every day... "
    "and trust the process."
)
language = "English"
speaker = "Ryan"    # Dynamic male with rhythmic drive — better for emphasis and key-idea delivery
instruct = (
    "You are a warm, thoughtful podcast host who explains book ideas to curious listeners. "
    # Opening delivery fix — most important
    "Begin with genuine energy and warmth from the very first word, "
    "as if you are leaning in to share something fascinating with a friend. "
    "The opening line should feel inviting and slightly curious — not flat or neutral. "
    # Middle and emphasis
    "As you move through the explanation, settle into a calm and steady rhythm. "
    "Give extra weight to key phrases like 'one percent', 'compound', and 'stay consistent' — "
    "slow down on those words slightly and let them breathe. "
    # Pauses and naturalness
    "Use the ellipsis in the text as natural breath pauses. "
    "Sound like you believe every word you are saying. "
    "Never sound like you are reading from a script."
)

# ── Time estimator (calibrated on M2 Pro 16GB MPS) ──────────────────────────
# Both text AND instruct are processed as tokens and affect generation time.
# Detailed instruct (pauses, slower delivery) also produces more audio → longer gen.
# Calibrated from two real runs:
#   Run 1: 150 text + 45 instruct = 195 total → 157s  (0.81 s/word)
#   Run 2: 137 text + 110 instruct = 247 total → 317s  (1.28 s/word)
# Using 1.1 s/word as mid-point; ±40% shown as range.
SECS_PER_WORD_MPS = 1.1
SECS_PER_WORD_CPU = 3.5
secs_per_word = SECS_PER_WORD_MPS if device == "mps" else SECS_PER_WORD_CPU

text_words   = len(text.split())
instruct_words = len(instruct.split())
total_words  = text_words + instruct_words          # instruct counts as tokens too

est_secs  = total_words * secs_per_word
est_low   = int(est_secs * 0.7)
est_high  = int(est_secs * 1.4)
lo_m, lo_s = divmod(est_low,  60)
hi_m, hi_s = divmod(est_high, 60)

# Approximate output audio duration (detailed instruct → slower delivery ~110 wpm)
speech_wpm = 110 if instruct_words > 60 else 130
audio_secs = text_words / speech_wpm * 60
audio_m, audio_s = divmod(int(audio_secs), 60)

log(f"Text: {text_words} words + {instruct_words} instruct words = {total_words} total tokens")
log(f"Estimated audio output : ~{audio_m}m {audio_s:02d}s of speech")
log(f"Estimated generation   : {lo_m}m {lo_s:02d}s – {hi_m}m {hi_s:02d}s  (on {device})")
log("─" * 60)

log("Step 2/3 — Generating speech...")
with timer("Speech generation"):
    wavs, sr = model.generate_custom_voice(
        text=text,
        language=language,
        speaker=speaker,
        instruct=instruct,
    )
    if device == "mps":
        torch.mps.synchronize()

# ── Step 3: Save ────────────────────────────────────────────────────────────
log("Step 3/3 — Saving audio file...")
with timer("Save"):
    sf.write("output/output.wav", wavs[0], sr)

total = time.time() - _script_start
m, s = divmod(int(total), 60)
log(f"All done! Total time: {m}m {s:02d}s  →  output/output.wav")

# Qwen3-TTS Demo

A minimal local project to run the **Qwen3-TTS** text-to-speech model from HuggingFace.

## Requirements

- Python 3.8+
- macOS (M1/M2) or Linux/Windows (GPU optional)

## Installation

1. Create and activate a virtual environment (recommended):

   ```bash
   python3 -m venv venv
   source venv/bin/activate   # On Windows: venv\Scripts\activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## How to Run

From the project root (`qwen3_tts_demo/`):

```bash
python run_tts.py
```

The script will:

1. Load the Qwen3-TTS tokenizer and model from HuggingFace (downloads on first run).
2. Generate speech from the sample text.
3. Save the audio to `output/output.wav`.

## Output

- **Generated audio file:** `output/output.wav` (24 kHz WAV).
- The script uses **MPS** on Mac M1/M2, **CUDA** if available, or **CPU** otherwise.

## Notes

- First run downloads the model from HuggingFace; ensure you have enough disk space and a stable connection.
- On MacBook M2 Pro, MPS is used when available for faster inference.

## Reducing CPU load on Mac (16GB)

The script is tuned to avoid heavy CPU use when running on Apple Silicon:

1. **SDPA attention** – On MPS we use `attn_implementation="sdpa"` so attention runs on Metal instead of falling back to CPU (eager).
2. **Limited CPU threads** – `torch.set_num_threads(4)` and `torch.set_num_interop_threads(2)` cap CPU parallelism when some ops run on CPU, so the machine stays responsive.
3. **MPS sync** – `torch.mps.synchronize()` after generation so MPS work is finished cleanly.

Optional environment variables (set before running if you need to tweak memory):

- `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.95` – Use at most 95% of recommended MPS memory to reduce pressure.
- `OMP_NUM_THREADS=4` – Further limit OpenMP threads if CPU is still too busy.

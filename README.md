# AI Video Clipping Engine

Colab-ready, open-source Python CLI that turns a single long-form video (local `.mp4` or YouTube URL) into **3–5 vertical (9:16, 1080×1920) short clips** ready for Reels, Shorts, and TikTok—with **no local GPU required**.

## Features

- **Audio-First Pipeline**: Downloads up to 1080p H.264/MP4 via `yt-dlp`, extracts mono 16 kHz audio via FFmpeg, and only renders the winning 3–5 clips.
- **Word-Level Transcription**: Uses **Groq Whisper** (`whisper-large-v3-turbo`) by default (with an optional **Deepgram** adapter), preserving English and Romanized Hinglish code-switching.
- **RMS Energy Spike Detection**: NumPy rolling-baseline detector flags top 10% loudness peaks (laughter, emphasis, punchlines) to guide clip selection alongside text.
- **Gemini Flash Viral Scoring**: Structured JSON output validated by **Pydantic v2**, 30-second overlap chunking for long transcripts, and **mandatory sentence-boundary snapping** with 0.15–0.30s breathing padding.
- **Smart 9:16 Reframing**: Tracks faces with MediaPipe / OpenCV + exponential smoothing. Automatically falls back to **blurred-background stacked layout** (default) or center crop when no face is detected.
- **Dynamic ASS Captions & Safe-Zone Hooks**: 3–5 words per line with active-word highlight + an upper-third opening `hook_text` banner clear of platform UI overlays.
- **Sparse, Tasteful SFX**: Ships with subtle placeholder `pop.wav`, `riser.wav`, and `whoosh.wav` in `assets/sfx/`, capped at 2–4 cues per clip and ducked under speech (0.20–0.30 gain). Missing WAVs warn and skip gracefully.
- **Editable `clips_plan.json` + Fast `--rerender`**: Tweak `start`, `end`, `hook_text`, `sfx_cues`, or caption words and re-render in seconds with zero AI API calls.

## Project Structure

```text
ai-clipper/
├── .env.example          # API key template
├── .gitignore            # Excludes .env & outputs/
├── requirements.txt      # Pinned Python packages
├── README.md             # Setup & Colab guide
├── run_in_colab.ipynb    # One-click Colab runner
├── config.py             # Paths, presets & defaults
├── main.py               # CLI (--input, --rerender, --clip-id)
├── assets/
│   ├── fonts/            # Bold sans font notes
│   └── sfx/              # riser.wav, pop.wav, whoosh.wav
├── src/
│   ├── ingest.py         # yt-dlp + ffprobe checks
│   ├── transcribe.py     # Groq Whisper / Deepgram adapter
│   ├── energy.py         # RMS audio spike detector
│   ├── analyzer.py       # Gemini viral scoring JSON + snapping
│   ├── reframe.py        # 9:16 crop & face tracking
│   ├── captions.py       # .ass captions + hook pill
│   └── renderer.py       # FFmpeg cut, burn & SFX mix
├── tests/
│   └── test_analyzer.py  # Snapping & schema tests
└── outputs/              # JSON plan + final MP4s (gitignored)
```

## Quick Start (Local)

### 1. Install FFmpeg
- **Ubuntu/Debian**: `sudo apt-get update && sudo apt-get install -y ffmpeg fonts-dejavu-core`
- **macOS**: `brew install ffmpeg`
- **Windows**: `winget install Gyan.FFmpeg`

### 2. Install Python dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure API keys
```bash
cp .env.example .env
# Edit .env and add GEMINI_API_KEY and GROQ_API_KEY (plus optional DEEPGRAM_API_KEY)
```

### 4. Run the pipeline
```bash
# Full run (YouTube URL or local MP4)
python main.py --input "https://www.youtube.com/watch?v=VIDEO_ID" --max-clips 4 --preset clean

# Or with a local video
python main.py --input path/to/podcast.mp4 --max-clips 4 --preset bold

# Re-render all clips after editing clips_plan.json (skips all AI API calls)
python main.py --rerender outputs/<video_slug>/clips_plan.json

# Re-render a single clip
python main.py --rerender outputs/<video_slug>/clips_plan.json --clip-id clip_02
```

Available caption presets: `clean` (default), `bold`, `minimal`.  
Available no-face fallback layouts: `blurred_bg` (default), `center`.

## Running in Google Colab

1. Open [`run_in_colab.ipynb`](run_in_colab.ipynb) in Google Colab.
2. Open the **Secrets** sidebar (key icon) and add:
   - `GEMINI_API_KEY`
   - `GROQ_API_KEY`
   - *(optional)* `DEEPGRAM_API_KEY`
3. Run cells 1 through 5 sequentially to install FFmpeg + dependencies, load secrets, optionally mount Google Drive, run the clipper, and preview/download your clips inline.

## Custom SFX Assets

Subtle starter WAVs are included in `assets/sfx/` (`pop.wav`, `riser.wav`, `whoosh.wav`). To swap them with your own sounds, overwrite those filenames in `assets/sfx/` (keep them short, mono/stereo 44.1 kHz WAV). If any SFX file is deleted, the renderer logs a warning and continues without crashing.

## Running Tests

```bash
pytest -v
```

# ClipForge AI V2 — Universal AI Clipping Studio

A quality-first, niche-aware clipping MVP for podcasts, gaming, business, education, sports, entertainment, live shopping and general long-form video.

## V2 features
- Upload a video or provide a Dropbox shared-file URL.
- Faster-Whisper transcription (defaults to the `small` model for better transcript quality than the original `tiny` default).
- Niche presets and three clipping strategies: both viral + storytelling, viral-style, or storytelling.
- Overlapping transcript candidate generation instead of the original single-window-per-start heuristic.
- Optional OpenAI semantic ranking. The model can select and score only transcript windows that already exist; it cannot create timestamps or factual events.
- Local transcript-ranking fallback when no OpenAI key is configured or AI ranking fails.
- Vertical 9:16 or landscape exports with burned-in subtitles.
- Clip metadata: editorial score, type, selection reason and optional suggested hook.
- Health endpoint at `/api/health`.
- Basic upload-extension, file-size, Dropbox-host and generated-clip path validation.

## Run locally
Requires Python 3.11+, FFmpeg with libx264 and the subtitles filter, and enough RAM/disk for the Whisper model and source videos.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`.

## Enable semantic AI ranking (recommended)
Set an OpenAI API key in the server environment. Never put the key in the HTML or browser JavaScript.

```bash
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="gpt-4o-mini"
```

If the key is absent, ClipForge uses the local heuristic ranker. That fallback is functional but less context-aware. API usage may incur charges.

## Quality / performance settings
- `WHISPER_MODEL`: default `small`; use `medium` for better transcription at higher RAM/time cost, or `tiny` for speed.
- `WHISPER_DEVICE`: default `cpu`; set `cuda` only when the deployment has a compatible GPU/runtime.
- `WHISPER_COMPUTE_TYPE`: default `int8`.
- `FFMPEG_PRESET`: default `fast`; use `medium` or `slow` for smaller/better-encoded output at higher processing cost.
- `MAX_UPLOAD_BYTES`: default 8 GiB.
- `DATA_DIR`: persistent directory for uploaded sources and output clips.

## Docker

```bash
docker build -t clipforge-ai .
docker run --rm -p 8000:8000 \
  -e OPENAI_API_KEY="$OPENAI_API_KEY" \
  -v clipforge-data:/app/data clipforge-ai
```

Attach persistent storage at `/app/data` on your host. The host must permit enough memory, storage, request-body size and processing time for long videos.

## Important limitations — honest V2 status
This is an upgraded MVP, not yet a fully autonomous commercial editor. Semantic ranking evaluates transcript text; it does not yet understand video frames, track faces, reframe a moving speaker, identify objects, separate speakers, generate animated word-by-word captions, or publish to social platforms. The vertical export still uses a center crop, which can cut off a person near the edge. The numeric score is an editorial ranking score, not a measured probability of going viral. Always review output and confirm rights/permissions before publishing.

## Before public launch
Add authentication, per-user job ownership, durable job persistence/queue (e.g. Redis + worker), storage cleanup/retention controls, rate limits, reverse-proxy upload limits, malware scanning, observability and a privacy policy. The in-memory job list resets on server restart. Do not expose this MVP publicly with private video uploads until those controls are implemented.

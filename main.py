import os, uuid, shutil, subprocess, threading, json, re, time
from pathlib import Path
from urllib.parse import urlparse, parse_qs, urlencode, urlunparse

import requests
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles

APP_DIR = Path(__file__).parent
DATA = Path(os.getenv("DATA_DIR", APP_DIR / "data"))
DATA.mkdir(parents=True, exist_ok=True)
JOBS = {}
LOCK = threading.Lock()
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(8 * 1024 * 1024 * 1024)))
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}

app = FastAPI(title="ClipForge AI", version="2.0.0")
app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")

NICHE_GUIDANCE = {
    "auto": "Identify the actual subject and choose moments that are understandable and compelling to a broad audience.",
    "podcast": "Prioritize strong opinions, surprising insights, disagreement, personal stories, humor and complete conversational beats.",
    "gaming": "Prioritize exciting reactions, clutch moments described in speech, funny exchanges, surprises and high-energy commentary.",
    "business": "Prioritize actionable advice, strong lessons, business insights, founder stories, useful frameworks and bold but supported opinions.",
    "education": "Prioritize clear explanations, useful tips, surprising facts, concise lessons and moments that make sense without the full video.",
    "sports": "Prioritize analysis, predictions, reactions, memorable commentary and clear sports-related discussion. Do not infer unseen match action.",
    "entertainment": "Prioritize humor, emotional moments, stories, reactions, memorable exchanges and entertaining commentary.",
    "live_shopping": "Prioritize product demonstrations described in speech, genuine reactions, product details, useful comparisons and clear calls to action.",
    "other": "Prioritize clear, self-contained, interesting moments that preserve the speaker's meaning and context."
}


def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode:
        raise RuntimeError((p.stderr or "Command failed")[-3000:])
    return p.stdout


def safe_dropbox_url(url):
    p = urlparse(url.strip())
    if p.scheme != "https" or p.hostname not in ("www.dropbox.com", "dropbox.com"):
        raise ValueError("Use a Dropbox shared-file URL or upload a video.")
    q = parse_qs(p.query)
    q["dl"] = ["1"]
    return urlunparse((p.scheme, p.netloc, p.path, p.params, urlencode(q, doseq=True), p.fragment))


def download_source(url, dest):
    direct = safe_dropbox_url(url)
    total = 0
    with requests.get(direct, stream=True, allow_redirects=True, timeout=(30, 120)) as r:
        r.raise_for_status()
        if "text/html" in r.headers.get("content-type", "").lower():
            raise RuntimeError("Dropbox returned a web page instead of the video. Check shared-link permissions.")
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1024 * 1024):
                if chunk:
                    total += len(chunk)
                    if total > MAX_UPLOAD_BYTES:
                        raise RuntimeError("Video exceeds the configured file-size limit.")
                    f.write(chunk)
    if dest.stat().st_size < 100_000:
        raise RuntimeError("The downloaded file is too small to be a valid video.")


def transcribe(video):
    from faster_whisper import WhisperModel
    model_size = os.getenv("WHISPER_MODEL", "small")
    model = WhisperModel(model_size, device=os.getenv("WHISPER_DEVICE", "cpu"),
                         compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8"))
    segments, info = model.transcribe(str(video), vad_filter=True, word_timestamps=False,
                                      beam_size=5, condition_on_previous_text=True)
    out = []
    for s in segments:
        txt = (s.text or "").strip()
        if txt:
            out.append({"start": float(s.start), "end": float(s.end), "text": txt})
    return out, info.language or "unknown"


def build_candidates(segments, min_sec, max_sec, count, prompt):
    """Create overlapping, sentence-aware transcript windows for later ranking."""
    candidates = []
    seen = set()
    n = len(segments)
    target = min(max((min_sec + max_sec) / 2, min_sec), max_sec)
    for i in range(n):
        start = segments[i]["start"]
        # Try several end points around the target duration instead of taking only the first fit.
        for j in range(i, n):
            end = segments[j]["end"]
            dur = end - start
            if dur > max_sec:
                break
            if dur < min_sec:
                continue
            text = " ".join(x["text"] for x in segments[i:j + 1]).strip()
            words = re.findall(r"\b[\w']+\b", text)
            if len(words) < 12:
                continue
            key = (round(start), round(end))
            if key in seen:
                continue
            seen.add(key)
            candidates.append({"id": len(candidates), "start": round(start, 2), "end": round(end, 2),
                               "duration": round(dur, 2), "text": text[:1800]})
            # keep candidates at a few lengths, not every possible transcript boundary
            if len(candidates) > 160:
                break
        if len(candidates) > 160:
            break
    if not candidates:
        return []

    # Deterministic fallback score. This is a ranking heuristic, not a prediction of virality.
    prompt_terms = set(re.findall(r"[a-zA-Z']+", prompt.lower()))
    energy_terms = {"wow", "amazing", "incredible", "unbelievable", "crazy", "insane", "love", "hate",
                    "never", "best", "worst", "secret", "mistake", "why", "how", "because", "actually",
                    "imagine", "remember", "laugh", "funny", "surprise", "shocking", "important"}
    for c in candidates:
        toks = re.findall(r"[a-zA-Z']+", c["text"].lower())
        unique = len(set(toks)) / max(len(toks), 1)
        question = 1.2 if "?" in c["text"] else 0
        term_hits = sum(1 for t in toks if t in energy_terms or t in prompt_terms)
        density = min(len(toks) / max(c["duration"], 1), 3.5)
        c["fallback_score"] = round(term_hits * 0.8 + density + unique + question, 3)
    candidates.sort(key=lambda x: x["fallback_score"], reverse=True)
    return candidates[:100]


def ai_rank_candidates(candidates, prompt, niche, clip_mode, count):
    """Use an LLM to rank existing transcript windows. It may select IDs only."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key, timeout=90)
        compact = [{"id": c["id"], "duration": c["duration"], "transcript": c["text"][:1100]} for c in candidates]
        mode_guidance = {
            "both": "Return a balanced mix of viral-style hooks and complete, meaningful storytelling moments.",
            "viral": "Favor immediate hooks, high-energy moments, surprising statements, humor and emotional peaks.",
            "story": "Favor coherent mini-stories, explanations and complete thoughts; preserve enough context to understand the point."
        }.get(clip_mode, "Return a balanced mix of viral-style hooks and complete storytelling moments.")
        system = ("You are a careful short-form video editor. Rank transcript excerpts for clipping. "
                  "Select only moments supported by the transcript. Do not invent events, quotes, identities, "
                  "visual actions or claims. Prefer self-contained excerpts with a clear beginning and payoff. "
                  "Avoid fragments, repeated moments, long setup without payoff, and misleading edits. "
                  "Return strict JSON only in the requested schema.")
        user = {
            "task": "Select the strongest distinct transcript windows for short-form clips.",
            "niche": niche,
            "niche_guidance": NICHE_GUIDANCE.get(niche, NICHE_GUIDANCE["auto"]),
            "creator_instructions": prompt,
            "clip_mode": clip_mode,
            "mode_guidance": mode_guidance,
            "requested_clip_count": count,
            "candidate_windows": compact,
            "output_schema": {"selections": [{"id": 0, "score": 0, "type": "viral or story", "reason": "short reason grounded in transcript", "hook": "short hook based only on transcript"}]},
            "rules": ["Only use candidate IDs provided.", "Choose no more than requested_clip_count.",
                      "score is a relative editorial quality score from 1 to 100, not a virality prediction.",
                      "No fabricated claims or quotes.", "Keep different selections non-overlapping when possible."]
        }
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0.2,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]
        )
        data = json.loads(response.choices[0].message.content or "{}")
        by_id = {c["id"]: c for c in candidates}
        ranked = []
        for item in data.get("selections", []):
            c = by_id.get(item.get("id"))
            if not c:
                continue
            pick = dict(c)
            pick["score"] = max(1, min(100, int(item.get("score", 50))))
            pick["clip_type"] = str(item.get("type", "story"))[:30]
            pick["reason"] = str(item.get("reason", "Selected for clarity and context."))[:240]
            pick["hook"] = str(item.get("hook", ""))[:140]
            ranked.append(pick)
        return ranked or None
    except Exception as exc:
        # AI ranking is optional; keep the core workflow usable if API configuration fails.
        print(f"AI ranking unavailable; using local ranking: {exc}")
        return None


def select_windows(segments, min_sec, max_sec, count, prompt, niche="auto", clip_mode="both"):
    candidates = build_candidates(segments, min_sec, max_sec, count, prompt)
    if not candidates:
        return []
    ranked = ai_rank_candidates(candidates, prompt, niche, clip_mode, count)
    if not ranked:
        ranked = []
        for c in candidates:
            pick = dict(c)
            pick["score"] = max(1, min(100, int(c["fallback_score"] * 8)))
            pick["clip_type"] = "story" if clip_mode == "story" else "viral"
            pick["reason"] = "Ranked using transcript clarity, keyword relevance and pacing heuristics."
            pick["hook"] = ""
            ranked.append(pick)
    ranked.sort(key=lambda x: x.get("score", 0), reverse=True)
    chosen = []
    for c in ranked:
        if all(c["end"] <= x["start"] or c["start"] >= x["end"] for x in chosen):
            chosen.append(c)
        if len(chosen) >= count:
            break
    return sorted(chosen, key=lambda x: x["start"])


def srt_time(sec):
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def make_srt(segments, start, end, path):
    relevant = [s for s in segments if s["end"] > start and s["start"] < end]
    lines = []
    for idx, s in enumerate(relevant, 1):
        a, b = max(0, s["start"] - start), min(end - start, s["end"] - start)
        lines += [str(idx), f"{srt_time(a)} --> {srt_time(b)}", s["text"], ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def create_clip(video, segment, segments, out, vertical=True):
    srt = out.with_suffix(".srt")
    make_srt(segments, segment["start"], segment["end"], srt)
    vf = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920" if vertical else "scale=1080:-2"
    # Escape the subtitle path for FFmpeg's filter parser.
    escaped_srt = str(srt.resolve()).replace("\\", "/").replace(":", r"\:").replace("'", r"\'")
    vf += f",subtitles='{escaped_srt}':force_style='FontName=Arial,FontSize=18,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=1,Alignment=2,MarginV=120'"
    run(["ffmpeg", "-y", "-ss", str(segment["start"]), "-i", str(video), "-t", str(segment["end"] - segment["start"]),
         "-vf", vf, "-c:v", "libx264", "-preset", os.getenv("FFMPEG_PRESET", "fast"), "-crf", "21",
         "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out)])
    return srt


def update_job(job_id, **values):
    with LOCK:
        JOBS[job_id].update(values)


def process_job(job_id, source, prompt, count, min_sec, max_sec, vertical, niche, clip_mode):
    folder = DATA / job_id
    folder.mkdir(parents=True, exist_ok=True)
    try:
        update_job(job_id, status="downloading" if isinstance(source, str) else "transcribing", progress=2)
        video = folder / "source" / ("video" + (Path(source).suffix if isinstance(source, Path) else ".mp4"))
        video.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(source, str):
            download_source(source, video)
        else:
            shutil.copyfile(source, video)
        update_job(job_id, status="transcribing", progress=10)
        segments, language = transcribe(video)
        if not segments:
            raise RuntimeError("No speech was detected. Try a video with clear spoken audio.")
        update_job(job_id, language=language, status="understanding content", progress=42)
        picks = select_windows(segments, min_sec, max_sec, count, prompt, niche, clip_mode)
        if not picks:
            raise RuntimeError("Couldn't find suitable spoken moments. Try a longer video or adjust clip duration.")
        update_job(job_id, status="creating clips", progress=50, ranking_engine="OpenAI semantic ranking" if os.getenv("OPENAI_API_KEY") else "Local transcript ranking")
        results = []
        for i, pick in enumerate(picks, 1):
            out = folder / f"clip_{i:02}.mp4"
            create_clip(video, pick, segments, out, vertical)
            results.append({"name": out.name, "url": f"/jobs/{job_id}/files/{out.name}",
                            "start": round(pick["start"], 1), "end": round(pick["end"], 1),
                            "text": pick["text"][:500], "score": pick.get("score", 0),
                            "clip_type": pick.get("clip_type", "story"), "reason": pick.get("reason", ""),
                            "hook": pick.get("hook", "")})
            update_job(job_id, progress=50 + int(i * 50 / len(picks)), clips=results)
        update_job(job_id, status="completed", progress=100, clips=results)
    except Exception as e:
        update_job(job_id, status="error", error=str(e))


@app.get("/", response_class=HTMLResponse)
def home():
    return (APP_DIR / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health():
    return {"ok": True, "version": "2.0.0", "ai_ranking_configured": bool(os.getenv("OPENAI_API_KEY"))}


@app.post("/api/jobs")
async def create_job(
    prompt: str = Form("Find a balanced mix of compelling hooks and complete, meaningful moments. Preserve context and do not invent events."),
    count: int = Form(6), min_sec: int = Form(20), max_sec: int = Form(60),
    vertical: bool = Form(True), niche: str = Form("auto"), clip_mode: str = Form("both"),
    dropbox_url: str = Form(""), video: UploadFile | None = File(None)
):
    if count < 1 or count > 20 or min_sec < 10 or max_sec > 180 or min_sec > max_sec:
        raise HTTPException(400, "Check clip count and duration settings.")
    if niche not in NICHE_GUIDANCE or clip_mode not in {"both", "viral", "story"}:
        raise HTTPException(400, "Choose a supported niche and clipping mode.")
    if not dropbox_url.strip() and not video:
        raise HTTPException(400, "Paste a Dropbox file link or upload a video.")
    if dropbox_url.strip():
        try:
            safe_dropbox_url(dropbox_url)
        except ValueError as e:
            raise HTTPException(400, str(e))
    job_id = uuid.uuid4().hex[:10]
    source = dropbox_url.strip() if dropbox_url.strip() else None
    if video:
        suffix = Path(video.filename or "video.mp4").suffix.lower() or ".mp4"
        if suffix not in ALLOWED_VIDEO_EXTENSIONS:
            raise HTTPException(400, "Unsupported video type. Use MP4, MOV, MKV, WEBM, M4V or AVI.")
        folder = DATA / job_id
        folder.mkdir(parents=True, exist_ok=True)
        saved = folder / ("upload" + suffix)
        total = 0
        with saved.open("wb") as f:
            while True:
                chunk = await video.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    saved.unlink(missing_ok=True)
                    raise HTTPException(413, "Video exceeds the configured file-size limit.")
                f.write(chunk)
        source = saved
    with LOCK:
        JOBS[job_id] = {"status": "queued", "progress": 0, "clips": [], "error": None,
                        "niche": niche, "clip_mode": clip_mode}
    threading.Thread(target=process_job, args=(job_id, source, prompt, count, min_sec, max_sec,
                     vertical, niche, clip_mode), daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    with LOCK:
        if job_id not in JOBS:
            raise HTTPException(404, "Job not found. Jobs are stored in memory until the server restarts.")
        return dict(JOBS[job_id])


@app.get("/jobs/{job_id}/files/{filename}")
def get_file(job_id: str, filename: str):
    if not re.fullmatch(r"[a-f0-9]{10}", job_id) or not re.fullmatch(r"clip_\d{2}\.mp4", filename):
        raise HTTPException(404, "File not found.")
    path = DATA / job_id / filename
    if not path.is_file():
        raise HTTPException(404, "File not found.")
    return FileResponse(path, filename=filename)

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

app = FastAPI(title="ClipForge AI")
app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")

def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode:
        raise RuntimeError((p.stderr or "Command failed")[-2500:])
    return p.stdout

def safe_dropbox_url(url):
    p = urlparse(url.strip())
    if p.scheme != "https" or p.netloc.lower() not in ("www.dropbox.com", "dropbox.com"):
        raise ValueError("For the first version, use a Dropbox shared-file URL or upload a video.")
    q = parse_qs(p.query)
    q["dl"] = ["1"]
    return urlunparse((p.scheme, p.netloc, p.path, p.params, urlencode(q, doseq=True), p.fragment))

def download_source(url, dest):
    direct = safe_dropbox_url(url)
    with requests.get(direct, stream=True, allow_redirects=True, timeout=(30, 120)) as r:
        r.raise_for_status()
        ctype = r.headers.get("content-type", "")
        if "text/html" in ctype:
            raise RuntimeError("Dropbox returned a web page instead of the video. Check that the shared link allows anyone with the link to view/download.")
        total = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1024 * 1024):
                if chunk:
                    total += len(chunk)
                    if total > 8 * 1024 * 1024 * 1024:
                        raise RuntimeError("Video exceeds the 8 GB MVP limit.")
                    f.write(chunk)
    if dest.stat().st_size < 100_000:
        raise RuntimeError("The downloaded file is too small to be a valid video.")

def transcribe(video, model_size="base"):
    from faster_whisper import WhisperModel
    model = WhisperModel(os.getenv("WHISPER_MODEL", "tiny"), device="cpu", compute_type="int8")
    segments, info = model.transcribe(str(video), vad_filter=True, word_timestamps=False)
    out = []
    for s in segments:
        txt = (s.text or "").strip()
        if txt:
            out.append({"start": float(s.start), "end": float(s.end), "text": txt})
    return out, info.language or "unknown"

def select_windows(segments, min_sec, max_sec, count, prompt):
    # Transcript-based fallback ranker. It deliberately avoids claiming to detect facts
    # that are not present in the transcript.
    words = re.findall(r"[a-zA-Z']+", prompt.lower())
    boost_terms = set(words) | {
        "wow","whoa","amazing","incredible","unbelievable","crazy","look","watch",
        "signed","signing","autograph","card","reaction","laugh","laughing","surprise",
        "thank","welcome","legend","record","champion","star","rookie"
    }
    candidates = []
    n = len(segments)
    for i in range(n):
        start = segments[i]["start"]
        for j in range(i, n):
            end = segments[j]["end"]
            dur = end - start
            if dur > max_sec:
                break
            if dur < min_sec:
                continue
            text = " ".join(x["text"] for x in segments[i:j+1])
            toks = re.findall(r"[a-zA-Z']+", text.lower())
            if len(toks) < 8:
                continue
            hits = sum(1 for t in toks if t in boost_terms)
            density = min(len(toks) / max(dur, 1), 4)
            # Reward a compact, self-contained spoken passage with campaign-related terms.
            score = hits * 1.8 + density * 2 + min(len(toks), 100) / 100
            candidates.append({"start": start, "end": end, "duration": dur, "text": text, "score": score})
            break
    candidates.sort(key=lambda x: x["score"], reverse=True)
    chosen = []
    for c in candidates:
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
        a, b = max(0, s["start"] - start), min(end-start, s["end"] - start)
        lines += [str(idx), f"{srt_time(a)} --> {srt_time(b)}", s["text"], ""]
    path.write_text("\\n".join(lines), encoding="utf-8")

def create_clip(video, segment, segments, out, idx, vertical=True):
    srt = out.with_suffix(".srt")
    make_srt(segments, segment["start"], segment["end"], srt)
    duration = segment["end"] - segment["start"]
    vf = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920" if vertical else "scale=1080:-2"
    # Burn readable subtitles. Keep the original audio and avoid fabricated overlays.
    escaped_srt = str(srt).replace(":", r"\\:")
    vf += f",subtitles={escaped_srt}:force_style='FontName=Arial,FontSize=18,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=1,Alignment=2,MarginV=120'"
    run(["ffmpeg", "-y", "-ss", str(segment["start"]), "-i", str(video), "-t", str(duration),
         "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
         "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out)])
    return srt

def process_job(job_id, source, prompt, count, min_sec, max_sec, vertical):
    folder = DATA / job_id
    folder.mkdir(parents=True, exist_ok=True)
    try:
        with LOCK: JOBS[job_id]["status"] = "downloading" if isinstance(source, str) else "transcribing"
        video = folder / "source.mp4"
        if isinstance(source, str):
            download_source(source, video)
        else:
            shutil.copyfile(source, video)
        with LOCK: JOBS[job_id]["status"] = "transcribing"
        segments, language = transcribe(video)
        if not segments:
            raise RuntimeError("No speech was detected. Try a video with clear spoken audio.")
        with LOCK:
            JOBS[job_id]["language"] = language
            JOBS[job_id]["status"] = "finding moments"
        picks = select_windows(segments, min_sec, max_sec, count, prompt)
        if not picks:
            raise RuntimeError("Couldn't find enough suitable spoken moments. Try shorter clips or a different prompt.")
        results = []
        for i, pick in enumerate(picks, 1):
            out = folder / f"clip_{i:02}.mp4"
            create_clip(video, pick, segments, out, i, vertical)
            results.append({"name": out.name, "url": f"/jobs/{job_id}/files/{out.name}",
                            "start": round(pick["start"],1), "end": round(pick["end"],1),
                            "text": pick["text"][:500]})
            with LOCK:
                JOBS[job_id]["progress"] = int(i * 100 / len(picks))
                JOBS[job_id]["clips"] = results
        with LOCK:
            JOBS[job_id]["status"] = "completed"
            JOBS[job_id]["clips"] = results
    except Exception as e:
        with LOCK:
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["error"] = str(e)

@app.get("/", response_class=HTMLResponse)
def home():
    return (APP_DIR / "static" / "index.html").read_text(encoding="utf-8")

@app.post("/api/jobs")
async def create_job(
    prompt: str = Form("Find exciting reactions, memorable conversations and authentic moments."),
    count: int = Form(6), min_sec: int = Form(25), max_sec: int = Form(45),
    vertical: bool = Form(True), dropbox_url: str = Form(""),
    video: UploadFile | None = File(None)
):
    if count < 1 or count > 20 or min_sec < 10 or max_sec > 180 or min_sec > max_sec:
        raise HTTPException(400, "Check clip count and duration settings.")
    if not dropbox_url and not video:
        raise HTTPException(400, "Paste a Dropbox file link or upload a video.")
    job_id = uuid.uuid4().hex[:10]
    source = dropbox_url.strip() if dropbox_url.strip() else None
    if video:
        folder = DATA / job_id
        folder.mkdir(parents=True, exist_ok=True)
        suffix = Path(video.filename or "video.mp4").suffix or ".mp4"
        saved = folder / ("upload" + suffix)
        with saved.open("wb") as f:
            shutil.copyfileobj(video.file, f)
        source = saved
    with LOCK:
        JOBS[job_id] = {"status":"queued", "progress":0, "clips":[], "error":None}
    threading.Thread(target=process_job, args=(job_id, source, prompt, count, min_sec, max_sec, vertical), daemon=True).start()
    return {"job_id": job_id}

@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    with LOCK:
        if job_id not in JOBS: raise HTTPException(404, "Job not found.")
        return JOBS[job_id]

@app.get("/jobs/{job_id}/files/{filename}")
def get_file(job_id: str, filename: str):
    path = (DATA / job_id / filename).resolve()
    if not str(path).startswith(str((DATA / job_id).resolve())) or not path.is_file():
        raise HTTPException(404, "File not found.")
    return FileResponse(path, filename=filename)

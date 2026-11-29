# ClipForge AI — mobile-friendly clipping MVP

This is a self-hostable first version of the clipping website.

## What it does
- Mobile-friendly web interface.
- Accepts a Dropbox shared-file URL or a direct video upload.
- Downloads the Dropbox file on the server (not on the iPhone).
- Uses Faster-Whisper speech recognition to transcribe the video.
- Ranks transcript windows for campaign-relevant moments.
- Cuts 25–45 second (configurable) clips with FFmpeg.
- Burns English speech captions into clips.
- Returns links to review/download each clip.

## Important limitations
This MVP is not a finished commercial AI editor. Moment ranking is transcript-based and heuristic, not a guarantee of viral performance. It does not yet track faces, identify a named person visually, remove music, create animated captions, or auto-publish. A centre crop is used for vertical video and may crop a person at the edge. Always review clips and confirm campaign permissions before publishing.

## Run locally
Requires Docker and a machine with enough disk space/RAM. Processing a 1h+ video on CPU can take a long time.

```bash
docker build -t clipforge-ai .
docker run --rm -p 8000:8000 -v clipforge-data:/app/data clipforge-ai
```
Open `http://localhost:8000`.

## Deploy for iPhone access
Deploy this Docker project to a persistent-volume hosting service that supports Docker. Attach persistent storage at `/app/data`, expose port `8000`, and set a suitable upload/body-size limit. Then open the deployed HTTPS URL on your iPhone and use Add to Home Screen.

Do not deploy with public access if you need private videos. Add authentication, per-user job isolation, file deletion controls, rate limits, and HTTPS before using it with sensitive or commercial content.

## Dropbox
Use a Dropbox shared link to a single file (not a folder), with access enabled for anyone who has the link. The app changes `dl=0` to `dl=1` server-side. Some Dropbox link types or account restrictions may still prevent direct download.

## Storage and privacy
Source videos and generated clips are stored in `DATA_DIR` and are not automatically deleted in this MVP. Delete the job folder from server storage when no longer needed. Do not upload content unless you have permission to process it.

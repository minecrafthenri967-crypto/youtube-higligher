"""Media I/O for the Shorts Finder tool: ffprobe, yt-dlp download, chunking, cutting.

All ffmpeg/ffprobe calls shell out (ffmpeg must be installed system-wide).
yt-dlp is used through its Python API.
"""

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

ProgressCb = Optional[Callable[[float, str], None]]

DEFAULT_MAX_DURATION_S = float(os.environ.get("CLIP_TOOL_MAX_DURATION", 30 * 60))


@dataclass
class Chunk:
    path: Path
    start: float      # global start time in the source video (seconds)
    duration: float


class MediaError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# ffprobe helpers
# --------------------------------------------------------------------------- #
def probe_duration(path: str) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True,
    )
    if out.returncode != 0 or not out.stdout.strip():
        raise MediaError(f"Konnte Videodauer nicht ermitteln: {out.stderr.strip()}")
    return float(out.stdout.strip())


def probe_dims(path: str) -> Tuple[int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "json", str(path)],
        capture_output=True, text=True,
    )
    if out.returncode != 0:
        raise MediaError(f"Konnte Videoabmessungen nicht ermitteln: {out.stderr.strip()}")
    info = json.loads(out.stdout)
    stream = info["streams"][0]
    return int(stream["width"]), int(stream["height"])


# --------------------------------------------------------------------------- #
# YouTube download
# --------------------------------------------------------------------------- #
def download_youtube(
    url: str,
    workdir: Path,
    max_duration_s: float = DEFAULT_MAX_DURATION_S,
    progress_cb: ProgressCb = None,
) -> Path:
    """Download a YouTube (or other yt-dlp supported) video into workdir.

    Rejects videos longer than max_duration_s before downloading.
    """
    try:
        from yt_dlp import YoutubeDL
    except ImportError as e:
        raise MediaError("yt-dlp ist nicht installiert. Bitte `pip install yt-dlp` ausführen.") from e

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb(0.02, "Prüfe Video-Infos ...")

    probe_opts = {"quiet": True, "no_warnings": True, "noplaylist": True, "skip_download": True}
    with YoutubeDL(probe_opts) as ydl:
        try:
            info = ydl.extract_info(url, download=False)
        except Exception as e:  # noqa: BLE001 - surface a clean message to the UI
            raise MediaError(f"Konnte das Video nicht laden: {e}") from e

    dur = info.get("duration")
    if dur and dur > max_duration_s:
        raise MediaError(
            f"Das Video ist {dur/60:.1f} Minuten lang – das Maximum liegt bei "
            f"{max_duration_s/60:.0f} Minuten. (Env `CLIP_TOOL_MAX_DURATION` erhöht das Limit.)"
        )

    def _hook(d):
        if progress_cb and d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            if total:
                frac = 0.02 + 0.06 * (d.get("downloaded_bytes", 0) / total)
                progress_cb(min(frac, 0.08), "Lade Video herunter ...")

    dl_opts = {
        "format": "bv*[ext=mp4][height<=1080]+ba[ext=m4a]/b[ext=mp4][height<=1080]/b",
        "merge_output_format": "mp4",
        "outtmpl": str(workdir / "source.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [_hook],
    }
    with YoutubeDL(dl_opts) as ydl:
        try:
            ydl.download([url])
        except Exception as e:  # noqa: BLE001
            raise MediaError(f"Download fehlgeschlagen: {e}") from e

    candidates = sorted(workdir.glob("source.*"))
    videos = [c for c in candidates if c.suffix.lower() in {".mp4", ".mkv", ".webm"}]
    if not videos:
        raise MediaError("Nach dem Download wurde keine Videodatei gefunden.")
    return videos[0]


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
def extract_chunks(
    video: Path,
    workdir: Path,
    chunk_len: float = 140.0,
    stride: float = 120.0,
    max_encode_seconds: float = 150.0,
    progress_cb: ProgressCb = None,
) -> List[Chunk]:
    """Split a video into overlapping, downscaled chunks for feature extraction.

    Chunks are small throwaway files (360p, 4 fps) because the vision encoder
    only samples ~0.5 fps at 224px anyway. Re-encoding makes chunk boundaries
    frame-accurate so global time offsets are exact.

    Videos short enough to encode directly return a single chunk referencing
    the source at offset 0 (no re-encode).
    """
    video = Path(video)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    duration = probe_duration(str(video))

    if duration <= max_encode_seconds:
        return [Chunk(path=video, start=0.0, duration=duration)]

    starts = []
    t = 0.0
    while t < duration:
        starts.append(t)
        t += stride
    # avoid a tiny trailing chunk fully covered by the previous one
    starts = [s for s in starts if s < duration - 1.0] or [0.0]

    chunks: List[Chunk] = []
    n = len(starts)
    for i, start in enumerate(starts):
        this_len = min(chunk_len, duration - start)
        out = workdir / f"chunk_{i:03d}.mp4"
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{start:.3f}", "-i", str(video), "-t", f"{this_len:.3f}",
            "-vf", "scale=-2:360", "-r", "4", "-an",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
            str(out),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not out.exists():
            raise MediaError(f"Chunk-Erstellung fehlgeschlagen: {res.stderr.strip()}")
        chunks.append(Chunk(path=out, start=start, duration=this_len))
        if progress_cb:
            progress_cb(0.10 + 0.10 * (i + 1) / n, f"Zerlege Video ({i+1}/{n}) ...")
    return chunks


# --------------------------------------------------------------------------- #
# Clip cutting
# --------------------------------------------------------------------------- #
def cut_clip(
    src: Path,
    start: float,
    end: float,
    out: Path,
    vertical: bool,
) -> Path:
    """Cut [start, end] from the *original* source, re-encoding for accuracy.

    vertical=True produces a centered 9:16 1080x1920 clip for TikTok/Reels.
    """
    src, out = Path(src), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.1, end - start)

    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{dur:.3f}"]
    if vertical:
        cmd += ["-vf", "crop='min(iw,ih*9/16)':ih,scale=1080:1920:flags=lanczos"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out)]

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not out.exists():
        raise MediaError(f"Clip-Schnitt fehlgeschlagen: {res.stderr.strip()}")
    return out

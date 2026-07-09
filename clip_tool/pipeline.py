"""Orchestration: source -> chunks -> encode -> multi-query predict -> fuse -> cut.

The Lighthouse model is loaded once per ShortsPipeline instance and reused
across runs. Video encoding (the expensive step) is cached per source so
re-running with different sliders/queries is fast.
"""

import os
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from clip_tool import media, weights
from clip_tool.fusion import ClipCandidate, QueryResult, fuse
from clip_tool.queries import (
    CUSTOM_QUERY_ID,
    CUSTOM_QUERY_WEIGHT,
    VIRALITY_QUERIES,
    ViralityQuery,
)

ProgressCb = Optional[Callable[[float, str], None]]

# Output modes
MODE_VERTICAL = "vertical"
MODE_ORIGINAL = "original"
MODE_TIMESTAMPS = "timestamps"


@dataclass
class ShortsResult:
    clips: List[ClipCandidate]
    clip_files: Dict[str, List[Path]]  # mode -> list of file paths (index-aligned with clips)
    saliency_curve: np.ndarray
    clip_len: float
    duration: float
    workdir: Path
    source_video: Path

    def zip_path(self) -> Optional[Path]:
        """Bundle every produced clip into a single ZIP; None if no files."""
        files = [f for fs in self.clip_files.values() for f in fs]
        if not files:
            return None
        zpath = self.workdir / "shorts_clips.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as zf:
            for f in files:
                zf.write(f, arcname=f.name)
        return zpath


class ShortsPipeline:
    def __init__(self, device: str = "auto", feature: Optional[str] = None,
                 weights_dir: Path = weights.DEFAULT_WEIGHTS_DIR):
        import torch  # imported lazily so fusion tests don't need torch
        from lighthouse.models import CGDETRPredictor

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.feature = feature or weights.feature_name()

        ckpt = weights.ensure_checkpoint(weights_dir, self.feature)
        slowfast_path = None
        if self.feature.startswith("clip_slowfast"):
            slowfast_path = str(weights.ensure_slowfast(weights_dir))

        self.model = CGDETRPredictor(
            str(ckpt), device=device, feature_name=self.feature,
            slowfast_path=slowfast_path, pann_path=None,
        )
        self.clip_len: float = float(self.model._vision_encoder._clip_len)
        # cache: (abspath, mtime) -> list[(chunk_start, encoded_video, saliency_len)]
        self._encode_cache: Dict[Tuple[str, float], List[Tuple[float, dict]]] = {}

    # -- encoding (cached) --------------------------------------------------- #
    def _encode_chunks(self, chunks: List[media.Chunk], progress_cb: ProgressCb
                       ) -> List[Tuple[float, dict]]:
        encoded: List[Tuple[float, dict]] = []
        n = len(chunks)
        for i, ch in enumerate(chunks):
            key = (str(ch.path.resolve()), ch.path.stat().st_mtime)
            if key in self._encode_cache:
                enc = self._encode_cache[key]
            else:
                enc = self.model.encode_video(str(ch.path))
                self._encode_cache[key] = enc
            encoded.append((ch.start, enc))
            if progress_cb:
                progress_cb(0.20 + 0.55 * (i + 1) / n, f"Analysiere Chunk {i+1}/{n} ...")
        return encoded

    # -- main entry ---------------------------------------------------------- #
    def run(
        self,
        source: str,
        *,
        queries: Optional[List[ViralityQuery]] = None,
        custom_query: Optional[str] = None,
        min_clip: float = 15.0,
        max_clip: float = 60.0,
        top_k: int = 5,
        outputs: Optional[Set[str]] = None,
        progress_cb: ProgressCb = None,
    ) -> ShortsResult:
        if queries is None:
            queries = list(VIRALITY_QUERIES)
        outputs = outputs or {MODE_VERTICAL, MODE_TIMESTAMPS}
        if not queries and not (custom_query and custom_query.strip()):
            raise ValueError("Mindestens eine Viralitäts-Kategorie oder eine eigene Suche wählen.")

        workdir = Path(tempfile.mkdtemp(prefix="clip_tool_"))

        # 1. resolve source (URL or local path)
        if _looks_like_url(source):
            if progress_cb:
                progress_cb(0.03, "Lade YouTube-Video ...")
            src_video = media.download_youtube(source, workdir, progress_cb=progress_cb)
        else:
            src_video = Path(source)
            if not src_video.exists():
                raise media.MediaError(f"Datei nicht gefunden: {source}")

        duration = media.probe_duration(str(src_video))

        # 2. chunk
        if progress_cb:
            progress_cb(0.10, "Bereite Video vor ...")
        chunks = media.extract_chunks(src_video, workdir, progress_cb=progress_cb)

        # 3. encode once per chunk, then predict every query against each encoding
        encoded = self._encode_chunks(chunks, progress_cb)

        query_list: List[Tuple[str, str, float]] = [
            (q.id, q.query_en, q.weight) for q in queries
        ]
        if custom_query and custom_query.strip():
            query_list.append((CUSTOM_QUERY_ID, custom_query.strip(), CUSTOM_QUERY_WEIGHT))

        results: List[QueryResult] = []
        for chunk_start, enc in encoded:
            for qid, qtext, qweight in query_list:
                pred = self.model.predict(qtext, enc)
                if pred is None:
                    continue
                windows = [
                    (float(w[0]) + chunk_start, float(w[1]) + chunk_start, float(w[2]))
                    for w in pred["pred_relevant_windows"]
                ]
                saliency = np.asarray(pred["pred_saliency_scores"], dtype=np.float64)
                results.append(QueryResult(
                    query_id=qid, weight=qweight, windows=windows,
                    saliency=saliency, chunk_start=chunk_start,
                ))

        # 4. fuse
        if progress_cb:
            progress_cb(0.86, "Bewerte Momente ...")
        clips, curve = fuse(results, duration, self.clip_len, min_clip, max_clip, top_k)

        # 5. cut clips per selected output mode
        clip_files: Dict[str, List[Path]] = {}
        if MODE_VERTICAL in outputs:
            clip_files[MODE_VERTICAL] = []
        if MODE_ORIGINAL in outputs:
            clip_files[MODE_ORIGINAL] = []

        cut_modes = [m for m in (MODE_VERTICAL, MODE_ORIGINAL) if m in outputs]
        total = max(1, len(clips) * max(1, len(cut_modes)))
        done = 0
        for idx, clip in enumerate(clips):
            for mode in cut_modes:
                vertical = mode == MODE_VERTICAL
                suffix = "916" if vertical else "orig"
                out = workdir / f"clip_{idx+1:02d}_{suffix}.mp4"
                media.cut_clip(src_video, clip.start, clip.end, out, vertical=vertical)
                clip_files[mode].append(out)
                done += 1
                if progress_cb:
                    progress_cb(0.90 + 0.10 * done / total, f"Schneide Clip {done}/{total} ...")

        if progress_cb:
            progress_cb(1.0, "Fertig!")

        return ShortsResult(
            clips=clips, clip_files=clip_files, saliency_curve=curve,
            clip_len=self.clip_len, duration=duration, workdir=workdir,
            source_video=src_video,
        )


def _looks_like_url(s: str) -> bool:
    return s.strip().lower().startswith(("http://", "https://", "www."))


def format_timestamp(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:d}:{s:02d}"

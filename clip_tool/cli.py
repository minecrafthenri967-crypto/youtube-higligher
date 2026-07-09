"""Headless CLI for the Shorts Finder pipeline.

Example:
    python -m clip_tool.cli api_example/RoripwjYFp8_60.0_210.0.mp4 --modes timestamps
    python -m clip_tool.cli "https://youtu.be/XXXX" --modes vertical,original --out out/
"""

import argparse
import shutil
import sys
from pathlib import Path

from clip_tool.pipeline import (
    MODE_ORIGINAL,
    MODE_TIMESTAMPS,
    MODE_VERTICAL,
    ShortsPipeline,
    format_timestamp,
)
from clip_tool.queries import VIRALITY_QUERIES, label_for


def _progress(frac: float, msg: str) -> None:
    print(f"[{frac*100:5.1f}%] {msg}", file=sys.stderr)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Finde virale Clips für TikTok/Reels.")
    p.add_argument("source", help="YouTube-URL oder Pfad zu einer Videodatei")
    p.add_argument("--query", default=None, help="Optionale eigene Suchanfrage (auf Englisch)")
    p.add_argument("--min", type=float, default=15.0, dest="min_clip", help="Min. Cliplänge (s)")
    p.add_argument("--max", type=float, default=60.0, dest="max_clip", help="Max. Cliplänge (s)")
    p.add_argument("--top-k", type=int, default=5, help="Anzahl Clips")
    p.add_argument("--modes", default="timestamps",
                   help="Kommagetrennt: vertical,original,timestamps")
    p.add_argument("--out", default="clip_tool_out", help="Ausgabeordner für Clips")
    p.add_argument("--categories", default=None,
                   help="Kommagetrennte Query-IDs (Standard: alle)")
    args = p.parse_args(argv)

    modes = {m.strip() for m in args.modes.split(",") if m.strip()}
    valid = {MODE_VERTICAL, MODE_ORIGINAL, MODE_TIMESTAMPS}
    if not modes <= valid:
        p.error(f"Ungültige Modi: {modes - valid}. Erlaubt: {valid}")

    queries = list(VIRALITY_QUERIES)
    if args.categories:
        wanted = {c.strip() for c in args.categories.split(",")}
        queries = [q for q in queries if q.id in wanted]

    pipe = ShortsPipeline()
    result = pipe.run(
        args.source,
        queries=queries,
        custom_query=args.query,
        min_clip=args.min_clip,
        max_clip=args.max_clip,
        top_k=args.top_k,
        outputs=modes,
        progress_cb=_progress,
    )

    print(f"\nVideodauer: {format_timestamp(result.duration)}  |  {len(result.clips)} Clips gefunden\n")
    print(f"{'#':>2}  {'Start':>8}  {'Ende':>8}  {'Dauer':>6}  {'Score':>6}  Kategorien")
    print("-" * 70)
    for i, c in enumerate(result.clips, 1):
        cats = ", ".join(f"{label_for(qid)} ({val:.2f})" for qid, val in c.top_queries)
        print(f"{i:>2}  {format_timestamp(c.start):>8}  {format_timestamp(c.end):>8}  "
              f"{c.duration:>5.1f}s  {c.score:>6.3f}  {cats}")

    # copy produced clips to the output dir
    if modes & {MODE_VERTICAL, MODE_ORIGINAL}:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        copied = 0
        for files in result.clip_files.values():
            for f in files:
                shutil.copy2(f, out_dir / f.name)
                copied += 1
        print(f"\n{copied} Clip-Datei(en) gespeichert in: {out_dir.resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

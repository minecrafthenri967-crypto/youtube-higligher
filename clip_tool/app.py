"""Gradio web UI for the Shorts Finder tool (German labels).

Run:  python clip_tool/app.py
"""

import os
import traceback
from pathlib import Path
from typing import List

import pandas as pd
import gradio as gr

from clip_tool.pipeline import (
    MODE_ORIGINAL,
    MODE_TIMESTAMPS,
    MODE_VERTICAL,
    ShortsPipeline,
    format_timestamp,
)
from clip_tool.queries import VIRALITY_QUERIES, label_for

MAX_CLIPS = 10  # number of pre-created video slots in the results column

# Output checkbox labels <-> internal mode ids
OUTPUT_CHOICES = {
    "9:16-Clips für TikTok/Reels": MODE_VERTICAL,
    "Clips im Originalformat": MODE_ORIGINAL,
    "Nur Zeitstempel-Liste": MODE_TIMESTAMPS,
}
DEFAULT_OUTPUTS = ["9:16-Clips für TikTok/Reels", "Nur Zeitstempel-Liste"]

CATEGORY_LABELS = [q.label_de for q in VIRALITY_QUERIES]
LABEL_TO_QUERY = {q.label_de: q for q in VIRALITY_QUERIES}

# The model is loaded lazily on the first request (downloading the checkpoint
# on first run) so the UI can start immediately and be built for testing.
_PIPELINE = None


def get_pipeline() -> ShortsPipeline:
    global _PIPELINE
    if _PIPELINE is None:
        print("[clip_tool] Lade Modell ... (beim ersten Start wird der Checkpoint heruntergeladen)")
        _PIPELINE = ShortsPipeline()
        print(f"[clip_tool] Modell bereit (device={_PIPELINE.device}, feature={_PIPELINE.feature}).")
    return _PIPELINE


def _toggle_input(mode: str):
    is_url = mode == "YouTube-Link"
    return gr.update(visible=is_url), gr.update(visible=not is_url)


def find_clips(
    input_mode, youtube_url, video_file, custom_query,
    output_labels, categories, min_clip, max_clip, top_k,
    progress=gr.Progress(),
):
    # resolve source
    if input_mode == "YouTube-Link":
        source = (youtube_url or "").strip()
        if not source:
            raise gr.Error("Bitte einen YouTube-Link eingeben.")
    else:
        if not video_file:
            raise gr.Error("Bitte eine Videodatei hochladen.")
        source = video_file

    if max_clip <= min_clip:
        raise gr.Error("Die maximale Cliplänge muss größer als die minimale sein.")

    outputs = {OUTPUT_CHOICES[l] for l in output_labels} if output_labels else set()
    if not outputs:
        raise gr.Error("Bitte mindestens eine Ausgabeoption wählen.")

    selected_queries = [LABEL_TO_QUERY[l] for l in categories] if categories else []
    if not selected_queries and not (custom_query or "").strip():
        raise gr.Error("Bitte mindestens eine Kategorie oder eine eigene Suche wählen.")

    def _cb(frac, msg):
        progress(min(max(frac, 0.0), 1.0), desc=msg)

    try:
        result = get_pipeline().run(
            source,
            queries=selected_queries,
            custom_query=custom_query,
            min_clip=float(min_clip),
            max_clip=float(max_clip),
            top_k=int(top_k),
            outputs=outputs,
            progress_cb=_cb,
        )
    except Exception as e:  # noqa: BLE001 - surface a clean message in the UI
        traceback.print_exc()
        raise gr.Error(str(e))

    # ranking table
    rows = []
    for i, c in enumerate(result.clips, 1):
        cats = ", ".join(f"{label_for(qid)}" for qid, _ in c.top_queries[:2])
        rows.append([i, format_timestamp(c.start), format_timestamp(c.end),
                     f"{c.duration:.0f}s", f"{c.score:.3f}", cats])
    df = pd.DataFrame(rows, columns=["#", "Start", "Ende", "Dauer", "Score", "Kategorien"])

    # saliency curve
    curve = result.saliency_curve
    seconds = [result.clip_len * i for i in range(len(curve))]
    curve_df = pd.DataFrame({"Sekunde": seconds, "Viralität": list(curve)})

    # which clip files to preview (prefer vertical, else original)
    preview_files: List[str] = []
    if MODE_VERTICAL in result.clip_files:
        preview_files = [str(p) for p in result.clip_files[MODE_VERTICAL]]
    elif MODE_ORIGINAL in result.clip_files:
        preview_files = [str(p) for p in result.clip_files[MODE_ORIGINAL]]

    video_updates = []
    for i in range(MAX_CLIPS):
        if i < len(preview_files):
            video_updates.append(gr.update(value=preview_files[i], visible=True,
                                           label=f"Clip {i+1}"))
        else:
            video_updates.append(gr.update(value=None, visible=False))

    zip_path = result.zip_path()
    zip_update = gr.update(value=str(zip_path), visible=zip_path is not None)

    line = gr.LinePlot(value=curve_df, x="Sekunde", y="Viralität", visible=True,
                       height=220, title="Viralitäts-Kurve")

    status = f"✅ {len(result.clips)} Clips gefunden (Videodauer {format_timestamp(result.duration)})."
    return [status, df, line, zip_update] + video_updates


def build_demo():
    with gr.Blocks(title="Shorts Finder") as demo:
        gr.Markdown(
            "# 🎬 Shorts Finder — virale Momente für TikTok & Reels\n"
            "Füge einen **YouTube-Link** ein oder lade eine **Videodatei** hoch. "
            "Das Tool findet automatisch die besten Momente für kurze Clips."
        )
        with gr.Row():
            # ---- inputs ---------------------------------------------------- #
            with gr.Column(scale=1):
                with gr.Group():
                    gr.Markdown("## 1. Video")
                    input_mode = gr.Radio(
                        ["YouTube-Link", "Datei hochladen"],
                        value="YouTube-Link", label="Quelle",
                    )
                    youtube_url = gr.Textbox(
                        label="YouTube-URL", placeholder="https://www.youtube.com/watch?v=...",
                        visible=True,
                    )
                    video_file = gr.Video(label="Video-Datei", visible=False)

                with gr.Group():
                    gr.Markdown("## 2. Suche (optional)")
                    custom_query = gr.Textbox(
                        label="Eigene Suchanfrage (auf Englisch)",
                        placeholder="z. B. 'a goal is scored' — leer lassen für Automatik",
                    )

                with gr.Group():
                    gr.Markdown("## 3. Ausgabe")
                    output_labels = gr.CheckboxGroup(
                        choices=list(OUTPUT_CHOICES.keys()),
                        value=DEFAULT_OUTPUTS, label="Was möchtest du erhalten?",
                    )

                with gr.Group():
                    gr.Markdown("## 4. Cliplänge")
                    min_clip = gr.Slider(5, 60, value=15, step=1, label="Min. Cliplänge (s)")
                    max_clip = gr.Slider(15, 90, value=60, step=1, label="Max. Cliplänge (s)")
                    top_k = gr.Slider(1, MAX_CLIPS, value=5, step=1, label="Anzahl Clips")

                with gr.Accordion("Erweitert — Viralitäts-Kategorien", open=False):
                    categories = gr.CheckboxGroup(
                        choices=CATEGORY_LABELS, value=CATEGORY_LABELS,
                        label="Welche Momente sollen gesucht werden?",
                    )

                run_btn = gr.Button("Virale Momente finden 🚀", variant="primary")

            # ---- results --------------------------------------------------- #
            with gr.Column(scale=1):
                status = gr.Markdown("")
                gr.Markdown("## Rangliste")
                table = gr.Dataframe(
                    headers=["#", "Start", "Ende", "Dauer", "Score", "Kategorien"],
                    value=[], interactive=False, wrap=True,
                )
                line = gr.LinePlot(value=pd.DataFrame({"Sekunde": [], "Viralität": []}),
                                   x="Sekunde", y="Viralität", visible=False)
                gr.Markdown("## Clips")
                clip_videos = [gr.Video(visible=False) for _ in range(MAX_CLIPS)]
                zip_file = gr.File(label="Alle Clips als ZIP herunterladen", visible=False)

        input_mode.change(_toggle_input, inputs=[input_mode],
                          outputs=[youtube_url, video_file])

        run_btn.click(
            find_clips,
            inputs=[input_mode, youtube_url, video_file, custom_query,
                    output_labels, categories, min_clip, max_clip, top_k],
            outputs=[status, table, line, zip_file] + clip_videos,
        )
    return demo


if __name__ == "__main__":
    demo = build_demo()
    launch_kwargs = dict(
        server_name=os.environ.get("CLIP_TOOL_HOST", "127.0.0.1"),
        server_port=int(os.environ.get("CLIP_TOOL_PORT", "7860")),
        share=os.environ.get("CLIP_TOOL_SHARE", "0") == "1",
    )
    # Gradio 6 moved `theme` to launch(); older versions accept it on Blocks.
    try:
        demo.launch(theme=gr.themes.Soft(), **launch_kwargs)
    except TypeError:
        demo.launch(**launch_kwargs)

# 🎬 Shorts Finder — virale Clips aus Videos

Ein Tool auf Basis von [Lighthouse](../README.md), das aus einem **YouTube-Link**
oder einer **hochgeladenen Videodatei** automatisch die besten Momente für
**TikTok-Shorts** und **Instagram-Reels** findet.

Die Erkennung nutzt Lighthouse (CG-DETR, Moment Retrieval & Highlight Detection):
Ein Satz eingebauter „Viralitäts-Queries" (lustige, überraschende, emotionale,
actionreiche Momente …) wird gegen das Video laufen gelassen und die Scores
werden zu einer gemeinsamen Viralitäts-Rangliste fusioniert. Zusätzlich kannst
du eine **eigene Suchanfrage** (auf Englisch) angeben.

## Funktionen

- **Eingabe:** YouTube-Link *oder* lokale Videodatei
- **Automatische Erkennung** + optionale eigene Suchanfrage
- **Ausgabe wählbar** (Checkboxen):
  - fertige **9:16-Clips** (1080×1920, zentrierter Crop) für TikTok/Reels
  - Clips im **Originalformat**
  - nur die **Zeitstempel-Rangliste** mit Scores
- **Cliplänge flexibel** einstellbar (Standard 15–60 s)
- **Web-UI** (Gradio, deutsch) und **CLI**

## Installation

```bash
# 1. ffmpeg (systemweit) – wird für Frame-Extraktion und Schnitt gebraucht
apt-get install -y ffmpeg          # Ubuntu/Debian

# 2. PyTorch (CPU-Version reicht; GPU beschleunigt die Analyse)
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0

# 3. Lighthouse + Abhängigkeiten (aus dem Repo-Wurzelverzeichnis)
pip install -e .

# 4. yt-dlp für YouTube-Downloads
pip install -r clip_tool/requirements.txt
```

Der Modell-Checkpoint (`clip_cg_detr_qvhighlight.ckpt`, ~1 GB) wird beim ersten
Start automatisch nach `clip_tool/weights/` heruntergeladen.

## Web-Oberfläche

```bash
python clip_tool/app.py
```

Dann im Browser `http://127.0.0.1:7860` öffnen. Quelle wählen (Link/Upload),
Ausgabeformate anklicken, Cliplänge einstellen und **„Virale Momente finden"**
klicken. Ergebnis: Rangliste, Viralitäts-Kurve, Clip-Vorschauen und ein
ZIP-Download aller Clips.

## Kommandozeile

```bash
# nur Zeitstempel-Rangliste ausgeben
python -m clip_tool.cli api_example/RoripwjYFp8_60.0_210.0.mp4 --modes timestamps

# 9:16- und Original-Clips schneiden, eigene Suche, Top 3
python -m clip_tool.cli "https://youtu.be/XXXX" \
    --modes vertical,original --query "a goal is scored" --top-k 3 --out clips/

# Cliplänge anpassen
python -m clip_tool.cli video.mp4 --min 20 --max 45 --modes vertical
```

Optionen: `--query`, `--min`/`--max` (Cliplänge s), `--top-k`, `--modes`
(`vertical,original,timestamps`), `--categories` (Query-IDs), `--out`.

## Wie es funktioniert

1. **Quelle auflösen** – YouTube via yt-dlp herunterladen oder lokale Datei nutzen.
2. **Chunking** – Lighthouse-Modelle verarbeiten max. 150 s am Stück. Längere
   Videos werden in überlappende Chunks (140 s, 20 s Überlappung) zerlegt und
   klein transkodiert (360p/4 fps – der Encoder liest ohnehin nur ~0,5 fps @224px).
3. **Encoding + Prediction** – jeder Chunk wird einmal encodiert, dann laufen
   alle Viralitäts-Queries dagegen (Prediction ist billig).
4. **Score-Fusion** (`fusion.py`) – pro Query eine globale Saliency-Kurve,
   min-max-normalisiert (Logits sind nur *innerhalb* einer Query vergleichbar),
   gewichtet zu einer Gesamtkurve fusioniert; Kandidaten-Fenster werden auf die
   gewünschte Cliplänge expandiert/beschnitten und per NMS dedupliziert.
5. **Schnitt** – ffmpeg schneitet framegenau aus dem Original; 9:16 per
   `crop`+`scale`-Filter.

## Konfiguration (Umgebungsvariablen)

| Variable | Standard | Bedeutung |
|---|---|---|
| `CLIP_TOOL_FEATURE` | `clip` | Feature-Set. `clip` = CPU-tauglich; `clip_slowfast` = genauer, braucht GPU + SlowFast-Gewichte |
| `CLIP_TOOL_MAX_DURATION` | `1800` | Maximale Videolänge in Sekunden (Standard 30 min) |
| `CLIP_TOOL_HOST` / `CLIP_TOOL_PORT` | `127.0.0.1` / `7860` | Adresse der Web-UI |

## Leistung / Hinweise

- **CPU:** Mit `clip`-Features ist die Analyse auf CPU nutzbar, aber langsam.
  Grobe Größenordnung: pro 140-s-Chunk einige zehn Sekunden bis wenige Minuten
  Encoding (hardwareabhängig). Für lange Videos lohnt sich eine GPU.
- **Re-Runs** mit anderen Slidern/Queries auf demselben Video überspringen
  Download und Encoding (In-Process-Cache).
- Die „Viralität" ist eine Heuristik auf Basis der QVHighlights-Domäne
  (Vlogs/News). Die Kategorie-Spalte zeigt, *warum* ein Clip gewählt wurde –
  so lässt sich das Query-Set in `queries.py` leicht anpassen.
- Kommt kein YouTube-Download zustande (Bot-Erkennung o. Ä.), funktioniert der
  Upload-Pfad immer.

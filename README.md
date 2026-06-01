# TT Coach Analysis PoC

A small Flask web app for table-tennis video analysis from a YouTube link.

The PoC resolves a playable YouTube stream, samples frames directly from that stream, runs Ultralytics YOLO, writes an annotated result video, and reports first-pass match signals such as player detections, ball visibility, rough ball speed, tracking gaps, and direction changes.

## Run

```bash
cd /media/soumik/18D07164D07148D0/CODE/Python/TT-Coach
source tt_env/bin/activate
cd tt_player_ident
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>.

## Model

The default model is `yolo12n.pt`. Override it in the UI or with:

```bash
TT_MODEL=/path/to/custom-table-tennis-model.pt python app.py
```

## GPU

The app uses CUDA automatically when PyTorch can initialize it. You can force a device from the shell:

```bash
TT_DEVICE=0 python app.py
```

Use `TT_DEVICE=cpu` to force CPU. If CUDA is not available, check that your NVIDIA driver is compatible with the installed PyTorch CUDA build.

For stronger table-tennis analysis, train custom classes for `ball`, `table`, `paddle`, `player`, and table-line geometry. Generic COCO models can detect people and sometimes the ball/racket/table, but they are not specialized for fast table-tennis rallies.

## Streaming note

The source YouTube video is not saved locally. `yt-dlp` is used only to resolve a temporary direct media URL, then OpenCV reads frames from that URL. The annotated output video is still saved under `static/outputs/` so the browser can play the analysis result.

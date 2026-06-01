from __future__ import annotations

import json
import math
import os
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import torch
from flask import Flask, jsonify, render_template, request
from ultralytics import YOLO
from yt_dlp import YoutubeDL


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "static" / "outputs"
DEFAULT_MODEL = os.getenv("TT_MODEL", "yolo12n.pt")
DEFAULT_DEVICE = os.getenv("TT_DEVICE") or ("0" if torch.cuda.is_available() else "cpu")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)


@dataclass
class Job:
    id: str
    url: str
    model_name: str
    device: str
    sample_rate: float
    max_seconds: int
    status: str = "queued"
    progress: int = 0
    message: str = "Waiting to start"
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)


jobs: dict[str, Job] = {}
jobs_lock = threading.Lock()
model_cache: dict[str, YOLO] = {}
model_lock = threading.Lock()

COCO_NAMES = {
    0: "person",
    32: "sports ball",
    38: "tennis racket",
    60: "dining table",
}


def set_job(job_id: str, **updates: Any) -> None:
    with jobs_lock:
        job = jobs[job_id]
        for key, value in updates.items():
            setattr(job, key, value)


def get_model(model_name: str) -> YOLO:
    with model_lock:
        if model_name not in model_cache:
            try:
                model_cache[model_name] = YOLO(model_name)
            except RuntimeError as exc:
                if "PytorchStreamReader failed reading zip archive" not in str(exc):
                    raise
                model_path = Path(model_name)
                if model_path.exists() and model_path.suffix == ".pt":
                    model_path.unlink()
                    model_cache[model_name] = YOLO(model_name)
                else:
                    raise RuntimeError(
                        f"Model checkpoint '{model_name}' is corrupted. Delete or replace it, then retry."
                    ) from exc
        return model_cache[model_name]


def describe_device(device: str) -> str:
    if device == "cpu":
        return "CPU"
    if torch.cuda.is_available():
        index = int(device.split(":", 1)[-1]) if ":" in device else int(device)
        return f"CUDA:{index} - {torch.cuda.get_device_name(index)}"
    return device


def resolve_youtube_stream(url: str) -> str:
    options = {
        "format": "b[height<=480][ext=mp4]/best[height<=480]/best",
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    with YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=False)

    stream_url = info.get("url")
    if not stream_url:
        raise RuntimeError("Could not resolve a direct YouTube media stream.")
    return stream_url


def center(box: list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def draw_detection(frame: Any, label: str, box: list[float], color: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def transcode_for_browser(source_path: Path, output_path: Path) -> None:
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(source_path),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(output_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"ffmpeg could not create browser video: {completed.stderr[-800:]}")


def analyze_video(video_source: str, job: Job) -> dict[str, Any]:
    device_label = describe_device(job.device)
    set_job(job.id, status="loading_model", progress=12, message=f"Loading {job.model_name} on {device_label}")
    model = get_model(job.model_name)

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise RuntimeError("OpenCV could not open the YouTube stream.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    duration = frame_count / fps if frame_count else job.max_seconds
    limit_seconds = min(job.max_seconds, max(1, int(duration)))
    max_frames = int(limit_seconds * fps)
    every_n = max(1, int(fps / max(0.2, job.sample_rate)))

    raw_output_path = OUTPUT_DIR / f"{job.id}_analysis_raw.mp4"
    output_name = f"{job.id}_analysis.mp4"
    output_path = OUTPUT_DIR / output_name
    writer = cv2.VideoWriter(
        str(raw_output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        max(1, fps / every_n),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create the output video file.")

    sampled_frames = 0
    player_counts: list[int] = []
    table_counts: list[int] = []
    ball_track: list[dict[str, float]] = []
    last_ball: tuple[float, float] | None = None
    ball_missing_streak = 0
    long_gaps = 0
    direction_changes = 0
    previous_dx: float | None = None
    speeds: list[float] = []

    frame_index = 0
    set_job(job.id, status="analyzing", progress=18, message=f"Running YOLO on {device_label}")

    while frame_index < max_frames:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_index % every_n != 0:
            frame_index += 1
            continue

        timestamp = frame_index / fps
        results = model.predict(frame, conf=0.22, verbose=False, imgsz=960, device=job.device)
        detections: list[dict[str, Any]] = []
        people: list[list[float]] = []
        tables: list[list[float]] = []
        balls: list[list[float]] = []
        rackets: list[list[float]] = []

        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                label = model.names.get(cls_id, COCO_NAMES.get(cls_id, str(cls_id)))
                coords = [float(v) for v in box.xyxy[0].tolist()]
                conf = float(box.conf[0])
                detections.append({"label": label, "confidence": conf, "box": coords})
                if label == "person":
                    people.append(coords)
                elif label == "sports ball":
                    balls.append(coords)
                elif label in {"dining table", "table"}:
                    tables.append(coords)
                elif label in {"tennis racket", "racket"}:
                    rackets.append(coords)

        player_counts.append(len(people))
        table_counts.append(len(tables))

        for person_box in people[:4]:
            draw_detection(frame, "player", person_box, (90, 210, 255))
        for table_box in tables[:2]:
            draw_detection(frame, "table?", table_box, (255, 170, 75))
        for racket_box in rackets[:4]:
            draw_detection(frame, "racket?", racket_box, (160, 120, 255))

        chosen_ball: list[float] | None = None
        if balls:
            if last_ball is None:
                chosen_ball = max(balls, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            else:
                chosen_ball = min(balls, key=lambda b: distance(center(b), last_ball))

        if chosen_ball:
            ball_point = center(chosen_ball)
            draw_detection(frame, "ball", chosen_ball, (80, 255, 120))
            ball_track.append({"t": timestamp, "x": ball_point[0], "y": ball_point[1]})

            if last_ball is not None:
                dt = max(every_n / fps, 0.001)
                dx = ball_point[0] - last_ball[0]
                speed = distance(ball_point, last_ball) / dt
                speeds.append(speed)
                if previous_dx is not None and abs(dx) > 3 and abs(previous_dx) > 3:
                    if (dx > 0) != (previous_dx > 0):
                        direction_changes += 1
                if abs(dx) > 3:
                    previous_dx = dx

            last_ball = ball_point
            ball_missing_streak = 0
        else:
            ball_missing_streak += 1
            if ball_missing_streak == int(max(2, job.sample_rate)):
                long_gaps += 1

        trail = ball_track[-24:]
        for left, right in zip(trail, trail[1:]):
            cv2.line(
                frame,
                (int(left["x"]), int(left["y"])),
                (int(right["x"]), int(right["y"])),
                (80, 255, 120),
                2,
            )

        cv2.putText(frame, f"t={timestamp:05.1f}s", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (250, 250, 250), 2)
        cv2.putText(frame, f"players={len(people)} ball={'yes' if chosen_ball else 'no'}", (18, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (250, 250, 250), 2)

        writer.write(frame)
        sampled_frames += 1
        progress = 18 + int(76 * min(frame_index / max(max_frames, 1), 1))
        set_job(job.id, progress=progress, message=f"Analyzed {sampled_frames} sampled frames")
        frame_index += 1

    cap.release()
    writer.release()

    if sampled_frames == 0:
        raw_output_path.unlink(missing_ok=True)
        raise RuntimeError("No frames were analyzed from the YouTube stream.")

    set_job(job.id, progress=96, message="Preparing browser-playable output video")
    transcode_for_browser(raw_output_path, output_path)
    raw_output_path.unlink(missing_ok=True)

    avg_players = sum(player_counts) / len(player_counts) if player_counts else 0
    avg_tables = sum(table_counts) / len(table_counts) if table_counts else 0
    ball_visibility = len(ball_track) / sampled_frames if sampled_frames else 0
    avg_speed = sum(speeds) / len(speeds) if speeds else 0

    return {
        "video_url": f"/static/outputs/{output_name}",
        "metrics": {
            "sampled_frames": sampled_frames,
            "analyzed_seconds": round(limit_seconds, 2),
            "avg_players_detected": round(avg_players, 2),
            "table_detection_frames": sum(1 for count in table_counts if count > 0),
            "ball_visibility_pct": round(ball_visibility * 100, 1),
            "estimated_ball_speed_px_s": round(avg_speed, 1),
            "rally_direction_changes": direction_changes,
            "ball_tracking_gaps": long_gaps,
            "device": device_label,
        },
        "track": ball_track[-250:],
        "notes": [
            "This PoC uses COCO-style detections from the selected Ultralytics model.",
            "For production table-tennis analysis, train a custom model for ball, table, paddle, player pose, and table lines.",
        ],
    }


def run_job(job_id: str) -> None:
    try:
        with jobs_lock:
            job = jobs[job_id]

        set_job(job_id, status="resolving_stream", progress=4, message="Resolving YouTube stream")
        stream_url = resolve_youtube_stream(job.url)
        result = analyze_video(stream_url, job)
        set_job(job_id, status="complete", progress=100, message="Analysis complete", result=result)
    except Exception as exc:  # noqa: BLE001 - surfaced in the UI for a local PoC.
        set_job(job_id, status="failed", error=str(exc), message="Analysis failed")


@app.get("/")
def index() -> str:
    return render_template("index.html", default_model=DEFAULT_MODEL, default_device=DEFAULT_DEVICE)


@app.post("/api/analyze")
def create_analysis() -> Any:
    payload = request.get_json(force=True)
    youtube_url = (payload.get("url") or "").strip()
    if not youtube_url:
        return jsonify({"error": "YouTube URL is required."}), 400

    model_name = (payload.get("model") or DEFAULT_MODEL).strip()
    device = (payload.get("device") or DEFAULT_DEVICE).strip()
    sample_rate = float(payload.get("sample_rate") or 2)
    max_seconds = int(payload.get("max_seconds") or 90)
    sample_rate = min(max(sample_rate, 0.2), 8)
    max_seconds = min(max(max_seconds, 5), 600)

    job_id = uuid.uuid4().hex[:12]
    job = Job(
        id=job_id,
        url=youtube_url,
        model_name=model_name,
        device=device,
        sample_rate=sample_rate,
        max_seconds=max_seconds,
    )
    with jobs_lock:
        jobs[job_id] = job

    thread = threading.Thread(target=run_job, args=(job_id,), daemon=True)
    thread.start()
    return jsonify({"job_id": job_id})


@app.get("/api/jobs/<job_id>")
def get_job(job_id: str) -> Any:
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            return jsonify({"error": "Job not found."}), 404
        payload = json.loads(json.dumps(job, default=lambda obj: obj.__dict__))
    return jsonify(payload)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)

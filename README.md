# Object Detection in Low-Visibility Environments using YOLO

A real-time, multi-camera person analytics system built on YOLOv8. It reads several live or recorded video streams, detects people, tracks each person with a persistent global ID, filters people by clothing colour, and shows live counts and annotated video on a web dashboard.

> **Project status.** The detection, tracking, colour filtering, backend and dashboard are working. A dedicated low-visibility enhancement stage (CLAHE, dehazing, learned enhancement) is the planned next step and is **not** part of the current pipeline. See [Roadmap](#roadmap).

## Features

- **Multi-camera input.** Reads RTSP cameras, YouTube live streams (resolved with `yt-dlp`) and local video files. One capture thread per camera keeps only the newest frame and reconnects on failure.
- **Person detection.** Ultralytics YOLOv8 restricted to the COCO `person` class, with batched inference across cameras. Supports `.pt`, ONNX and TensorRT (`.engine`) weights.
- **Tracking.** ByteTrack (through `supervision`) links detections within each camera.
- **Global IDs.** An OSNet re-identification model (`torchreid`) turns each person crop into an appearance vector. Cosine similarity against a registry (threshold 0.85) assigns a global ID.
- **Colour filtering.** Pick a clothing colour on the dashboard and only matching people are counted. Uses HSV ranges with CLAHE brightness normalisation.
- **Live dashboard.** FastAPI backend, WebSocket telemetry (occupancy, unique people, target colour count, FPS) and a multi-camera grid view in the browser.
- **CSV analytics export.** Occupancy and unique-ID counts are logged every 5 seconds to `analytics_export_<timestamp>.csv`.
- **Trained colour classifier.** A YOLOv8 classification model was fine-tuned on cropped upper-body images for 8 colours. Training runs and weights are included in `runs/`.

## How it works

```
Cameras / video files
        |
  MultiCameraReader  (one thread per camera, newest frame only)
        |
  YOLODetector       (YOLOv8, person class, batched)
        |
  EventTracker       (ByteTrack per camera + OSNet Re-ID global IDs)
        |
  Colour filter      (HSV + CLAHE on the selected target colour)
        |
  Dashboard collage  ->  FastAPI  ->  WebSocket video + telemetry  ->  Browser
        |
  CSV analytics
```

## Project structure

```
.
├── main.py                 # Entry point: pipeline loop + FastAPI server
├── test_main.py            # Experimental multi-process pipeline prototype
├── config/config.yaml      # Cameras and target colours
├── core/
│   ├── video_stream.py     # Multi-camera reader (threads, yt-dlp, reconnect)
│   ├── detector.py         # YOLOv8 person detector
│   ├── tracker.py          # ByteTrack + OSNet Re-ID global ID manager
│   ├── color_filter.py     # HSV clothing colour filter
│   └── webcam_api.py       # Public webcam discovery helper
├── app/
│   ├── server.py           # FastAPI app, telemetry WebSocket, WHEP proxy
│   └── templates/index.html# Dashboard UI
├── weights/                # YOLOv8n ONNX and TensorRT exports
├── runs/classify/          # Colour classifier training runs and results
├── sample_videos/          # Test clips
└── requirements.txt
```

## Requirements

- Python 3.10 or newer
- An NVIDIA GPU with CUDA (the Re-ID extractor and the YOLO `.pt` model run on `cuda`)
- FFmpeg available on your `PATH`
- [Git LFS](https://git-lfs.com/) to download model weights and sample videos

## Installation

```bash
# 1. Clone and fetch large files (weights, videos)
git lfs install
git clone https://github.com/shivang5405/Object-Detection-in-Low-Visibilty-Environments-usin-YOLO.git
cd Object-Detection-in-Low-Visibilty-Environments-usin-YOLO
git lfs pull

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install PyTorch with CUDA first (pick the command for your CUDA version at pytorch.org)
# 4. Install the remaining dependencies
pip install -r requirements.txt
```

## Configuration

Edit `config/config.yaml` to choose your camera sources:

```yaml
analytics:
  target_colors: ["red", "blue", "green", "black", "white"]

cameras:
  - id: 1
    name: "Jackson Hole Town Square"
    rtsp_url: "https://www.youtube.com/watch?v=gFRtAAmiFbE"   # RTSP URL, YouTube live URL or video file path
    line_zone: [[0, 360], [1280, 360]]                        # counting line (x, y) start and end
```

Use any RTSP URL, YouTube live link or local file path in `rtsp_url`. The model is chosen automatically: `weights/yolov8n.engine` if present, otherwise `weights/yolov8n.onnx`, otherwise `yolov8n.pt`.

## Usage

```bash
python main.py
```

Open **http://localhost:8000** in your browser. Choose a colour in the dashboard to count only people wearing it. The console prints FPS and occupancy every 5 seconds.

## Colour classifier

The classifier was trained with the Ultralytics classify task on cropped upper-body images with 8 classes: black, blue, gray, green, purple, red, white, yellow.

| Metric | Result |
| --- | --- |
| Validation images | 11,966 |
| Top-1 accuracy | 81.2% |
| Top-5 accuracy | about 98.8% |
| Macro precision / recall / F1 | 0.792 / 0.794 / 0.789 |
| Easiest classes | yellow, red, white, black (F1 0.85 to 0.89) |
| Hardest classes | blue, gray, green (F1 0.68 to 0.74) |
| Most common confusion | gray predicted as white (22.1% of gray) |

Training curves, confusion matrices and weights are in `runs/classify/upper_color_classification/`. The live pipeline currently uses the rule-based HSV filter; wiring the trained classifier into the pipeline is on the roadmap.

## System performance

Measured with three concurrent camera streams on an NVIDIA RTX-class GPU with 12 GB of memory:

| Metric | Value |
| --- | --- |
| GPU utilisation | 79% |
| Dedicated GPU memory | 2.0 of 12 GB |
| CPU utilisation | 30% |
| GPU temperature | 64 °C |

## Limitations

- Detection accuracy (mAP) was not measured on the project's own footage.
- Per-camera frame rate and end-to-end latency were not logged during the three-stream test.
- The Re-ID threshold (0.85) was chosen by observation, not tuned on a labelled multi-camera dataset.
- The colour classifier overfits after a few epochs and struggles with grey, white and black, and with blue versus green.
- The system has not yet been tested on dark, hazy or aerial footage.
- The dashboard contains a gender filter control that is a placeholder and is not backed by a model.

## Roadmap

- [ ] Low-visibility enhancement module before detection (gamma correction, CLAHE, dark channel prior, Zero-DCE or AOD-Net)
- [ ] Benchmark on ExDark (night), RTTS (haze) and VisDrone (aerial) datasets
- [ ] Integrate the trained colour classifier into the live pipeline
- [ ] Fine-tune the detector on artificially darkened and fogged images
- [ ] Drone video input with tiled inference for small people
- [ ] Log per-camera FPS and latency; alert when a target colour appears

## Privacy

The system counts people and estimates clothing colour. It does not recognise faces or store identities. Any real deployment should give notice, limit data retention and follow applicable data protection law, such as India's Digital Personal Data Protection Act, 2023.

## Built with

[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), [Supervision](https://github.com/roboflow/supervision) (ByteTrack), [Torchreid](https://github.com/KaiyangZhou/deep-person-reid) (OSNet), [OpenCV](https://opencv.org/), [FastAPI](https://fastapi.tiangolo.com/), [yt-dlp](https://github.com/yt-dlp/yt-dlp), PyTorch.

## Authors

- **Shivang Sharma**, [LinkedIn](https://www.linkedin.com/in/shivang-sharma-7484b034a)

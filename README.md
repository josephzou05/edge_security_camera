# Edge Security Camera

This project turns an NVIDIA Jetson into an AI security camera system that can watch one camera, multiple USB cameras, or network video streams. It saves important events, lets you search them with normal English, and asks an AI model whether something deserves attention.

Example questions this project is designed to answer:

```text
Show me people near the door.
Find someone carrying a package.
Notify me when someone delivers something.
Ignore normal cars passing by.
```

## Big Idea

Most security cameras record video, but they do not understand it.

This project does something different:

1. One or more cameras watch the scene.
2. YOLO detects objects such as people, cars, and bags.
3. The system saves only useful object crops, not every video frame.
4. OpenCLIP turns each crop into a searchable AI embedding.
5. ChromaDB stores those embeddings.
6. A user can search events with natural language.
7. An LLM or vision-language model can describe events or decide whether to notify someone.

Simple version:

```text
Camera or stream
  -> detect objects
  -> save important crops
  -> make them searchable
  -> ask an AI model questions about them
```

## What Makes This Interesting

The project is retrieval-first.

That means the expensive AI model does not run on every single camera frame. Instead, the Jetson does cheaper object detection first, stores only meaningful events, and uses the LLM/VLM only when needed.

This is better for edge hardware because it saves compute, power, and time.

## Hardware Used

This project was designed for:

- NVIDIA Jetson Orin Nano 8GB
- Ubuntu 22.04 / JetPack environment
- USB webcam, originally a Logitech webcam
- External SSD mounted at `/ssd`

Recommended:

- Jetson Orin Nano 8GB or better
- One or more reliable USB webcams, IP cameras, RTSP streams, or video files
- SSD for storing crops, benchmarks, and ChromaDB data
- Internet connection during setup
- Optional second computer if you want to run the LLM somewhere other than the Jetson

## Software Used

Core software:

- Python
- OpenCV
- YOLO11n TensorRT engine
- OpenCLIP ViT-B/32
- ChromaDB
- Ollama
- Configurable LLM/VLM backend

Default AI model:

```text
qwen3.5:2b
```

The model can be changed. See the "Changing the AI Model" section below.

## Project Files

Important files:

```text
main.py                         runs the live camera pipeline
configs/default.json            main settings file
scripts/query.py                search saved events with English
scripts/agent.py                decide notify vs ignore
scripts/benchmark_summary.py    summarize benchmark results
src/embedding.py                OpenCLIP embeddings
src/vectordb.py                 ChromaDB storage/search
src/triggers.py                 decides which detections get saved
src/llm.py                      place to plug in different LLMs
src/ollama_client.py            default Ollama client
crops/                          saved object images
benchmarks/                     benchmark CSV files
models/                         YOLO model files
```

## Camera And Stream Setup

The project supports multiple video sources.

Supported source types:

- USB camera, such as `0` or `1`
- RTSP stream, such as an IP camera
- HTTP video stream, if OpenCV can open it
- Video file path, useful for testing

All cameras and streams are listed in:

```text
configs/default.json
```

Default single-camera setup:

```json
"streams": [
  {
    "id": "front_door",
    "name": "Front Door",
    "source": 0,
    "width": 1280,
    "height": 720,
    "enabled": true
  }
]
```

Example with two USB cameras:

```json
"streams": [
  {
    "id": "front_door",
    "name": "Front Door",
    "source": 0,
    "width": 1280,
    "height": 720,
    "enabled": true
  },
  {
    "id": "garage",
    "name": "Garage",
    "source": 1,
    "width": 1280,
    "height": 720,
    "enabled": true
  }
]
```

Example with a network camera:

```json
"streams": [
  {
    "id": "driveway",
    "name": "Driveway",
    "source": "rtsp://username:password@192.168.1.25:554/stream1",
    "width": 1280,
    "height": 720,
    "enabled": true
  }
]
```

Example with a saved video file:

```json
"streams": [
  {
    "id": "test_video",
    "name": "Test Video",
    "source": "videos/test_driveway.mp4",
    "width": 1280,
    "height": 720,
    "enabled": true
  }
]
```

Each saved event includes the camera ID and camera name, so later searches can tell which camera saw the object.

## What This Repository Does Not Include

Some large or machine-specific files are not included in GitHub.

You still need:

- A YOLO TensorRT engine file at:

```text
models/yolo11n.engine
```

- A working Jetson Python environment
- At least one connected camera or reachable stream
- Ollama installed if using the default LLM provider
- The model pulled through Ollama

## Jetson Setup

Clone the repository on the Jetson:

```bash
git clone <your-github-repo-url>
cd edge_security_camera
```

Create a Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install Python packages:

```bash
pip install -r requirements.txt
```

To see USB camera devices on the Jetson:

```bash
ls /dev/video*
```

Usually:

```text
/dev/video0 means source 0
/dev/video1 means source 1
```

Put the YOLO TensorRT engine here:

```text
models/yolo11n.engine
```

If your model file has a different name or location, edit:

```text
configs/default.json
```

and change:

```json
"model_path": "models/yolo11n.engine"
```

## Ollama Setup

Install Ollama on the Jetson or on another computer.

Pull the default model:

```bash
ollama pull qwen3.5:2b
```

Make sure Ollama is running:

```bash
ollama serve
```

If Ollama is running on the Jetson, keep this in `configs/default.json`:

```json
"llm": {
  "provider": "ollama",
  "host": "http://localhost:11434",
  "model": "qwen3.5:2b",
  "timeout_seconds": 180
}
```

If Ollama is running on another machine, change `host` to that machine's IP address:

```json
"host": "http://192.168.1.50:11434"
```

## Run The Camera

Start the live pipeline:

```bash
python main.py --config configs/default.json
```

For a short test run:

```bash
python main.py --max-frames 100
```

When any enabled camera or stream sees an important object, the project will:

1. Save a crop into `crops/`
2. Create an embedding
3. Store the event in ChromaDB
4. Write benchmark data to `benchmarks/runtime.csv`

Crop filenames include the stream ID:

```text
2026-07-18_12-45-12_front_door_frame210_person.jpg
```

## Search Saved Events

After events have been saved, search them with English:

```bash
python scripts/query.py "person with a package" --top-k 5
```

Another example:

```bash
python scripts/query.py "car in the driveway" --top-k 5
```

Search only one camera by using its stream ID:

```bash
python scripts/query.py "person with a package" --camera-id front_door --top-k 5
```

This script:

1. Converts your text query into an embedding
2. Searches ChromaDB
3. Finds similar saved image crops
4. Asks the configured AI model to describe the result
5. Writes benchmark data to `benchmarks/query.csv`

The printed metadata includes the camera ID, camera name, and stream source.

## Run The Agent

The agent checks the latest event and decides whether to notify or ignore.

Example:

```bash
python scripts/agent.py --rule "Notify me when someone delivers a package."
```

Run the agent only on the latest event from one camera:

```bash
python scripts/agent.py --camera-id front_door --rule "Notify me when someone delivers a package."
```

The AI should return JSON like this:

```json
{
  "risk": "low",
  "action": "ignore",
  "reason": "The event does not look like a package delivery."
}
```

Right now, `notify()` and `ignore()` only print messages. They can later be connected to Slack, email, Home Assistant, or another notification system.

The agent writes benchmark data to:

```text
benchmarks/agent.csv
```

## Benchmarks

The project automatically writes benchmark CSV files.

Live camera benchmark:

```text
benchmarks/runtime.csv
```

Query benchmark:

```text
benchmarks/query.csv
```

Agent benchmark:

```text
benchmarks/agent.csv
```

Summarize benchmark results:

```bash
python scripts/benchmark_summary.py benchmarks/runtime.csv
python scripts/benchmark_summary.py benchmarks/query.csv
python scripts/benchmark_summary.py benchmarks/agent.csv
```

Useful metrics include:

- YOLO detection latency
- OpenCLIP embedding latency
- ChromaDB search latency
- LLM/VLM response latency
- Per-stream runtime metadata
- Tokens per second, when the model reports it
- Descriptions per minute
- Decisions per minute

Historical benchmark numbers from the original project:

```text
YOLO latency:          about 33 ms
Embedding latency:     about 380 ms
Semantic search:       about 50 ms
VLM response:          about 75 sec
Qwen throughput:       about 10 tokens/sec
```

## Changing The AI Model

Your manager can benchmark different models without changing the whole project.

The main setting is in:

```text
configs/default.json
```

Change this value:

```json
"model": "qwen3.5:2b"
```

For example:

```json
"model": "llama3.2:3b"
```

Then pull that model:

```bash
ollama pull llama3.2:3b
```

Run the same query again:

```bash
python scripts/query.py "person with a package" --top-k 5
```

Then compare:

```bash
python scripts/benchmark_summary.py benchmarks/query.csv
```

For a clean comparison, delete old benchmark files first:

```bash
rm -f benchmarks/query.csv benchmarks/agent.csv
```

## Adding A Completely Different LLM Provider

All model calls go through:

```text
src/llm.py
```

To add a different provider, such as OpenAI-compatible APIs, llama.cpp, vLLM, TensorRT-LLM, or another internal benchmark service:

1. Add a new client class.
2. Give it a `generate()` method.
3. Return text, elapsed time, tokens/sec if available, and raw model output.
4. Register it in `create_llm_client()`.
5. Change `llm.provider` in `configs/default.json`.

The rest of the project should keep working because `query.py` and `agent.py` already use the shared LLM interface.

## How To Take This Further

Good next steps:

- Add Slack or email notifications
- Add Home Assistant integration
- Add a web dashboard for viewing saved events
- Add a cleanup policy for old crops
- Add a better tracker so the same person is not saved too often
- Add face blurring or privacy filters
- Add multiple cameras
- Add more RTSP/IP camera streams
- Add a remote LLM server for faster responses
- Add support for OpenAI-compatible APIs
- Add a script that benchmarks several models automatically
- Add Docker or systemd so the project starts automatically on boot

## Quick Troubleshooting

If a USB camera does not open:

- Make sure the USB camera is plugged in
- Run `ls /dev/video*`
- Try changing the stream `source` in `configs/default.json` from `0` to `1`

If an RTSP or network stream does not open:

- Make sure the Jetson is on the same network as the camera
- Check the username, password, IP address, and stream path
- Try opening the stream URL with VLC first

If YOLO does not load:

- Make sure this file exists:

```text
models/yolo11n.engine
```

If queries return no results:

- Run `main.py` first so the system has events to search
- Check that images are appearing in `crops/`

If Ollama does not respond:

- Make sure Ollama is running
- Make sure the model has been pulled
- Check the `llm.host` value in `configs/default.json`

If benchmark files are missing:

- Run the matching script first
- `main.py` creates `runtime.csv`
- `query.py` creates `query.csv`
- `agent.py` creates `agent.csv`

## Status

This repository is a reconstruction of the original Jetson edge security camera project based on surviving code, architecture notes, and benchmark descriptions.

It is designed to be understandable, runnable, and extendable, but it may not be byte-for-byte identical to the original lost repository.

# kitcut

A Recut/Descript-style tool to cut silences from videos and edit speech via the transcript.
Transcribes Turkish + English (word-level), auto-cuts silences with configurable intensity,
supports adaptive cutting (tight on speech, gentle on b-roll), transcript-driven editing, and
optional embedded/burned-in subtitles.

> Build is phased. See `.plan/` for the per-phase checklists (local only, gitignored).

## Requirements
- macOS (Apple Silicon), FFmpeg on PATH
- Python 3.12+, Node 20.12+ (`brew install python node ffmpeg`)

## Run

Double-click `kitcut.command`, or:

```bash
make run
```

The first run installs the Python and npm dependencies and builds the interface (a few
minutes); later runs only redo what changed. kitcut then runs as one server on
http://127.0.0.1:8000 and opens it in your browser. Ctrl-C (or closing the window) stops it.

Start a video with **New video from folder…**: pick the folder with the day's clips, check the
list (recording order), press Start. Transcription, cut settings and the clean-up run on the
server, so the browser tab can be closed meanwhile; clips become editable as they finish.

kitcut answers only its own pages on this computer: requests from other sites open in the
same browser are refused. To use it from another device on your network, start it with
`HOST=0.0.0.0 KITCUT_ALLOWED_HOSTS=<this computer's name or address> make run`.

## Develop

`make dev` runs the backend (port 8000, auto-reload) and the Vite dev server (port 5173, hot
reload) together; open http://localhost:5173. `make test` runs both test suites.

## Layout
- `backend/` — FastAPI app (`app/main.py`), transcription/silence/cut/render modules (added per phase)
- `frontend/` — React + TypeScript (Vite) UI
- `media/` — per-project working files (uploads, audio, renders); gitignored
- `models/` — downloaded Whisper models; gitignored

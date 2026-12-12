# kitcut

kitcut turns a folder of raw clips into a finished video. It runs on your own computer, in the
browser. It transcribes the clips, cuts the silences and the dead air, removes repeated takes,
false starts, filler sounds and breaths, and plays the result exactly as it will be exported,
with a list of the cuts worth a second look. Subtitles (Turkish, English or both), memes over
the picture and vertical shorts are made in the same place. What comes out is a Final Cut Pro
project or a rendered video file.

## Requirements

- FFmpeg on the PATH, Python 3.12+, Node 20.12+ (`brew install python node ffmpeg`)
- macOS on Apple Silicon is what it is made for: transcription runs on the GPU (mlx-whisper,
  `large-v3-turbo`). Elsewhere it falls back to faster-whisper on the CPU with the `small`
  model, which is slower and weaker for Turkish.
- For everything Claude does (removing retakes, false starts and fillers; proofreading;
  translation; proposing shorts): [Claude Code](https://claude.com/claude-code), installed and
  signed in. kitcut runs your own `claude` command, so the requests come out of your Claude
  plan and no API key is needed. Without it kitcut still cuts the silences and builds
  subtitles from the transcript as recognised.

## Run

Double-click `kitcut.command`, or:

```bash
make run
```

The first run installs the Python and npm dependencies and builds the interface (a few
minutes); later runs only redo what changed. kitcut then runs as one server on
http://127.0.0.1:8000 and opens it in your browser. Ctrl-C (or closing the window) stops it.

The interface is dark or light with your system; the round button at the right of the header
fixes it to dark or light (a third click follows the system again).

kitcut answers only its own pages on this computer: requests from other sites open in the
same browser are refused. To use it from another device on your network, start it with
`HOST=0.0.0.0 KITCUT_ALLOWED_HOSTS=<this computer's name or address> make run`.

## From a folder to a finished video

1. **New video from folder…** Pick the folder with the day's clips, check the list (recording
   order) and press Start. Everything runs on the server, so the browser tab can be closed
   meanwhile: the clips are transcribed and cut, then proofread, cleaned up (retakes, false
   starts, fillers) and subtitled. The Processing panel shows each clip and each step, and
   what a step did or why it was skipped. A clip without sound (a screen recording, b-roll)
   is kept whole and plays silent.
2. **Review** plays the finished video, frame for frame and sample for sample what the export
   will be. The list on the right has every cut; the ones kitcut is unsure about are marked
   *check*. Select a cut to hear it and fix it: the pause one frame shorter or longer, either
   side a frame earlier or later, the breath kept or removed. *Feel* (Tight, Balanced, Natural)
   and *Breaths* change the whole video. Memes from the library go over the picture at the
   playhead and can be dragged, resized and trimmed. Changes can be undone (⌘Z).
3. **Subtitles** has the proofreading queue (take a correction, leave it, or type the right
   text, one key each), the names kitcut should know (the glossary) and the subtitles
   themselves, in Turkish, Turkish + English or English, shown on the picture as they will be
   burned in. Spoken words and translations can be changed in place.
4. **Shorts** proposes the best moments as vertical clips. Trim them to the frame, choose
   which part of the picture is kept, give them a title, and render one or all of them
   (1080 × 1920, with their subtitles burned in when wanted).
5. **Export**, at the bottom of Review: a Final Cut Pro project (`.fcpxml`, with one rendered
   soundtrack or each clip's own sound, and the subtitles as titles) or a video file (H.264 or
   HEVC, with the subtitles burned in or as `.srt`/`.vtt` files next to it).
6. **Edit** is the timeline and transcript editor for everything else: the order of the
   clips, words removed by hand, the cut settings of a single clip. A clip transcribed again
   there (*Re-transcribe*) starts over with the recogniser's words; *Process changes* under
   the clip list then proofreads it, cleans it up and brings the subtitles up to date. The
   same button runs these steps on a video transcribed before kitcut had them.

Review, Subtitles and Shorts open where they were left: the same moment of the video, the
same cut, the same short.

Exports go to `~/Movies/kitcut/<name of the video>/` (shorts into its `shorts` folder). Files
with the same name there share a timeline. A Final Cut project with each clip's own sound is
cut on whole frames and so runs a little differently from the video: it and the subtitle
files timed for it are named `<name> (clips sound)`.

## The meme library

Sound effects, pictures, GIFs and short videos are kept in a library with tags and a search
(`/` in Review). They get in by **Add files**, by **Add from link…** (direct media links, and
video sites through yt-dlp: what you download is your responsibility) or through the drop
folder, `~/Movies/kitcut memes` unless changed in the panel: files put there join the library
by themselves, and the names of its sub-folders become tags.

## Settings

Environment variables, all optional:

| Variable | What it does |
| --- | --- |
| `KITCUT_LLM=off` | Never call Claude |
| `KITCUT_CLAUDE_BIN` | Path of the `claude` command, when it is not on the PATH |
| `KITCUT_CLAUDE_MODEL` | Model name or alias for Claude; unset: your Claude Code default |
| `KITCUT_CLAUDE_USE_API_KEY=1` | Let `ANTHROPIC_API_KEY` through to `claude` (API billing instead of your plan) |
| `KITCUT_MODEL` | Whisper model (`small`, `medium`, `large-v3`, `large-v3-turbo`, …) |
| `KITCUT_ASR_BACKEND` | `mlx` (default; falls back when mlx-whisper is missing) or `faster-whisper` |
| `KITCUT_EXPORT_DIR` | Where exports are written instead of `~/Movies/kitcut` |
| `KITCUT_MEMES_DIR` | The drop folder of a fresh install |
| `KITCUT_AUDIO_JOBS`, `KITCUT_PROXY_JOBS` | How many clips are analysed / how many preview copies are encoded at once |
| `HOST`, `PORT`, `KITCUT_ALLOWED_HOSTS` | Where the server listens, and the names it answers to |

## Develop

`make dev` runs the backend (port 8000, auto-reload) and the Vite dev server (port 5173, hot
reload) together; open http://localhost:5173. `make test` runs both test suites.

- `backend/` — FastAPI app (`app/main.py`). `app/engine/` analyses the sound, plans the cuts
  and renders the soundtrack and the video from the plan; `planning.py` feeds it from the
  stored video and `fcpxml_plan.py` writes the Final Cut project; `llm.py` is the only place
  that talks to Claude.
- `frontend/` — React + TypeScript (Vite): `src/review`, `src/subtitles`, `src/shorts` and the
  editor in `src/components`.
- `tools/collect_samples.py` — collects small samples of real footage (sound extracts,
  transcripts, Final Cut exports; never the raw video) into a folder of your own, for tuning
  the cuts on real material.
- `tools/fcp_import_kit.py` — writes a small test project to open in Final Cut Pro, with an
  answer sheet about how it imports what kitcut writes.
- `media/` — working files of every clip and video (gitignored); `models/` — downloaded
  Whisper models (gitignored).

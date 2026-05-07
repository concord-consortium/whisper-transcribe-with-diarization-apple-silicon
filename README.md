# whisper-transcribe

Audio transcription with speaker diarization, optimized for Apple Silicon.

- **Transcription:** [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) running Whisper `large-v3` natively on the M-series GPU via Apple's MLX framework.
- **Diarization:** [pyannote-audio](https://github.com/pyannote/pyannote-audio) (`speaker-diarization-3.1`), running on MPS.
- **Approach:** transcribe the whole file once with word-level timestamps → assign each word to a speaker by overlapping with the diarization timeline → group consecutive same-speaker words into output lines → optionally absorb brief sandwich turns into the surrounding speaker.

## Prerequisites

- Apple Silicon Mac (M1 or newer). The MLX backend requires a Metal-capable GPU.
- Python 3.12 from the [python.org installer](https://www.python.org/downloads/release/python-3127/). 3.13+ isn't yet supported by `torch` / `pyannote-audio`.
- [`ffmpeg`](https://ffmpeg.org/) installed via Homebrew (used to transcode inputs to 16 kHz mono WAV before processing):
  ```bash
  /opt/homebrew/bin/brew install ffmpeg
  ```
- A [Hugging Face](https://huggingface.co) account with access granted to:
  - [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
  - [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
  - [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) (required by pyannote.audio 4.x)
- A Hugging Face access token (read-only is sufficient): https://huggingface.co/settings/tokens

> **Why python.org and not Homebrew Python?** Homebrew's `python@3.12` on Intel-path installs (`/usr/local/`) ships a `pyexpat.so` linked against the wrong system libexpat, which breaks `python -m venv`. The python.org installer sidesteps this entirely.

## Setup

```bash
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first run will download:
- The MLX-format Whisper large-v3 weights (~3 GB) into `~/.cache/huggingface/`.
- The pyannote diarization models (a few hundred MB total).

These are cached after first use — subsequent runs do no network I/O.

## Usage

```bash
# Token as argument
python transcribe.py recording.m4a --hf-token hf_yourtoken

# Or token as env var
export HF_TOKEN=hf_yourtoken
python transcribe.py recording.m4a

# Save output to a file
python transcribe.py recording.m4a -o transcript.txt

# Pin the speaker count when you know it (highly recommended for interviews)
python transcribe.py interview.m4a --speakers 2 -o transcript.txt

# Or constrain a range when uncertain
python transcribe.py meeting.m4a --min-speakers 3 --max-speakers 5

# Suppress brief backchannel flips: a 1-2 word interjection from B sandwiched
# between A's continuous speech gets absorbed into A's turn.
python transcribe.py interview.m4a --speakers 2 --ignore-flips 2

# Anchor speaker identity to real voice samples (most reliable fix when
# pyannote's labels keep swapping mid-recording).
python transcribe.py interview.m4a \
  --reference Alice@0:05-0:15 \
  --reference Bob@0:30-0:42 \
  -o transcript.txt

# Real-world example: a known interview between Lynn and Fred where each
# speaks alone in identifiable stretches.
python transcribe.py s43-session4.m4a --speakers 2 -o transcript-ref.txt \
  --reference lynn@0:23-0:27 \
  --reference fred@3:58-4:05
```

> **Tip on `--ignore-flips`:** start with `1` (only single-word sandwich turns get absorbed) and bump up if you still see "yeah"/"right" interruptions you'd rather treat as part of the main speaker's flow. The text isn't lost — it's appended to the surrounding speaker's line.

> **Tip on `--reference`:** find a 5–10 second stretch where each speaker is talking alone (no overlap, minimal background noise), and pass the time range. The script computes a voice embedding for each reference clip, then re-labels every diarization interval by matching it to the closest reference. This anchors speaker labels to actual voice characteristics instead of relying on pyannote's clustering, which can drift across long recordings. Repeat the same name to average multiple sample clips for one speaker. Speaker names appear in the transcript instead of "Speaker 1" / "Speaker 2".

Any audio format `ffmpeg` can read works — the script transcodes to 16 kHz mono WAV in a temp file before processing.

> **Tip:** Passing `--speakers N` (when you know the exact count) typically eliminates a large fraction of misattribution errors compared to letting pyannote auto-detect. For two-person interviews and dialogues, always pass `--speakers 2`.

## Output format

```
[00:03] Speaker 1: Hello, welcome to the meeting.
[00:07] Speaker 2: Thanks for having me.
[01:15] Speaker 1: Let's get started with the agenda.
```

## Performance notes

On an M3 Max with `large-v3`:

| Stage | Approximate time for a 90-min file |
|---|---|
| ffmpeg transcode | ~10 sec |
| pyannote diarization (MPS) | ~3–5 min |
| Whisper transcription (MLX/Metal) | ~5–10 min |

The Whisper engine choice matters a lot here: `faster-whisper` (CTranslate2) only supports CPU/CUDA — no Metal — and would take roughly 30–60 min for the same workload on this machine. `mlx-whisper` is the right answer for Apple Silicon.

## Privacy

Everything runs locally. The Hugging Face token is only used to download the model weights on first run; no audio data is ever sent over the network.

## License

[MIT](LICENSE).

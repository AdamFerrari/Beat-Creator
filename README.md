# Beat Creator

A command-line tool that extracts drum beats from YouTube videos and converts them to MIDI files.

## Features

- Download audio from any YouTube video (via the yt-dlp Python API)
- Isolate the drum stem using **Demucs** source separation
- Detect percussive onsets with **librosa**
- Classify hits as kick / snare / hi-hat via spectral analysis
- Automatic tempo detection
- Output a standard General MIDI percussion file

## Prerequisites

### Required Software

1. **Python 3.10+**
2. **FFmpeg**

### Installing FFmpeg

**macOS:**
```bash
brew install ffmpeg
```

**Ubuntu/Debian:**
```bash
sudo apt-get install ffmpeg
```

**Windows:** Download from [ffmpeg.org](https://ffmpeg.org/download.html) and add to PATH.

## Installation

```bash
git clone <repository-url>
cd Beat-Creator
uv pip install -e .
```

> **Note:** Demucs downloads its model weights (~1 GB) automatically on first run. They are cached afterward.

> **Python 3.14+:** use `uv pip install` (not plain `pip`). A demucs dependency (`lameenc`) has no Python 3.14 wheel; the `pyproject.toml` tells `uv` to skip it, and the `_stubs/` directory provides a runtime shim so demucs can still import cleanly.

## Usage

### Basic Usage

```bash
beat-creator "https://youtube.com/watch?v=VIDEO_ID"
```

This will:
1. Download the audio from the YouTube video using yt-dlp
2. Isolate the drum stem using Demucs
3. Detect and classify drum hits
4. Save a MIDI file named `drumbeat.mid` in the current directory

You can also run the script directly without installing:
```bash
python beat_creator.py "https://youtube.com/watch?v=VIDEO_ID"
```

### Options

```
Usage: beat-creator <youtube-url> [options]

Arguments:
  youtube-url              YouTube video URL

Options:
  -o, --output PATH        Output MIDI file path (default: "drumbeat.mid")
  -k, --keep-audio         Keep downloaded audio file
  -v, --verbose            Show detailed progress
  -h, --help               Display help
```

### Examples

```bash
# Custom output filename
beat-creator "https://youtube.com/watch?v=dQw4w9WgXcQ" -o my-drums.mid

# Keep the downloaded audio file
beat-creator "https://youtube.com/watch?v=dQw4w9WgXcQ" -k

# Verbose output for debugging
beat-creator "https://youtube.com/watch?v=dQw4w9WgXcQ" -v
```

## How It Works

1. **Audio Download** — `yt-dlp` (Python API) downloads audio; FFmpeg converts it to MP3.

2. **Drum Stem Separation** — [Demucs](https://github.com/facebookresearch/demucs) (`htdemucs` model) separates the drum stem from the full mix, giving onset detection a clean signal to work with.

3. **Onset Detection** — `librosa.onset.onset_detect` finds the precise timing of each drum hit in the isolated stem.

4. **Hit Classification** — Each onset is classified by comparing spectral band energy:
   - Low energy (< 250 Hz dominant) → Kick (MIDI 36)
   - Mid energy (250–4000 Hz dominant) → Snare (MIDI 38)
   - High energy (> 4000 Hz dominant) → Closed Hi-Hat (MIDI 42)

5. **MIDI Generation** — `pretty-midi` writes a General MIDI percussion track with correct note numbers and timing.

## Project Structure

```
Beat-Creator/
├── beat_creator.py      # Unified CLI + audio processing pipeline
├── _stubs/
│   └── lameenc.py       # No-op shim for Python 3.14+ (lameenc has no wheel)
├── pyproject.toml       # Python dependencies and entry point
└── README.md
```

## Troubleshooting

### "ffmpeg is not installed"
Install FFmpeg as described in the Prerequisites section and verify with `ffmpeg -version`.

### "Missing dependency"
Install all dependencies:
```bash
pip install yt-dlp demucs librosa pretty-midi
```

Or re-run:
```bash
pip install -e .
```

### "Demucs separation failed"
- Ensure you have enough disk space (~2 GB free) for model weights and temp files.
- Run with `-v` to see the full Demucs output.
- Make sure `ffmpeg` is installed, as Demucs uses it internally.

### "No drum hits detected in the audio"
- The video may not contain acoustic drums.
- Try `-v` for more details.

### Download fails
- Check that the URL is correct and the video is publicly available.
- Run with `-v` for more details.

## License

MIT

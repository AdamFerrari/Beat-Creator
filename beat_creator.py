#!/usr/bin/env python3
"""Beat Creator — extract drum beats from a YouTube video and write a MIDI file.

Pipeline:
  1. yt-dlp downloads audio and ffmpeg converts it to MP3
  2. Demucs isolates the drum stem (htdemucs model)
  3. librosa detects percussive onsets in the drum stem
  4. Spectral band energy classifies each hit (kick / snare / hi-hat)
  5. pretty_midi writes the output MIDI file
"""

import sys
import os
import argparse
import subprocess
import tempfile
import shutil
import traceback
import re
import time
import numpy as np

try:
    import librosa
    import pretty_midi
    import yt_dlp
except ImportError as e:
    print(f"ERROR: Missing dependency — {e}", file=sys.stderr)
    print("\nInstall all dependencies with:", file=sys.stderr)
    print("  pip install yt-dlp demucs librosa pretty-midi", file=sys.stderr)
    sys.exit(1)

# ---------------------------------------------------------------------------
# ANSI colour helpers (no extra deps; guarded by TTY check)
# ---------------------------------------------------------------------------

_USE_COLOR = sys.stdout.isatty()


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _USE_COLOR else text


def blue(t):  return _c("34", t)
def green(t): return _c("32", t)
def red(t):   return _c("31", t)
def gray(t):  return _c("90", t)
def bold(t):  return _c("1",  t)


# ---------------------------------------------------------------------------
# General MIDI percussion constants
# ---------------------------------------------------------------------------

KICK         = 36   # Bass Drum 1
SNARE        = 38   # Acoustic Snare
HIHAT_CLOSED = 42   # Closed Hi-Hat

KICK_HI  = 250    # Hz — below this is kick territory
SNARE_HI = 4000   # Hz — above this is hi-hat territory
VELOCITY = 100    # fixed velocity for all hits
NOTE_DUR = 0.05   # percussive note duration (seconds)


# ---------------------------------------------------------------------------
# Step 1: download audio via yt-dlp Python API
# ---------------------------------------------------------------------------

def download_audio(url: str, dest_mp3: str, verbose: bool) -> None:
    """Download audio from *url* and save as MP3 to *dest_mp3*."""
    # yt-dlp outtmpl needs the path WITHOUT extension so FFmpegExtractAudio
    # can write the final <base>.mp3 after conversion.
    base, _ = os.path.splitext(dest_mp3)
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": base + ".%(ext)s",
        "quiet": not verbose,
        "no_warnings": not verbose,
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "mp3",
            "preferredquality": "192",
        }],
        "noplaylist": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    if not os.path.exists(dest_mp3):
        raise RuntimeError(
            f"Download succeeded but expected MP3 not found: {dest_mp3}"
        )


# ---------------------------------------------------------------------------
# Step 2: separate drum stem with Demucs
# ---------------------------------------------------------------------------

def separate_drums(audio_path: str, work_dir: str) -> str:
    """Run Demucs and return the path to drums.wav."""
    print("Separating drum stem with Demucs (this may take a minute)...",
          file=sys.stderr)
    cmd = [
        sys.executable, "-m", "demucs",
        "--two-stems", "drums",
        "--out", work_dir,
        audio_path,
    ]
    # demucs/audio.py imports lameenc unconditionally even though we never
    # use MP3 output. If lameenc has no wheel for the current Python version,
    # inject a stub via PYTHONPATH so the import succeeds in the subprocess.
    env = None
    try:
        import lameenc  # noqa: F401
    except ImportError:
        stubs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_stubs")
        env = os.environ.copy()
        env["PYTHONPATH"] = stubs_dir + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if result.returncode != 0:
        print(result.stderr[-2000:], file=sys.stderr)
        raise RuntimeError("Demucs separation failed — see stderr above")

    for root, _dirs, files in os.walk(work_dir):
        for fname in files:
            if fname == "drums.wav":
                return os.path.join(root, fname)

    raise RuntimeError(
        "Demucs finished but drums.wav was not found under " + work_dir
    )


# ---------------------------------------------------------------------------
# Step 3: classify a single drum hit by spectral band energy
# ---------------------------------------------------------------------------

def classify_hit(y_frame: np.ndarray, sr: int) -> int:
    """Return a GM percussion note number for a short audio frame."""
    n_fft = min(512, 2 ** int(np.floor(np.log2(len(y_frame)))))
    n_fft = max(n_fft, 32)

    S = np.abs(librosa.stft(y_frame, n_fft=n_fft))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    e_kick  = float(np.sum(S[freqs < KICK_HI, :]))
    e_snare = float(np.sum(S[(freqs >= KICK_HI) & (freqs < SNARE_HI), :]))
    e_hihat = float(np.sum(S[freqs >= SNARE_HI, :]))

    if e_kick >= e_snare and e_kick >= e_hihat:
        return KICK
    if e_snare >= e_hihat:
        return SNARE
    return HIHAT_CLOSED


# ---------------------------------------------------------------------------
# Step 4: run the full drum-extraction pipeline on an audio file
# ---------------------------------------------------------------------------

def extract_drums(drums_wav: str, output_midi: str, verbose: bool) -> None:
    """Detect onsets in *drums_wav*, classify hits, and write *output_midi*."""
    print("Loading drum stem...", file=sys.stderr)
    y, sr = librosa.load(drums_wav, sr=None, mono=True)

    print("Detecting drum onsets...", file=sys.stderr)
    hop_length = 512
    onset_frames = librosa.onset.onset_detect(
        y=y,
        sr=sr,
        units="frames",
        hop_length=hop_length,
        backtrack=True,
    )
    onset_times = librosa.frames_to_time(
        onset_frames, sr=sr, hop_length=hop_length
    )
    print(f"Found {len(onset_times)} onsets", file=sys.stderr)

    print("Classifying hits and writing MIDI...", file=sys.stderr)
    pm = pretty_midi.PrettyMIDI()
    drums_track = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")

    window_samples = int(sr * 0.08)
    counts = {KICK: 0, SNARE: 0, HIHAT_CLOSED: 0}

    for t in onset_times:
        start = int(t * sr)
        end   = min(start + window_samples, len(y))
        frame = y[start:end]
        if len(frame) < 32:
            continue

        note_num = classify_hit(frame, sr)
        counts[note_num] = counts.get(note_num, 0) + 1

        drums_track.notes.append(pretty_midi.Note(
            velocity=VELOCITY,
            pitch=note_num,
            start=float(t),
            end=float(t) + NOTE_DUR,
        ))

    pm.instruments.append(drums_track)

    try:
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        print(f"Estimated tempo: {float(tempo):.1f} BPM", file=sys.stderr)
    except Exception:
        pass

    total = sum(counts.values())
    if total == 0:
        print(
            "WARNING: No drum hits detected — audio may lack clear percussion.",
            file=sys.stderr,
        )
    else:
        print(f"Detected {total} drum hits:", file=sys.stderr)
        print(f"  Kick   (MIDI {KICK}):  {counts[KICK]}", file=sys.stderr)
        print(f"  Snare  (MIDI {SNARE}):  {counts[SNARE]}", file=sys.stderr)
        print(f"  Hi-hat (MIDI {HIHAT_CLOSED}):  {counts[HIHAT_CLOSED]}", file=sys.stderr)

    pm.write(output_midi)
    print(f"MIDI file saved: {output_midi}", file=sys.stderr)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

YOUTUBE_RE = re.compile(
    r"^(https?://)?(www\.)?(youtube\.com|youtu\.be)/.+$"
)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="beat-creator",
        description="Extract drum beats from a YouTube video and convert to MIDI.",
    )
    parser.add_argument("url", metavar="youtube-url", help="YouTube video URL")
    parser.add_argument(
        "-o", "--output",
        default="drumbeat.mid",
        metavar="PATH",
        help='Output MIDI file path (default: "drumbeat.mid")',
    )
    parser.add_argument(
        "-k", "--keep-audio",
        action="store_true",
        help="Keep downloaded audio file",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Show detailed progress",
    )
    args = parser.parse_args()

    # Validate URL
    if not YOUTUBE_RE.match(args.url):
        print(red("Error:") + " Invalid YouTube URL", file=sys.stderr)
        sys.exit(1)

    # Check ffmpeg
    if not shutil.which("ffmpeg"):
        print(
            red("Error:") + " ffmpeg is not installed.\n"
            "  macOS:   brew install ffmpeg\n"
            "  Ubuntu:  sudo apt-get install ffmpeg\n"
            "  Windows: https://ffmpeg.org/download.html",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.verbose:
        print(gray("Checking dependencies... OK"))

    # Set up paths
    temp_dir = os.path.join(os.getcwd(), "temp")
    os.makedirs(temp_dir, exist_ok=True)

    ts = int(time.time() * 1000)
    audio_path = os.path.join(temp_dir, f"audio_{ts}.mp3")
    output_path = os.path.abspath(args.output)

    demucs_work_dir = None
    try:
        # Step 1: download
        print(blue("→") + " Downloading audio from YouTube...")
        if args.verbose:
            print(gray(f"  Output: {audio_path}"))
        download_audio(args.url, audio_path, args.verbose)
        print(green("✓") + " Audio downloaded successfully")

        # Steps 2–4: separate → classify → write MIDI
        print(blue("→") + " Extracting drum beats...")
        demucs_work_dir = tempfile.mkdtemp(prefix="beatcreator_demucs_")
        drums_wav = separate_drums(audio_path, demucs_work_dir)
        if args.verbose:
            print(gray(f"  Drum stem: {drums_wav}"))
        extract_drums(drums_wav, output_path, args.verbose)
        print(green("✓") + " Drum beats extracted successfully")
        print(green("✓") + f" MIDI file saved to: {output_path}")

        # Cleanup audio
        if args.keep_audio:
            print(blue("→") + f" Audio file kept at: {audio_path}")
        else:
            if os.path.exists(audio_path):
                os.unlink(audio_path)
            if args.verbose:
                print(gray("  Cleaned up temporary audio file"))

        print(bold(green("\n✓ Done!")))

    except Exception as e:
        # Cleanup on failure
        if os.path.exists(audio_path):
            try:
                os.unlink(audio_path)
            except OSError:
                pass
        print(red("Error:") + f" {e}", file=sys.stderr)
        if args.verbose:
            traceback.print_exc(file=sys.stderr)
        sys.exit(1)
    finally:
        if demucs_work_dir and os.path.isdir(demucs_work_dir):
            shutil.rmtree(demucs_work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()

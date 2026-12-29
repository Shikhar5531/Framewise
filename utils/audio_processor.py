"""Download, convert, and split media into timestamp-aware audio chunks."""

import os
from typing import TypedDict

import yt_dlp
from pydub import AudioSegment

DOWNLOAD_DIR = "downloads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)


class AudioChunk(TypedDict):
    """Audio chunk metadata required to restore global Whisper timestamps."""

    path: str
    index: int
    start_seconds: float
    duration_seconds: float


def download_youtube_audio(url: str) -> str:
    output_path = os.path.join(DOWNLOAD_DIR, "%(title)s.%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        # YouTube JavaScript challenge solving.
        "remote_components": ["ejs:github"],
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
        "quiet": True,
        "noplaylist": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info)
        filename = os.path.splitext(filename)[0] + ".wav"

    if not os.path.isfile(filename):
        raise FileNotFoundError(f"Downloaded WAV file was not found: {filename}")

    return filename


def convert_to_wav(input_path: str) -> str:
    """Convert audio/video input to mono, 16 kHz WAV for consistent processing."""
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export(output_path, format="wav")
    return output_path


def chunk_audio(wav_path: str, chunk_minutes: int = 10) -> list[AudioChunk]:
    """Split WAV audio and retain each chunk's exact position in the full recording."""
    if chunk_minutes <= 0:
        raise ValueError("chunk_minutes must be a positive integer.")
    if not os.path.isfile(wav_path):
        raise FileNotFoundError(f"WAV file not found: {wav_path}")

    audio = AudioSegment.from_wav(wav_path)
    if len(audio) == 0:
        raise ValueError(f"Audio file contains no audio: {wav_path}")

    chunk_ms = chunk_minutes * 60 * 1000
    chunks: list[AudioChunk] = []

    for index, start_ms in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start_ms : start_ms + chunk_ms]
        chunk_path = f"{wav_path}_chunk_{index}.wav"
        chunk.export(chunk_path, format="wav")

        chunks.append(
            {
                "path": chunk_path,
                "index": index,
                "start_seconds": start_ms / 1000.0,
                "duration_seconds": len(chunk) / 1000.0,
            }
        )

    return chunks


def process_input(source: str) -> list[AudioChunk]:
    """Prepare an input media source and return chunks with global-time offsets."""
    if not source or not source.strip():
        raise ValueError("Please provide a YouTube URL or a local media path.")

    source = source.strip()
    if source.startswith(("http://", "https://")):
        print("Detected YouTube URL. Downloading audio...")
        wav_path = download_youtube_audio(source)
    else:
        print("Detected local file. Converting to WAV...")
        wav_path = convert_to_wav(source)

    print("Chunking audio...")
    chunks = chunk_audio(wav_path)
    print(f"Audio ready — {len(chunks)} chunk(s) created.")
    return chunks

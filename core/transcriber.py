"""Local multilingual speech transcription with recording-level timestamps."""

import os
from typing import Any, Callable, Optional

import whisper
from dotenv import load_dotenv

load_dotenv()

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
LEGACY_CHUNK_SECONDS = 10 * 60
_model = None


def load_model():
    """Load Whisper once per process and reuse the model for every chunk."""
    global _model

    if _model is None:
        print(f"Loading Whisper model: {WHISPER_MODEL} ...")
        _model = whisper.load_model(WHISPER_MODEL)
        print("Whisper model loaded.")

    return _model


def _validate_audio_file(chunk_path: str) -> None:
    if not os.path.isfile(chunk_path):
        raise FileNotFoundError(f"Audio file not found: {chunk_path}")
    if os.path.getsize(chunk_path) == 0:
        raise ValueError(f"Audio file is empty: {chunk_path}")


def _transcribe_chunk_result(chunk_path: str) -> dict[str, Any]:
    _validate_audio_file(chunk_path)
    model = load_model()
    return model.transcribe(chunk_path, task="transcribe")


def transcribe_chunk_whisper(chunk_path: str) -> str:
    """Transcribe one chunk and return only its text (legacy-compatible API)."""
    result = _transcribe_chunk_result(chunk_path)
    transcript = result.get("text", "").strip()
    if not transcript:
        raise ValueError(f"Whisper returned an empty transcript for: {chunk_path}")
    return transcript


def transcribe_chunk(chunk_path: str, language: Optional[str] = None) -> str:
    """Transcribe one chunk; language remains accepted for old callers but is ignored."""
    return transcribe_chunk_whisper(chunk_path)


def _chunk_details(chunk: Any, index: int) -> tuple[str, float, Optional[float], int]:
    """Read a new metadata-bearing chunk or support the previous path-only format."""
    if isinstance(chunk, dict):
        chunk_path = chunk.get("path")
        if not chunk_path:
            raise ValueError(f"Audio chunk {index} is missing its 'path'.")

        start_seconds = float(chunk.get("start_seconds", 0.0))
        duration_value = chunk.get("duration_seconds")
        duration_seconds = (
            float(duration_value) if duration_value is not None else None
        )
        chunk_index = int(chunk.get("index", index - 1))
        return str(chunk_path), start_seconds, duration_seconds, chunk_index

    # Backward compatibility for callers still passing only file paths.
    # This assumes the historical 10-minute chunk_audio default.
    return str(chunk), (index - 1) * LEGACY_CHUNK_SECONDS, None, index - 1


def transcribe_all_with_timestamps(
    chunks: list,
    language: Optional[str] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> dict[str, Any]:
    """Transcribe all chunks and return plain text plus global segment timestamps.

    Whisper reports segment times relative to each individual audio chunk. The
    chunk start offset is added here to restore positions in the original recording.
    """
    if not chunks:
        raise ValueError("No audio chunks provided for transcription.")

    print(
        f"Using local Whisper model '{WHISPER_MODEL}' "
        "with automatic language detection."
    )

    transcript_parts: list[str] = []
    all_segments: list[dict[str, Any]] = []
    detected_languages: list[str] = []

    for position, chunk in enumerate(chunks, start=1):
        chunk_path, chunk_offset, chunk_duration, chunk_index = _chunk_details(
            chunk, position
        )
        start_message = f"Transcribing audio chunk {position}/{len(chunks)}..."
        print(start_message)
        if progress_callback is not None:
            progress_callback(position - 1, len(chunks), start_message)
        result = _transcribe_chunk_result(chunk_path)
        if progress_callback is not None:
            progress_callback(
                position,
                len(chunks),
                f"Transcribed audio chunk {position}/{len(chunks)}",
            )

        chunk_text = result.get("text", "").strip()
        detected_language = result.get("language")
        if detected_language and detected_language not in detected_languages:
            detected_languages.append(detected_language)

        raw_segments = result.get("segments") or []
        if raw_segments:
            for raw_segment in raw_segments:
                segment_text = str(raw_segment.get("text", "")).strip()
                if not segment_text:
                    continue

                local_start = max(0.0, float(raw_segment.get("start", 0.0)))
                local_end = max(local_start, float(raw_segment.get("end", local_start)))

                if chunk_duration is not None:
                    local_start = min(local_start, chunk_duration)
                    local_end = min(local_end, chunk_duration)

                all_segments.append(
                    {
                        "text": segment_text,
                        "start_seconds": round(chunk_offset + local_start, 3),
                        "end_seconds": round(chunk_offset + local_end, 3),
                        "chunk_index": chunk_index,
                        "language": detected_language or "unknown",
                        "timestamp_precision": "segment",
                    }
                )
        elif chunk_text and chunk_duration is not None:
            # Defensive fallback: retain a coarse chunk-level interval if Whisper
            # supplies text but no segment objects.
            all_segments.append(
                {
                    "text": chunk_text,
                    "start_seconds": round(chunk_offset, 3),
                    "end_seconds": round(chunk_offset + chunk_duration, 3),
                    "chunk_index": chunk_index,
                    "language": detected_language or "unknown",
                    "timestamp_precision": "chunk",
                }
            )

        segment_texts = [
            str(item.get("text", "")).strip()
            for item in raw_segments
            if str(item.get("text", "")).strip()
        ]
        reconstructed_chunk_text = " ".join(segment_texts).strip()
        final_chunk_text = reconstructed_chunk_text or chunk_text
        if final_chunk_text:
            transcript_parts.append(final_chunk_text)

    transcript = " ".join(transcript_parts).strip()
    if not transcript:
        raise ValueError("Whisper did not produce a transcript for the supplied audio.")
    if not all_segments:
        raise ValueError(
            "Whisper produced transcript text but no timestamped segments. "
            "Please check the audio chunks and Whisper output."
        )

    all_segments.sort(key=lambda item: (item["start_seconds"], item["end_seconds"]))

    print(
        f"Transcription complete. Captured {len(all_segments)} timestamped segment(s)."
    )
    return {
        "text": transcript,
        "segments": all_segments,
        "detected_languages": detected_languages,
    }


def transcribe_all(chunks: list, language: Optional[str] = None) -> str:
    """Return the plain transcript for callers that do not need timestamps."""
    return transcribe_all_with_timestamps(chunks, language=language)["text"]

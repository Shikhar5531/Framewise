"""Lightweight tests for Framewise helpers; no Streamlit/Gemini calls required."""
import ast
import importlib.util
import re
import sys
import types
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app.py"
TRANSCRIBER = ROOT / "core" / "transcriber.py"

# Load pure helper functions from app.py without executing the Streamlit UI.
module_ast = ast.parse(APP.read_text(encoding="utf-8"))
helper_names = {
    "format_timestamp",
    "parse_timestamp",
    "get_youtube_video_id",
    "build_video_player_source",
    "linkify_youtube_timestamps",
    "build_timestamped_transcript",
    "safe_download_name",
}
selected = [
    node for node in module_ast.body
    if isinstance(node, ast.FunctionDef) and node.name in helper_names
]
namespace = {"re": re, "parse_qs": parse_qs, "urlparse": urlparse}
exec(compile(ast.Module(body=selected, type_ignores=[]), str(APP), "exec"), namespace)

assert namespace["format_timestamp"](74) == "01:14"
assert namespace["format_timestamp"](3661) == "01:01:01"
assert namespace["parse_timestamp"]("12:34") == 754
assert namespace["parse_timestamp"]("1:02:34") == 3754
assert namespace["parse_timestamp"]("95") == 95
try:
    namespace["parse_timestamp"]("1:70")
except ValueError:
    pass
else:
    raise AssertionError("Invalid timestamp was accepted")

video_id = namespace["get_youtube_video_id"]("https://www.youtube.com/watch?v=lBVtvOpU80Q")
assert video_id == "lBVtvOpU80Q"
assert namespace["build_video_player_source"](
    "https://www.youtube.com/watch?v=lBVtvOpU80Q", 754
) == "https://www.youtube.com/watch?v=lBVtvOpU80Q&t=754s"
assert namespace["build_video_player_source"]("local_video.mp4", 754) == "local_video.mp4"
linked = namespace["linkify_youtube_timestamps"]("Source time: 12:34–12:58", "https://youtu.be/lBVtvOpU80Q")
assert "t=754s" in linked and "t=778s" in linked

transcript = namespace["build_timestamped_transcript"]([
    {"start_seconds": 74.2, "text": "Hello world."},
])
assert transcript == "[01:14] Hello world."
assert namespace["safe_download_name"]("A title with spaces", "_summary.md") == "A_title_with_spaces_summary.md"

# Test timestamp offsets and callback events without loading Whisper itself.
whisper_stub = types.ModuleType("whisper")
whisper_stub.load_model = lambda name: None
dotenv_stub = types.ModuleType("dotenv")
dotenv_stub.load_dotenv = lambda: None
sys.modules["whisper"] = whisper_stub
sys.modules["dotenv"] = dotenv_stub
spec = importlib.util.spec_from_file_location("framewise_transcriber_test", TRANSCRIBER)
transcriber = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transcriber)

mock_results = {
    "chunk-1.wav": {
        "text": "First part", "language": "en",
        "segments": [{"start": 1.0, "end": 2.0, "text": " First part."}],
    },
    "chunk-2.wav": {
        "text": "Second part", "language": "en",
        "segments": [{"start": 2.0, "end": 4.0, "text": " Second part."}],
    },
}
transcriber._transcribe_chunk_result = lambda path: mock_results[path]
events = []
result = transcriber.transcribe_all_with_timestamps(
    [
        {"path": "chunk-1.wav", "index": 0, "start_seconds": 0, "duration_seconds": 600},
        {"path": "chunk-2.wav", "index": 1, "start_seconds": 600, "duration_seconds": 600},
    ],
    progress_callback=lambda completed, total, message: events.append((completed, total, message)),
)
assert result["text"] == "First part. Second part."
assert result["segments"][0]["start_seconds"] == 1.0
assert result["segments"][1]["start_seconds"] == 602.0
assert [event[0] for event in events] == [0, 1, 1, 2]
assert all(event[1] == 2 for event in events)

print("PASS: timestamp formatting and parsing")
print("PASS: YouTube timestamp links and player seek URL")
print("PASS: timestamped transcript and download naming")
print("PASS: chunk offsets remain correct")
print("PASS: chunk-wise progress callback emits start/completion updates")

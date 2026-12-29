"""Framewise — AI-powered video and audio intelligence."""

import mimetypes
import os
import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv

# Load local .env values first. On Streamlit Community Cloud, secrets are
# available through st.secrets rather than automatically becoming env vars.
load_dotenv()
for setting_name in (
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "WHISPER_MODEL",
    "DEBUG_RETRIEVAL",
):
    if not os.getenv(setting_name):
        try:
            secret_value = st.secrets.get(setting_name)
        except Exception:
            secret_value = None
        if secret_value is not None:
            os.environ[setting_name] = str(secret_value)

from core.rag_engine import ask_question, build_rag_chain
from core.transcriber import transcribe_all_with_timestamps
from core.vector_store import get_meeting_id
from utils.audio_processor import process_input
from core.summarize import generate_title, summarize

DOWNLOAD_DIR = Path("downloads")
UPLOAD_DIR = DOWNLOAD_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".wma"}


def format_timestamp(seconds: float) -> str:
    """Format a recording offset as MM:SS or HH:MM:SS."""
    total_seconds = max(0, int(float(seconds)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def parse_timestamp(value: str) -> int:
    """Convert MM:SS, HH:MM:SS, or plain seconds into integer seconds."""
    value = value.strip()
    if not value:
        raise ValueError("Enter a timestamp such as 12:34 or 1:02:34.")

    if ":" not in value:
        seconds = int(value)
        if seconds < 0:
            raise ValueError("Timestamp cannot be negative.")
        return seconds

    parts = value.split(":")
    if len(parts) not in (2, 3) or not all(part.isdigit() for part in parts):
        raise ValueError("Use MM:SS or HH:MM:SS format.")

    numbers = [int(part) for part in parts]
    if len(numbers) == 2:
        minutes, seconds = numbers
        if seconds >= 60:
            raise ValueError("Seconds must be below 60.")
        return minutes * 60 + seconds

    hours, minutes, seconds = numbers
    if minutes >= 60 or seconds >= 60:
        raise ValueError("In HH:MM:SS format, minutes and seconds must be below 60.")
    return hours * 3600 + minutes * 60 + seconds


def get_youtube_video_id(source: str) -> str | None:
    """Extract a video ID from common YouTube URL formats."""
    try:
        parsed = urlparse(source)
        host = (parsed.hostname or "").lower()

        if host in {"youtu.be", "www.youtu.be"}:
            video_id = parsed.path.strip("/").split("/")[0]
        elif host.endswith("youtube.com"):
            video_id = parse_qs(parsed.query).get("v", [None])[0]
            if not video_id:
                match = re.match(r"^/(?:shorts|embed|live)/([^/?]+)", parsed.path)
                video_id = match.group(1) if match else None
        else:
            return None

        if video_id and re.fullmatch(r"[A-Za-z0-9_-]{6,}", video_id):
            return video_id
    except (TypeError, ValueError):
        return None
    return None


def build_video_player_source(source: str, start_time: int) -> str:
    """Return a YouTube URL carrying the requested seek offset when applicable.

    The changing URL also makes each seek a distinct media source for the
    embedded YouTube player. Local files use st.video(start_time=...) directly.
    """
    video_id = get_youtube_video_id(source)
    if video_id and start_time > 0:
        return f"https://www.youtube.com/watch?v={video_id}&t={int(start_time)}s"
    return source


def linkify_youtube_timestamps(text: str, source: str) -> str:
    """Turn transcript/RAG timestamps into YouTube seek links."""
    video_id = get_youtube_video_id(source)
    if not video_id:
        return text

    time_pattern = r"(?:\d{1,2}:)?\d{1,2}:\d{2}"
    timestamp_pattern = re.compile(
        rf"\[(?P<bracketed>{time_pattern})\]|(?<![\w\[])"
        rf"(?P<plain>{time_pattern})(?![\w\]])"
    )

    def replace(match):
        timestamp = match.group("bracketed") or match.group("plain")
        if match.group("bracketed") and text[match.end():].startswith("("):
            return match.group(0)

        parts = [int(part) for part in timestamp.split(":")]
        if len(parts) == 2:
            total_seconds = parts[0] * 60 + parts[1]
        else:
            total_seconds = parts[0] * 3600 + parts[1] * 60 + parts[2]

        url = f"https://www.youtube.com/watch?v={video_id}&t={total_seconds}s"
        return f"[{timestamp}]({url})"

    return timestamp_pattern.sub(replace, text)


def save_uploaded_media(uploaded_file) -> Path:
    """Persist a Streamlit upload so the existing path-based pipeline can use it."""
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in VIDEO_EXTENSIONS | AUDIO_EXTENSIONS:
        raise ValueError("Please upload a supported video or audio file.")

    destination = UPLOAD_DIR / f"upload_{uuid4().hex}{suffix}"
    destination.write_bytes(uploaded_file.getbuffer())
    if destination.stat().st_size == 0:
        destination.unlink(missing_ok=True)
        raise ValueError("The uploaded file is empty.")
    return destination


def build_timestamped_transcript(segments: list[dict]) -> str:
    """Build a downloadable transcript with original-recording timestamps."""
    lines = []
    for segment in segments:
        timestamp = format_timestamp(segment["start_seconds"])
        text = str(segment.get("text", "")).replace("\n", " ").strip()
        if not text:
            continue
        lines.append(f"[{timestamp}] {text}")
    return "\n".join(lines)


def safe_download_name(title: str, suffix: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", title).strip("_")[:70] or "framewise"
    return f"{stem}{suffix}"


# ---------------------------------------------------------------------
# Page configuration and visual theme
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Framewise | AI-powered video intelligence",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@300;400;500&display=swap');

    :root {
        --bg: #0a0a0f;
        --surface: #111118;
        --surface-2: #1a1a25;
        --border: #2a2a3a;
        --accent: #7c3aed;
        --accent-glow: #9f67ff;
        --accent-2: #06b6d4;
        --text: #e8e8f0;
        --text-muted: #9292ad;
        --success: #10b981;
    }

    html, body, [class*="css"] {
        font-family: 'JetBrains Mono', monospace;
        background-color: var(--bg) !important;
        color: var(--text) !important;
    }

    .stApp { background: var(--bg) !important; }

    .stApp::before {
        content: '';
        position: fixed;
        inset: 0;
        background-image:
            linear-gradient(rgba(124, 58, 237, 0.03) 1px, transparent 1px),
            linear-gradient(90deg, rgba(124, 58, 237, 0.03) 1px, transparent 1px);
        background-size: 40px 40px;
        pointer-events: none;
        z-index: 0;
    }

    [data-testid="stSidebar"] {
        background: var(--surface) !important;
        border-right: 1px solid var(--border) !important;
    }
    [data-testid="stSidebar"] * { color: var(--text) !important; }

    h1, h2, h3, h4, h5, h6 {
        font-family: 'Syne', sans-serif !important;
        color: var(--text) !important;
        line-height: 1.35 !important;
        padding-top: 0.04em !important;
        padding-bottom: 0.12em !important;
        overflow: visible !important;
    }

    [data-testid="stHeading"],
    [data-testid="stMarkdownContainer"] {
        overflow: visible !important;
    }

    .hero-title {
        font-family: 'Syne', sans-serif;
        font-size: clamp(2.5rem, 6vw, 4.2rem);
        font-weight: 800;
        line-height: 1.18;
        padding-bottom: 0.08em;
        margin: 0;
        background: linear-gradient(135deg, #fff 0%, var(--accent-glow) 50%, var(--accent-2) 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }

    .hero-sub {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        color: var(--text-muted);
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-top: 0.55rem;
    }

    .hero-description {
        max-width: 820px;
        color: var(--text-muted);
        line-height: 1.7;
        font-size: 0.9rem;
        margin-top: 1rem;
    }

    .feature-line {
        color: var(--text);
        font-family: 'Syne', sans-serif;
        font-size: 0.9rem;
        letter-spacing: 0.04em;
        margin-top: 1rem;
    }

    .card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 1rem;
    }

    .card-title {
        font-family: 'Syne', sans-serif;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: var(--text-muted);
        margin-bottom: 0.75rem;
    }

    .stTextInput input, .stSelectbox [data-baseweb="select"] {
        background: var(--surface-2) !important;
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
        color: var(--text) !important;
        font-family: 'JetBrains Mono', monospace !important;
    }

    .stButton > button,
    .stDownloadButton > button,
    div[data-testid="stFormSubmitButton"] button {
        background: linear-gradient(135deg, var(--accent), #5b21b6) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-family: 'Syne', sans-serif !important;
        font-weight: 700 !important;
        letter-spacing: 0.04em !important;
        transition: all 0.2s !important;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover,
    div[data-testid="stFormSubmitButton"] button:hover {
        transform: translateY(-1px);
        box-shadow: 0 8px 25px rgba(124, 58, 237, 0.35);
    }

    [data-testid="stChatMessage"] {
        background: var(--surface) !important;
        border: 1px solid var(--border);
        border-radius: 10px;
        margin-bottom: 0.6rem;
    }

    .stProgress > div > div > div { background: var(--accent) !important; }

    hr {
        border: none !important;
        border-top: 1px solid var(--border) !important;
        margin: 1.5rem 0 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Session state and pipeline status
# ---------------------------------------------------------------------
DEFAULT_STATE = {
    "result": None,
    "chat_history": [],
    "pipeline_steps": {},
    "pipeline_error": None,
    "playback_start_time": 0,
    "playback_jump_notice": None,
}
for key, default in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = default.copy() if isinstance(default, (dict, list)) else default

PIPELINE_STEPS = [
    ("audio", "🔊", "Audio preparation"),
    ("transcript", "📝", "Whisper transcription"),
    ("title", "🏷️", "Title generation"),
    ("summary", "📋", "Summarisation"),
    ("rag", "🧠", "Search index and RAG"),
]


def render_pipeline_status(container):
    with container.container():
        st.markdown("**Analysis pipeline**")
        cols = st.columns(len(PIPELINE_STEPS))
        for col, (key, icon, label) in zip(cols, PIPELINE_STEPS):
            state = st.session_state.pipeline_steps.get(key, "pending")
            marker = {"done": "🟢", "active": "🟣", "error": "🔴"}.get(state, "⚪")
            with col:
                st.caption(f"{marker} {icon} {label}")


def update_step(key, state, status_container):
    st.session_state.pipeline_steps[key] = state
    render_pipeline_status(status_container)


# ---------------------------------------------------------------------
# Framewise header
# ---------------------------------------------------------------------
st.markdown('<div class="hero-title">Framewise</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">AI-powered video intelligence</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="hero-description">Every moment. Understood. '
    'Framewise turns videos and audio into searchable, timestamped knowledge. '
    'Transcribe spoken content, generate concise summaries, and ask questions grounded '
    'in the original recording.</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="feature-line">Transcribe <span style="color:#7c3aed">·</span> '
    'Summarise <span style="color:#06b6d4">·</span> Search '
    '<span style="color:#10b981">·</span> Discover</div>',
    unsafe_allow_html=True,
)
st.markdown("---")


# ---------------------------------------------------------------------
# Main-screen input area
# ---------------------------------------------------------------------
with st.container(border=True):
    st.markdown("#### Bring your media")
    input_mode = st.radio(
        "Choose an input method",
        ["Video or audio URL", "Upload a video or audio file"],
        horizontal=True,
        label_visibility="collapsed",
        key="input_mode",
    )

    # Keep the input and submit button in one form. Enter in the URL field
    # submits the request, matching the interaction used in ResearchMind.
    with st.form("media_request_form", clear_on_submit=False):
        youtube_url = ""
        uploaded_file = None
        if input_mode == "Video or audio URL":
            youtube_url = st.text_input(
                "Video or audio URL",
                placeholder="Paste a YouTube link or another URL supported by yt-dlp",
                key="media_url",
            )
            st.caption("Online media is processed through yt-dlp. YouTube timestamp citations open at the cited moment.")
        else:
            uploaded_file = st.file_uploader(
                "Drop a file here or browse your device",
                type=sorted(ext.lstrip(".") for ext in VIDEO_EXTENSIONS | AUDIO_EXTENSIONS),
                accept_multiple_files=False,
                help="Supported formats include MP4, MOV, MKV, WEBM, MP3, WAV, M4A, FLAC and OGG.",
                key="media_upload",
            )
            st.caption("Your upload is stored temporarily by this app while it is analysed.")

        if input_mode == "Video or audio URL":
            st.caption("Press Enter to submit request")
            submit_help = "Press Enter to submit request"
        else:
            st.caption("After selecting your file, click Analyse media to submit the request.")
            submit_help = "Click to submit your media analysis request"

        analyse_clicked = st.form_submit_button(
            "⚡ Analyse media",
            use_container_width=True,
            help=submit_help,
        )

status_placeholder = st.empty()
progress_placeholder = st.empty()

if analyse_clicked:
    st.session_state.result = None
    st.session_state.chat_history = []
    source_for_pipeline = None
    original_media_path = None
    source_kind = None
    media_extension = None

    try:
        if input_mode == "Video or audio URL":
            if not youtube_url.strip():
                raise ValueError("Please paste a video or audio URL first.")
            source_for_pipeline = youtube_url.strip()
            source_kind = "url"
        else:
            if uploaded_file is None:
                raise ValueError("Please upload a video or audio file first.")
            original_media_path = save_uploaded_media(uploaded_file)
            source_for_pipeline = str(original_media_path)
            media_extension = original_media_path.suffix.lower()
            source_kind = "upload"

        st.session_state.result = None
        st.session_state.chat_history = []
        st.session_state.pipeline_error = None
        st.session_state.playback_start_time = 0
        st.session_state.playback_jump_notice = None
        st.session_state.pipeline_steps = {key: "pending" for key, _, _ in PIPELINE_STEPS}
        render_pipeline_status(status_placeholder)
        progress = progress_placeholder.progress(0, text="Preparing your media…")

        update_step("audio", "active", status_placeholder)
        chunks = process_input(source_for_pipeline)
        update_step("audio", "done", status_placeholder)
        progress.progress(12, text=f"Audio prepared — {len(chunks)} chunk(s) queued for transcription")

        update_step("transcript", "active", status_placeholder)

        def on_transcription_progress(completed: int, total: int, message: str):
            # Real progress is reported at audio-chunk boundaries; Whisper does not
            # expose a reliable percentage within one model.transcribe() call.
            fraction = completed / max(total, 1)
            progress.progress(12 + int(48 * fraction), text=message)

        transcription = transcribe_all_with_timestamps(
            chunks,
            progress_callback=on_transcription_progress,
        )
        transcript = transcription["text"]
        transcript_segments = transcription["segments"]
        if not transcript.strip():
            raise ValueError("Transcription returned no text. Please check the media audio.")
        if not transcript_segments:
            raise ValueError("Whisper did not return timestamped transcript segments.")

        update_step("transcript", "done", status_placeholder)
        progress.progress(62, text="Transcription complete")

        update_step("title", "active", status_placeholder)
        title = generate_title(transcript)
        update_step("title", "done", status_placeholder)
        progress.progress(70, text="Title generated")

        update_step("summary", "active", status_placeholder)
        summary_text = summarize(transcript)
        update_step("summary", "done", status_placeholder)
        progress.progress(86, text="Summary generated")

        update_step("rag", "active", status_placeholder)
        meeting_id = get_meeting_id(transcript, transcript_segments)
        rag_chain = build_rag_chain(
            transcript,
            meeting_id=meeting_id,
            transcript_segments=transcript_segments,
        )
        update_step("rag", "done", status_placeholder)
        progress.progress(100, text="Framewise analysis complete")

        if source_kind == "upload":
            original_name = uploaded_file.name
            media_extension = Path(original_name).suffix.lower()
            media_kind = "video" if media_extension in VIDEO_EXTENSIONS else "audio"
        else:
            original_name = source_for_pipeline
            url_extension = Path(urlparse(source_for_pipeline).path).suffix.lower()
            if get_youtube_video_id(source_for_pipeline) or url_extension in VIDEO_EXTENSIONS:
                media_kind = "video"
                media_extension = url_extension or ".mp4"
            elif url_extension in AUDIO_EXTENSIONS:
                media_kind = "audio"
                media_extension = url_extension
            else:
                media_kind = "url"

        st.session_state.result = {
            "title": title,
            "transcript": transcript,
            "transcript_segments": transcript_segments,
            "summary": summary_text,
            "rag_chain": rag_chain,
            "meeting_id": meeting_id,
            "source": source_for_pipeline,
            "source_kind": source_kind,
            "media_kind": media_kind,
            "media_path": str(original_media_path) if original_media_path else None,
            "media_extension": media_extension,
            "original_name": original_name,
            "detected_languages": transcription.get("detected_languages", []),
        }
        st.success("Framewise analysis complete!")
        st.rerun()

    except Exception as exc:
        for key, state in st.session_state.pipeline_steps.items():
            if state == "active":
                st.session_state.pipeline_steps[key] = "error"
        render_pipeline_status(status_placeholder)
        st.session_state.pipeline_error = str(exc)
        st.error(f"Analysis failed: {exc}")

if st.session_state.pipeline_error and not analyse_clicked:
    st.error(f"The previous analysis did not complete: {st.session_state.pipeline_error}")


# ---------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------
if st.session_state.result:
    result = st.session_state.result
    st.markdown("---")
    st.subheader(result["title"])

    languages = result.get("detected_languages") or []
    if languages:
        st.caption("Detected spoken language(s): " + ", ".join(languages))

    # Media player and timestamp jumping.
    if result["media_kind"] == "video":
        st.markdown("### ▶️ Original video")
        playback_start = int(st.session_state.playback_start_time)
        if playback_start > 0:
            st.caption(
                f"Selected playback position: **{format_timestamp(playback_start)}**. "
                "The player is positioned there; press Play if playback does not start automatically."
            )
        try:
            if result["source_kind"] == "url":
                player_source = build_video_player_source(result["source"], playback_start)
                st.video(player_source, start_time=playback_start)
            else:
                suffix = result.get("media_extension") or ".mp4"
                mime_type = mimetypes.guess_type("media" + suffix)[0] or "video/mp4"
                st.video(
                    result["media_path"],
                    format=mime_type,
                    start_time=playback_start,
                )
        except Exception as exc:
            st.info(f"The media was analysed, but the in-app player could not preview it: {exc}")

        st.caption(
            "To jump, enter a timestamp shown in the transcript (for example, 12:34) "
            "and press Enter or select Jump. The video player will reload from that position."
        )
        with st.form("timestamp_jump_form", clear_on_submit=False):
            jump_col, jump_button_col = st.columns([4, 1])
            with jump_col:
                jump_value = st.text_input(
                    "Jump to a timestamp",
                    placeholder="MM:SS or HH:MM:SS",
                    help="Enter a transcript timestamp such as 12:34 or 1:02:34.",
                    key="timestamp_jump_value",
                )
            with jump_button_col:
                st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
                jump_clicked = st.form_submit_button(
                    "↗ Jump",
                    help="Press Enter to submit request",
                    use_container_width=True,
                )
            st.caption("Press Enter to submit request")
        if jump_clicked:
            try:
                target_seconds = parse_timestamp(jump_value)
                st.session_state.playback_start_time = target_seconds
                st.session_state.playback_jump_notice = (
                    f"The video is now positioned at {format_timestamp(target_seconds)}. "
                    "Press Play in the player to continue from there."
                )
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
        if st.session_state.playback_jump_notice:
            st.success(st.session_state.playback_jump_notice)

    elif result["media_kind"] == "audio":
        st.markdown("### 🔊 Original audio")
        suffix = result.get("media_extension") or ".wav"
        mime_type = mimetypes.guess_type("media" + suffix)[0] or "audio/wav"
        audio_source = result.get("media_path") or result.get("source")
        st.audio(audio_source, format=mime_type)

    elif result["media_kind"] == "url":
        st.info("This source was processed successfully, but its URL type does not support an embedded preview. Use the original source link to play it.")
        st.link_button("Open original source", result["source"], use_container_width=False)

    # Keep the summary and all downloads together, followed by both transcript
    # views under one clearly labelled Transcript section.
    with st.container(border=True):
        st.markdown("#### 📋 Summary")
        st.markdown(result["summary"])

    st.markdown("**Downloads**")
    timestamped_transcript = build_timestamped_transcript(
        result["transcript_segments"]
    )
    download_cols = st.columns(3, gap="small")
    with download_cols[0]:
        st.download_button(
            "⬇️ Transcript (.txt)",
            data=result["transcript"],
            file_name=safe_download_name(result["title"], "_transcript.txt"),
            mime="text/plain",
            use_container_width=True,
        )
    with download_cols[1]:
        st.download_button(
            "⬇️ Timestamped transcript",
            data=timestamped_transcript,
            file_name=safe_download_name(result["title"], "_timestamped_transcript.txt"),
            mime="text/plain",
            use_container_width=True,
        )
    with download_cols[2]:
        st.download_button(
            "⬇️ Summary (.md)",
            data=result["summary"],
            file_name=safe_download_name(result["title"], "_summary.md"),
            mime="text/markdown",
            use_container_width=True,
        )

    st.markdown("### 📝 Transcript")
    with st.expander("Full transcript", expanded=False):
        st.text(result["transcript"])

    with st.expander("Timestamped transcript", expanded=False):
        timestamped_lines = []
        video_id = get_youtube_video_id(result.get("source", ""))
        for segment in result.get("transcript_segments", []):
            timestamp = format_timestamp(segment["start_seconds"])
            text = str(segment.get("text", "")).replace("\n", " ").strip()
            if not text:
                continue
            if video_id:
                total_seconds = int(float(segment["start_seconds"]))
                link = f"https://www.youtube.com/watch?v={video_id}&t={total_seconds}s"
                timestamped_lines.append(f"- [{timestamp}]({link}) {text}")
            else:
                timestamped_lines.append(f"- **{timestamp}** {text}")
        if timestamped_lines:
            st.markdown("\n".join(timestamped_lines))
        else:
            st.info("No timestamped transcript segments are available.")

    st.markdown("---")
    st.markdown("### 💬 Chat with your media")
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            content = message["content"]
            if message["role"] == "assistant":
                content = linkify_youtube_timestamps(content, result.get("source", ""))
            st.markdown(content)

    user_input = st.chat_input("Ask a question about the video or audio")
    if user_input and user_input.strip():
        question = user_input.strip()
        previous_chat_history = st.session_state.chat_history.copy()
        st.session_state.chat_history.append({"role": "user", "content": question})

        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching the transcript…"):
                try:
                    answer = ask_question(
                        result["rag_chain"],
                        question,
                        chat_history=previous_chat_history,
                    )
                    display_answer = linkify_youtube_timestamps(answer, result.get("source", ""))
                    st.markdown(display_answer)
                    st.session_state.chat_history.append({"role": "assistant", "content": answer})
                except Exception as exc:
                    error_message = f"Sorry, I couldn't answer that question: {exc}"
                    st.error(error_message)
                    st.session_state.chat_history.append({"role": "assistant", "content": error_message})
        st.rerun()

    if st.session_state.chat_history:
        if st.button("🗑️ Clear chat", type="secondary"):
            st.session_state.chat_history = []
            st.rerun()

else:
    st.markdown(
        """
        <div style="display:flex;flex-direction:column;align-items:center;
                    justify-content:center;padding:4rem 2rem;text-align:center">
            <div style="font-size:3.5rem;margin-bottom:1rem">🎬</div>
            <div style="font-family:'Syne',sans-serif;font-size:1.5rem;
                        font-weight:700;color:var(--text);margin-bottom:0.5rem">
                Your media, understood.
            </div>
            <div style="color:var(--text-muted);font-size:0.85rem;
                        max-width:520px;line-height:1.7">
                Add a video or audio URL, or upload a file. Framewise will transcribe it,
                create a summary, and let you ask questions grounded in the recording.
            </div>
            <div style="margin-top:2rem;display:flex;gap:1rem;flex-wrap:wrap;
                        justify-content:center">
                <span style="color:#9f67ff">Timestamped transcription</span>
                <span style="color:#06b6d4">AI summaries</span>
                <span style="color:#10b981">Hybrid RAG chat</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

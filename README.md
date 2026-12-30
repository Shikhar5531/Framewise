# Framewise 🎬

**Every moment. Understood.**

Framewise is an AI-powered video and audio intelligence application. It converts recordings into timestamped transcripts, concise summaries, and searchable knowledge you can explore through conversational questions.

## 🧠 What it does

- **Accepts media:** process a YouTube link, another URL supported by `yt-dlp`, or a local video/audio upload.
- **Transcribes speech:** runs OpenAI Whisper locally, automatically detects the spoken language, and retains the original language rather than translating it by default.
- **Preserves timestamps:** combines Whisper's segment times with the offset of each audio chunk to restore positions in the original recording.
- **Summarises content:** uses Gemini to produce a structured summary from the transcript.
- **Answers questions:** lets you ask follow-up questions using a hybrid retrieval-augmented generation (RAG) pipeline.
- **Finds relevant moments:** includes recording-time ranges in supported answers; YouTube timestamps are clickable, and the local video player can jump to a typed timestamp.
- **Exports results:** download the plain transcript, timestamped transcript, and summary.

> **Current scope:** Framewise analyses the spoken content of a recording. It does not currently interpret video frames, identify objects, or perform visual scene understanding.

## ⚙️ How it works

```mermaid
flowchart TD
    A[YouTube or supported media URL] --> C[Audio preparation]
    B[Local video or audio upload] --> C
    C --> D[FFmpeg conversion to mono 16 kHz WAV]
    D --> E[10-minute audio chunks with original offsets]
    E --> F[Local Whisper transcription]
    F --> G[Timestamped transcript]
    G --> H[Gemini title and summary]
    G --> I[Transcript chunking and embeddings]
    I --> J[ChromaDB persistent vector store]
    J --> K[Dense E5 retrieval + BM25]
    K --> L[Reciprocal Rank Fusion]
    L --> M[Gemini answer grounded in retrieved transcript]
```

### Retrieval design

Framewise combines two complementary retrieval methods:

1. **Dense retrieval:** `intfloat/multilingual-e5-small` embeddings stored in ChromaDB.
2. **Lexical retrieval:** BM25 ranking over the same transcript chunks.

The two rankings are combined using Reciprocal Rank Fusion (RRF). The RAG answer is generated from retrieved transcript passages, with timestamp metadata included where available. Recent conversation history is used to resolve follow-up references, not as an independent source of facts.

A SHA-256 fingerprint identifies the indexed transcript and timestamp payload. Reprocessing an identical recording can reuse its existing Chroma collection instead of creating another copy.

## 🛠️ Technology stack

| Area | Technology |
|---|---|
| User interface | Streamlit |
| Audio/video extraction and conversion | `yt-dlp`, FFmpeg, pydub |
| Speech recognition | OpenAI Whisper (local inference) |
| Summarisation and question answering | Google Gemini through LangChain |
| Text embeddings | `intfloat/multilingual-e5-small` through Sentence Transformers |
| Vector storage | ChromaDB |
| Keyword retrieval | BM25 (`rank-bm25`) |
| Retrieval orchestration | LangChain and Reciprocal Rank Fusion |

## Project structure

```text
Framewise/
├── app.py                         # Streamlit application
├── main.py                        # Optional command-line pipeline
├── requirements.txt               # Python dependencies
├── packages.txt                   # System package configuration (FFmpeg)
├── .env.example                   # Local environment-variable template
├── .gitignore
├── core/
│   ├── rag_engine.py              # Hybrid retrieval and conversational RAG
│   ├── summarize.py               # Gemini title generation and summarisation
│   ├── transcriber.py             # Whisper transcription and global timestamps
│   └── vector_store.py            # Timestamp-aware ChromaDB indexing and BM25
├── utils/
│   └── audio_processor.py         # Download, conversion, and audio chunking
└── tests/
    └── test_framewise_helpers.py  # Lightweight tests for timestamp helpers
```

## Requirements

- Python **3.10 or later** (Python 3.11 is a sensible starting point).
- FFmpeg installed and available on your system `PATH` (`ffmpeg` and `ffprobe`).
- A Google Gemini API key for title generation, summarisation, and RAG answers.
- An internet connection for Gemini API calls and first-time model downloads.
- Enough RAM and disk space for the selected Whisper model, embedding model, and media being processed.

Whisper runs locally. It can use CUDA when a compatible PyTorch installation and supported NVIDIA GPU are available; otherwise, it runs on CPU. The E5 embedding model is configured to run on CPU.

## 🚀 Local installation

### 1. Get the code

```bash
git clone https://github.com/<your-github-username>/Framewise.git
cd Framewise
```

Or download the repository ZIP from GitHub and extract it.

### 2. Create an environment and install dependencies

Using `uv`:

```bash
uv venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install the Python dependencies:

```bash
uv pip install -r requirements.txt
```

You can also use `python -m venv .venv` and `python -m pip install -r requirements.txt` if you prefer standard Python tooling.

### 3. Install FFmpeg

Install FFmpeg using the instructions for your operating system and confirm it is on `PATH`:

```bash
ffmpeg -version
ffprobe -version
```

### 4. Configure Gemini

Copy the example environment file:

```powershell
# Windows PowerShell
Copy-Item .env.example .env
```

```bash
# macOS / Linux
cp .env.example .env
```

Open `.env` and replace the placeholder with your own Google AI Studio key:

```dotenv
GOOGLE_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
WHISPER_MODEL=small
DEBUG_RETRIEVAL=false
```

Never commit `.env` or share your API key. The repository's `.gitignore` excludes local environment files.

Optional settings:

- `GEMINI_MODEL`: Gemini model ID. The default in this project is `gemini-3.5-flash-lite`.
- `WHISPER_MODEL`: Whisper model size. The default is `small`; available model sizes depend on the installed Whisper version.
- `DEBUG_RETRIEVAL`: set to `true` to print dense, BM25, and RRF retrieval diagnostics to the console. Keep it `false` for normal use because debug output can include transcript passages and generated answers.

### 5. Run Framewise

```bash
streamlit run app.py
```

Streamlit will display a local URL in the terminal. Open it in your browser.

## Using Framewise locally

1. Choose **Video or audio URL** or **Upload a video or audio file**.
2. Paste a URL or select a local media file.
3. Submit the request. For URL input, pressing Enter submits the form; for file uploads, select the file and click **Analyse media**.
4. Follow the pipeline status and chunk-by-chunk Whisper progress.
5. Read the generated title and summary, download the outputs, and expand either transcript view.
6. Ask questions in **Chat with your media**. Answers are based on retrieved transcript passages and may include source-time ranges.
7. For a video, enter a transcript time such as `12:34` in **Jump to a timestamp** and submit it to reposition the player.

## Local data, storage, and privacy

- Uploaded files, downloaded media, converted WAV files, and audio chunks are written under `downloads/`.
- ChromaDB's persistent local index is written under `vector_db/`.
- These folders are excluded from Git by `.gitignore`. They are created locally as the app runs and are not included in this source repository.
- Whisper transcription and E5 embedding generation run locally. The transcript is sent to the configured Gemini API for title generation, summarisation, and question answering. Do not process confidential recordings unless you are comfortable with the applicable service and data-handling terms.
- The project does not currently provide user accounts, authentication, or per-user data isolation. Anyone using the same running instance shares its local workspace, so it should not be treated as a private multi-user service.

To remove local processing files, stop the app and remove `downloads/`. To remove the local Chroma index as well, remove `vector_db/`. Removing `vector_db/` deletes all locally stored transcript indexes, so do this only when you are sure you no longer need them.

## 🧪 Testing

Run the included helper tests:

```bash
python tests/test_framewise_helpers.py
```

They cover timestamp formatting/parsing, YouTube timestamp links, timestamped transcript formatting, chunk-offset restoration, and transcription progress callbacks. The tests do not call Gemini or download/load Whisper model weights.

You can also run a syntax compilation check:

```bash
python -m compileall -q app.py main.py core utils tests
```

## ⚠️ Notes and limitations

- **Initial model downloads:** first-time use downloads Whisper and E5 model weights, which can take time and consume substantial disk space.
- **Computational requirements:** processing long recordings requires local CPU/GPU resources and temporary storage for converted audio files and chunks.
- **Media compatibility:** Framewise relies on FFmpeg for media conversion. Changes in third-party platform access or extraction requirements may occasionally affect URL compatibility.
- **Timestamp and playback support:** clickable YouTube timestamp links are supported for YouTube sources, while uploaded local videos can be repositioned using the in-app player. Other URL types may be analysed without embedded playback, depending on their format and hosting platform.
- **Local database storage:** the ChromaDB index is stored locally and intentionally excluded from Git. Transcript indexes are therefore not shared when someone clones the repository.
- **Multilingual transcription performance:** Whisper supports multiple languages, but transcription speed and recognition quality can vary by language, accent, and recording conditions. The current setup has been primarily tested with English; non-English recordings may take longer to transcribe.
- **Whisper model selection:** the model size can be configured through `WHISPER_MODEL` according to the memory and computational resources available on the user's system. Larger models generally require more RAM/VRAM and processing time, whereas smaller models are lighter and faster.
- **Gemini model and API costs:** the project is currently configured to use `gemini-3.5-flash-lite` as a cost-conscious option. Newer or paid models were not selected by default because of API cost considerations. Users can change `GEMINI_MODEL` to another model supported by their API access; availability, quotas, and pricing may change.

## 🔭 Future work

Potential directions for future development include:

- **Visual video understanding:** extend Framewise beyond speech transcription by analysing selected video frames for scene context and visual information.
- **Broader media compatibility:** improve support for additional online platforms and provide more consistent playback and timestamp navigation across media sources.
- **Expanded language evaluation:** evaluate transcription quality and performance across more languages, accents, and recording conditions.
- **Persistent storage options:** explore ways to preserve uploaded media and transcript indexes when running Framewise in environments where local files may not persist.
- **Backend and deployment learning:** develop a more robust backend and deployment workflow as the project evolves.

"""Command-line entry point for Framewise."""

from dotenv import load_dotenv

from core.rag_engine import ask_question, build_rag_chain
from core.summarize import generate_title, summarize
from core.transcriber import transcribe_all_with_timestamps
from core.vector_store import get_meeting_id
from utils.audio_processor import process_input

load_dotenv()


def run_pipeline(source: str) -> dict:
    """Run the timestamp-aware Framewise pipeline for a URL or local media path."""
    print("Starting Framewise")
    chunks = process_input(source)
    transcription = transcribe_all_with_timestamps(chunks)
    transcript = transcription["text"]
    transcript_segments = transcription["segments"]

    print(f"Raw transcription (first 300 characters): {transcript[:300]}")
    title = generate_title(transcript)
    summary_text = summarize(transcript)

    meeting_id = get_meeting_id(transcript, transcript_segments)
    rag_chain = build_rag_chain(
        transcript,
        meeting_id=meeting_id,
        transcript_segments=transcript_segments,
    )

    return {
        "title": title,
        "transcript": transcript,
        "transcript_segments": transcript_segments,
        "summary": summary_text,
        "rag_chain": rag_chain,
        "meeting_id": meeting_id,
    }


if __name__ == "__main__":
    source = input("Enter a video/audio URL or local file path: ").strip()
    result = run_pipeline(source)

    print("\n" + "=" * 60)
    print(f"Framewise — {result['title']}")
    print(f"\nSummary:\n{result['summary']}")
    print("=" * 60)

    print("\nChat with your media (type 'exit' to quit)\n")
    rag_chain = result["rag_chain"]
    chat_history = []

    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break
        if not question:
            continue

        answer = ask_question(rag_chain, question, chat_history=chat_history)
        chat_history.append({"role": "user", "content": question})
        chat_history.append({"role": "assistant", "content": answer})
        print(f"\nFramewise: {answer}\n")

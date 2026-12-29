import os
from typing import Optional

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from core.vector_store import (
    build_vector_store,
    load_vector_store,
    get_meeting_id,
    build_bm25_index,
    get_hybrid_retrieval_results,
)

load_dotenv()


CHAT_HISTORY_WINDOW = 6
DENSE_RETRIEVAL_K = 15
BM25_RETRIEVAL_K = 15
FINAL_RETRIEVAL_K = 10
RRF_K = 60
DEBUG_RETRIEVAL = os.getenv("DEBUG_RETRIEVAL", "false").lower() == "true"


def get_llm():
    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        temperature=0,
    )


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS or HH:MM:SS."""
    total_seconds = max(0, int(float(seconds)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def format_docs(docs):
    """Include chunk time ranges in the evidence sent to Gemini."""
    formatted_docs = []
    for doc in docs:
        chunk_index = doc.metadata.get("chunk_index", "unknown")
        start = doc.metadata.get("start_seconds")
        end = doc.metadata.get("end_seconds")

        if start is not None and end is not None:
            timestamp = (
                f"{format_timestamp(start)}–{format_timestamp(end)}"
            )
            time_label = f" | Recording time: {timestamp}"
        else:
            time_label = " | Recording time: unavailable"

        formatted_docs.append(
            f"[Transcript chunk {chunk_index}{time_label}]\n{doc.page_content}"
        )
    return "\n\n".join(formatted_docs)

def format_chat_history(chat_history):
    """Format recent Streamlit/CLI messages for the contextualisation prompt."""
    if not chat_history:
        return ""

    recent_messages = chat_history[-CHAT_HISTORY_WINDOW:]
    formatted_messages = []
    for message in recent_messages:
        role = message.get("role", "user").capitalize()
        content = message.get("content", "").strip()
        if content:
            formatted_messages.append(f"{role}: {content}")

    return "\n".join(formatted_messages)


def _create_rag_chain(vector_store):
    llm = get_llm()
    parser = StrOutputParser()

    # Build BM25 once per recording, rather than rebuilding it for every question.
    bm25_index, bm25_documents, bm25_token_sets = build_bm25_index(vector_store)

    contextualize_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You rewrite a user's latest question as a standalone question for retrieval.
Use the conversation history only to resolve references such as "it", "they", or "that decision".
Do not answer the question. Do not add details that are not supported by the conversation.
If the latest question is already standalone, return it unchanged.
Return only the rewritten question, with no explanation.""",
            ),
            (
                "human",
                "Conversation history:\n{chat_history}\n\nLatest question:\n{question}",
            ),
        ]
    )
    contextualize_chain = contextualize_prompt | llm | parser

    answer_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are an expert media assistant. Answer the user's question
based ONLY on the transcript context provided below.

The conversation history is provided only to help understand references in the current question.
It is NOT an independent source of facts. Use the retrieved transcript context as the sole
source of factual information.

When asked what was finally selected, preferred, agreed, or decided, distinguish earlier
brainstorming and alternative suggestions from the final choice. Prefer an explicit final
selection or commitment in the discussion, including one made near the end of the discussion.
Do not present an earlier proposal as the final decision when the context shows a later choice.

If the answer is not found in the context, say:
"I could not find this information in the transcript."

Always be concise and precise. If quoting someone, mention it clearly.

When retrieved context includes recording time ranges, include a final line in your answer:
Source time: 12:34–12:58
Copy the exact start and end times from the most relevant retrieved passage(s).
If multiple passages support the answer, include the relevant ranges separated by commas.
Never invent, estimate, or alter a timestamp. If the retrieved context has no time metadata,
omit the Source time line.

Context from the source transcript:
{context}""",
            ),
            (
                "human",
                "Conversation history (for reference resolution only):\n{chat_history}\n\n"
                "User's current question:\n{question}",
            ),
        ]
    )
    answer_chain = answer_prompt | llm | parser

    def answer_with_retrieval(inputs):
        """Resolve the question, run hybrid retrieval, and generate an answer."""
        question = inputs.get("question", "").strip()
        if not question:
            raise ValueError("Question cannot be empty.")

        chat_history = format_chat_history(inputs.get("chat_history", []))
        standalone_question = question

        # Only call Gemini to contextualise when earlier conversation exists.
        if chat_history:
            rewritten_question = contextualize_chain.invoke(
                {
                    "chat_history": chat_history,
                    "question": question,
                }
            )
            standalone_question = rewritten_question.strip() or question

        retrieval_results, dense_debug, bm25_debug = get_hybrid_retrieval_results(
            vector_store=vector_store,
            bm25_index=bm25_index,
            bm25_documents=bm25_documents,
            bm25_token_sets=bm25_token_sets,
            query=standalone_question,
            dense_k=DENSE_RETRIEVAL_K,
            sparse_k=BM25_RETRIEVAL_K,
            final_k=FINAL_RETRIEVAL_K,
            rrf_k=RRF_K,
        )
        retrieved_docs = [item["doc"] for item in retrieval_results]

        if DEBUG_RETRIEVAL:
            print("\n" + "=" * 80)
            print("HYBRID RAG RETRIEVAL DEBUG")
            print(f"Original question: {question}")
            print(f"Standalone retrieval question: {standalone_question}")
            print(f"Dense candidates: {len(dense_debug)}")
            for rank, item in enumerate(dense_debug, start=1):
                print(
                    f"Dense rank {rank:>2} | chunk_index={item['chunk_index']} | "
                    f"Chroma distance={item['distance']:.6f}"
                )

            print("-" * 80)
            print(f"BM25 candidates: {len(bm25_debug)}")
            for rank, item in enumerate(bm25_debug, start=1):
                print(
                    f"BM25 rank {rank:>2} | chunk_index={item['chunk_index']} | "
                    f"BM25 score={item['score']:.6f}"
                )

            print("-" * 80)
            print(f"Final RRF results: {len(retrieval_results)}")
            for rank, item in enumerate(retrieval_results, start=1):
                document = item["doc"]
                print(
                    f"Final rank {rank:>2} | chunk_index="
                    f"{document.metadata.get('chunk_index', 'unknown')} | "
                    f"dense_rank={item['dense_rank']} | "
                    f"dense_distance={item['dense_distance']} | "
                    f"bm25_rank={item['bm25_rank']} | "
                    f"bm25_score={item['bm25_score']} | "
                    f"RRF score={item['rrf_score']:.6f}"
                )
                print(document.page_content)
                print("-" * 80)

        context = format_docs(retrieved_docs)

        return answer_chain.invoke(
            {
                "context": context,
                "chat_history": chat_history,
                "question": question,
            }
        )

    return RunnableLambda(answer_with_retrieval)


def build_rag_chain(
    transcript: str,
    meeting_id: Optional[str] = None,
    transcript_segments: Optional[list[dict]] = None,
):
    # Timestamp-aware collections use a separate schema fingerprint so older
    # text-only collections are not mistakenly reused without time metadata.
    stable_meeting_id = get_meeting_id(transcript, transcript_segments)
    vector_store = build_vector_store(
        transcript,
        meeting_id=stable_meeting_id,
        transcript_segments=transcript_segments,
    )
    return _create_rag_chain(vector_store)

def load_rag_chain(meeting_id: str):
    vector_store = load_vector_store(meeting_id)
    return _create_rag_chain(vector_store)


def ask_question(rag_chain, question: str, chat_history=None) -> str:
    print(f"Question : {question}")
    answer = rag_chain.invoke(
        {
            "question": question,
            "chat_history": chat_history or [],
        }
    )
    print(f"answer :{answer}")
    return answer

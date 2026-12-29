"""Persistent ChromaDB storage with timestamp-aware transcript retrieval."""

import hashlib
import json
import re
from pathlib import Path
from typing import Optional

import chromadb
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

# Resolve the database relative to this file, not the shell's current directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHROMA_DIR = PROJECT_ROOT / "vector_db"
# Keep the legacy prefix so existing local ChromaDB collections remain reusable.
COLLECTION_PREFIX = "meeting_"
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
INDEX_SCHEMA_VERSION = 2


def get_embeddings():
    """Create E5 embeddings using the required document/query prefixes."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={
            "prompt": "passage: ",
            "normalize_embeddings": True,
        },
        query_encode_kwargs={
            "prompt": "query: ",
            "normalize_embeddings": True,
        },
    )


def split_transcript(transcript: str) -> list[str]:
    """Split a transcript with the same configuration used for indexing."""
    if not transcript or not transcript.strip():
        raise ValueError("Cannot build a vector store from an empty transcript.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_text(transcript.strip())


def fingerprint_chunks(chunks: list[str]) -> str:
    """Return a stable SHA-256 fingerprint for ordered plain-text chunks."""
    payload = "\n<CHUNK_SEPARATOR>\n".join(chunks)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _normalise_segments(transcript_segments: list[dict]) -> list[dict]:
    """Validate and normalise Whisper segment dictionaries."""
    normalised = []
    for index, segment in enumerate(transcript_segments):
        text = str(segment.get("text", "")).strip()
        if not text:
            continue

        try:
            start = float(segment["start_seconds"])
            end = float(segment["end_seconds"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Transcript segment {index} is missing valid start/end timestamps."
            ) from exc

        if start < 0 or end < start:
            raise ValueError(f"Transcript segment {index} has an invalid time range.")

        normalised.append(
            {
                "text": text,
                "start_seconds": round(start, 3),
                "end_seconds": round(end, 3),
                "timestamp_precision": segment.get("timestamp_precision", "segment"),
                "language": str(segment.get("language", "unknown")),
            }
        )

    if not normalised:
        raise ValueError("No valid timestamped transcript segments were supplied.")

    normalised.sort(key=lambda item: (item["start_seconds"], item["end_seconds"]))
    return normalised


def _split_long_segment(segment: dict) -> list[dict]:
    """Split an unusually long Whisper segment while retaining its time interval."""
    if len(segment["text"]) <= CHUNK_SIZE:
        return [segment]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=0,
    )
    pieces = splitter.split_text(segment["text"])
    return [{**segment, "text": piece} for piece in pieces if piece.strip()]


def build_timestamped_documents(transcript_segments: list[dict]) -> list[Document]:
    """Group Whisper segments into retrieval chunks while preserving time ranges.

    Chunk boundaries stay aligned to Whisper segments. A small segment-level
    overlap is retained between neighbouring chunks, analogous to the previous
    50-character overlap used for plain-text indexing.
    """
    segments = _normalise_segments(transcript_segments)
    expanded_segments = [
        piece
        for segment in segments
        for piece in _split_long_segment(segment)
    ]

    grouped_chunks: list[list[dict]] = []
    current: list[dict] = []
    current_length = 0

    for segment in expanded_segments:
        segment_length = len(segment["text"])
        proposed_length = current_length + (1 if current else 0) + segment_length

        if current and proposed_length > CHUNK_SIZE:
            grouped_chunks.append(current)

            # Carry the final segment(s) forward until at least the configured
            # overlap has been retained. Whole Whisper segments are not sliced.
            overlap_segments = []
            overlap_length = 0
            for previous in reversed(current):
                overlap_segments.insert(0, previous)
                overlap_length += len(previous["text"]) + 1
                if overlap_length >= CHUNK_OVERLAP:
                    break

            current = overlap_segments
            current_length = sum(len(item["text"]) for item in current)
            current_length += max(0, len(current) - 1)
            while current and current_length + 1 + segment_length > CHUNK_SIZE:
                removed = current.pop(0)
                current_length -= len(removed["text"])
                if current:
                    current_length -= 1
            if not current:
                current_length = 0

        current.append(segment)
        current_length += segment_length + (1 if len(current) > 1 else 0)

    if current:
        grouped_chunks.append(current)

    documents = []
    for chunk_index, grouped_segments in enumerate(grouped_chunks):
        text = " ".join(item["text"] for item in grouped_segments).strip()
        if not text:
            continue

        start_seconds = min(item["start_seconds"] for item in grouped_segments)
        end_seconds = max(item["end_seconds"] for item in grouped_segments)
        precision = (
            "chunk"
            if any(item["timestamp_precision"] == "chunk" for item in grouped_segments)
            else "segment"
        )
        languages = sorted(
            {item["language"] for item in grouped_segments if item["language"]}
        )

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "chunk_index": chunk_index,
                    "start_seconds": round(start_seconds, 3),
                    "end_seconds": round(end_seconds, 3),
                    "timestamp_precision": precision,
                    "languages": ", ".join(languages) if languages else "unknown",
                },
            )
        )

    if not documents:
        raise ValueError("No timestamp-aware transcript chunks could be created.")

    return documents


def fingerprint_timestamped_documents(documents: list[Document]) -> str:
    """Fingerprint chunk text and time ranges to protect temporal index integrity."""
    ordered = sorted(
        documents,
        key=lambda document: int(document.metadata.get("chunk_index", -1)),
    )
    payload = [
        {
            "chunk_index": int(document.metadata["chunk_index"]),
            "text": document.page_content,
            # Quantise to 100 ms to avoid irrelevant floating-point noise.
            "start_ms": round(float(document.metadata["start_seconds"]) * 10) * 100,
            "end_ms": round(float(document.metadata["end_seconds"]) * 10) * 100,
            "timestamp_precision": document.metadata.get("timestamp_precision", "segment"),
        }
        for document in ordered
    ]
    canonical = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    versioned_payload = f"timestamp-index-v{INDEX_SCHEMA_VERSION}\n{canonical}"
    return hashlib.sha256(versioned_payload.encode("utf-8")).hexdigest()


def _validate_transcript_alignment(transcript: str, transcript_segments: list[dict]) -> None:
    """Ensure the timestamped segments reconstruct the plain transcript text."""
    normalised_segments = _normalise_segments(transcript_segments)
    segment_text = " ".join(item["text"] for item in normalised_segments)
    plain_text = " ".join((transcript or "").split())
    reconstructed_text = " ".join(segment_text.split())

    if plain_text != reconstructed_text:
        raise ValueError(
            "The plain transcript does not match the supplied timestamped Whisper segments. "
            "Refusing to index mismatched text and timestamps."
        )


def get_meeting_id(
    transcript: str, transcript_segments: Optional[list[dict]] = None
) -> str:
    """Return a stable ID; timestamp-aware indexes have a separate schema fingerprint."""
    if transcript_segments:
        _validate_transcript_alignment(transcript, transcript_segments)
        documents = build_timestamped_documents(transcript_segments)
        return fingerprint_timestamped_documents(documents)
    return fingerprint_chunks(split_transcript(transcript))


def _fingerprint_collection(collection) -> Optional[str]:
    """Fingerprint a collection according to its indexing schema."""
    stored = collection.get(include=["documents", "metadatas"])
    documents = stored.get("documents") or []
    metadatas = stored.get("metadatas") or [{} for _ in documents]

    if not documents or len(documents) != len(metadatas):
        return None

    indexed = []
    for content, metadata in zip(documents, metadatas):
        metadata = metadata or {}
        chunk_index = metadata.get("chunk_index")
        if not isinstance(chunk_index, int):
            return None
        indexed.append((chunk_index, content or "", metadata))

    indexed.sort(key=lambda item: item[0])
    indices = [index for index, _, _ in indexed]
    if len(indices) != len(set(indices)):
        return None

    collection_metadata = collection.metadata or {}
    try:
        schema_version = int(collection_metadata.get("index_schema_version", 1))
    except (TypeError, ValueError):
        return None

    if schema_version >= 2:
        timestamped_documents = []
        for chunk_index, content, metadata in indexed:
            if "start_seconds" not in metadata or "end_seconds" not in metadata:
                return None
            timestamped_documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "chunk_index": chunk_index,
                        "start_seconds": metadata["start_seconds"],
                        "end_seconds": metadata["end_seconds"],
                        "timestamp_precision": metadata.get("timestamp_precision", "segment"),
                    },
                )
            )
        return fingerprint_timestamped_documents(timestamped_documents)

    return fingerprint_chunks([content for _, content, _ in indexed])


def _find_matching_collection(client, fingerprint: str) -> Optional[str]:
    """Find an existing collection with exactly matching indexed content and times."""
    for name in _collection_names(client):
        if not name.startswith(COLLECTION_PREFIX):
            continue
        collection = client.get_collection(name=name)
        if _fingerprint_collection(collection) == fingerprint:
            return name
    return None

def get_collection_name(meeting_id: str) -> str:
    """Build a valid, deterministic Chroma collection name from the stable source ID."""
    if not meeting_id:
        raise ValueError("A source ID is required to identify its vector collection.")

    # Also accept a collection name when loading older saved session references.
    if meeting_id.startswith(COLLECTION_PREFIX):
        collection_name = meeting_id
        suffix = collection_name[len(COLLECTION_PREFIX):]
        if not re.fullmatch(r"[a-zA-Z0-9]+", suffix):
            raise ValueError("Invalid Chroma collection name.")
        if len(collection_name) > 63:
            raise ValueError("Collection name is too long for ChromaDB.")
        return collection_name

    normalized_id = meeting_id.replace("-", "")
    if not re.fullmatch(r"[a-fA-F0-9]+", normalized_id):
        raise ValueError("The source ID must be a hexadecimal fingerprint or UUID.")

    # Chroma collection names have a maximum length of 63 characters.
    # Keep 48 hex characters after the 'meeting_' prefix.
    return f"{COLLECTION_PREFIX}{normalized_id[:48]}"


def _get_client():
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def _collection_names(client) -> list[str]:
    """Support Chroma versions that return names or Collection objects."""
    listed = client.list_collections()
    return sorted(item.name if hasattr(item, "name") else str(item) for item in listed)



def build_vector_store(
    transcript: str,
    meeting_id: Optional[str] = None,
    transcript_segments: Optional[list[dict]] = None,
) -> Chroma:
    """Create or reuse a source-specific collection, including timestamp metadata when supplied."""
    if not transcript or not transcript.strip():
        raise ValueError("Cannot build a vector store from an empty transcript.")

    if transcript_segments:
        _validate_transcript_alignment(transcript, transcript_segments)
        documents = build_timestamped_documents(transcript_segments)
        fingerprint = fingerprint_timestamped_documents(documents)
        schema_version = INDEX_SCHEMA_VERSION
    else:
        chunks = split_transcript(transcript)
        documents = [
            Document(page_content=chunk, metadata={"chunk_index": index})
            for index, chunk in enumerate(chunks)
        ]
        fingerprint = fingerprint_chunks(chunks)
        schema_version = 1

    # Always derive the collection identity from the actual indexed payload.
    stable_meeting_id = fingerprint
    deterministic_name = get_collection_name(stable_meeting_id)

    client = _get_client()
    names = _collection_names(client)
    embeddings = get_embeddings()

    if deterministic_name in names:
        existing = client.get_collection(name=deterministic_name)
        if _fingerprint_collection(existing) != fingerprint:
            raise RuntimeError(
                f"Collection '{deterministic_name}' exists but its indexed content "
                "or timestamp metadata does not match. No data was overwritten."
            )
        selected_name = deterministic_name
        print(f"Reusing Chroma collection: {selected_name}")
    else:
        selected_name = _find_matching_collection(client, fingerprint)
        if selected_name:
            print(f"Reusing existing Chroma collection: {selected_name}")
        else:
            for index, document in enumerate(documents):
                document.metadata.update(
                    {
                        "chunk_index": index,
                        "meeting_id": stable_meeting_id,
                        "transcript_fingerprint": fingerprint,
                        "embedding_model": EMBEDDING_MODEL,
                        "chunk_size": CHUNK_SIZE,
                        "chunk_overlap": CHUNK_OVERLAP,
                        "index_schema_version": schema_version,
                    }
                )

            print(f"Creating new Chroma collection: {deterministic_name}")
            Chroma.from_documents(
                documents=documents,
                embedding=embeddings,
                collection_name=deterministic_name,
                client=client,
                collection_metadata={
                    "transcript_fingerprint": fingerprint,
                    "embedding_model": EMBEDDING_MODEL,
                    "chunk_size": CHUNK_SIZE,
                    "chunk_overlap": CHUNK_OVERLAP,
                    "index_schema_version": schema_version,
                    "timestamps_enabled": bool(transcript_segments),
                },
            )
            selected_name = deterministic_name

    return Chroma(
        collection_name=selected_name,
        embedding_function=embeddings,
        client=client,
    )

def load_vector_store(meeting_id: str) -> Chroma:
    """Load a collection by stable fingerprint or an older collection ID."""
    if not meeting_id:
        raise ValueError("A source ID is required to load a media-specific vector store.")

    client = _get_client()
    names = _collection_names(client)
    requested_name = get_collection_name(meeting_id)

    if requested_name in names:
        selected_name = requested_name
    elif len(meeting_id.replace("-", "")) >= 48:
        # A fingerprint may refer to a legacy random-UUID collection.
        selected_name = _find_matching_collection(client, meeting_id.replace("-", ""))
        if not selected_name:
            raise ValueError("No Chroma collection found for this transcript fingerprint.")
    else:
        raise ValueError(f"Chroma collection '{requested_name}' does not exist.")

    return Chroma(
        collection_name=selected_name,
        embedding_function=get_embeddings(),
        client=client,
    )


def get_retrieval_results(vector_store: Chroma, query: str, k: int = 4):
    """Return dense retrieval documents with Chroma distance scores."""
    return vector_store.similarity_search_with_score(query, k=k)


def tokenize_text(text: str) -> list[str]:
    """Tokenize text for BM25 while retaining Unicode words and numbers."""
    return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


def build_bm25_index(vector_store: Chroma):
    """Build an in-memory BM25 index from the current recording's Chroma documents."""
    stored_data = vector_store.get(include=["documents", "metadatas"])
    contents = stored_data.get("documents") or []
    metadatas = stored_data.get("metadatas") or [{} for _ in contents]

    documents = []
    tokenized_documents = []

    for content, metadata in zip(contents, metadatas):
        if not content or not content.strip():
            continue

        metadata = metadata or {}
        documents.append(Document(page_content=content, metadata=metadata))
        tokenized_documents.append(tokenize_text(content))

    if not documents:
        raise ValueError("Cannot build a BM25 index because the source collection is empty.")

    bm25_index = BM25Okapi(tokenized_documents)
    token_sets = [set(tokens) for tokens in tokenized_documents]
    return bm25_index, documents, token_sets


def get_hybrid_retrieval_results(
    vector_store: Chroma,
    bm25_index: BM25Okapi,
    bm25_documents: list,
    bm25_token_sets: list,
    query: str,
    dense_k: int = 15,
    sparse_k: int = 15,
    final_k: int = 10,
    rrf_k: int = 60,
):
    """Combine E5 dense retrieval and BM25 sparse retrieval using RRF."""
    total_documents = len(bm25_documents)
    if total_documents == 0:
        return [], [], []

    dense_results = vector_store.similarity_search_with_score(
        query,
        k=min(dense_k, total_documents),
    )

    dense_debug = []
    candidates = {}

    def get_document_key(document):
        chunk_index = document.metadata.get("chunk_index")
        if chunk_index is not None:
            return str(chunk_index)
        return document.page_content

    for rank, (document, distance) in enumerate(dense_results, start=1):
        key = get_document_key(document)
        candidates.setdefault(
            key,
            {
                "doc": document,
                "dense_rank": None,
                "dense_distance": None,
                "bm25_rank": None,
                "bm25_score": None,
            },
        )
        candidates[key]["dense_rank"] = rank
        candidates[key]["dense_distance"] = float(distance)
        dense_debug.append(
            {
                "chunk_index": document.metadata.get("chunk_index", "unknown"),
                "distance": float(distance),
            }
        )

    query_tokens = tokenize_text(query)
    bm25_debug = []

    if query_tokens:
        bm25_scores = bm25_index.get_scores(query_tokens)
        query_token_set = set(query_tokens)
        matching_indices = [
            index
            for index, document_tokens in enumerate(bm25_token_sets)
            if document_tokens.intersection(query_token_set)
        ]
        matching_indices.sort(key=lambda index: bm25_scores[index], reverse=True)
        sparse_indices = matching_indices[:min(sparse_k, len(matching_indices))]

        for rank, index in enumerate(sparse_indices, start=1):
            document = bm25_documents[index]
            key = get_document_key(document)
            candidates.setdefault(
                key,
                {
                    "doc": document,
                    "dense_rank": None,
                    "dense_distance": None,
                    "bm25_rank": None,
                    "bm25_score": None,
                },
            )
            candidates[key]["bm25_rank"] = rank
            candidates[key]["bm25_score"] = float(bm25_scores[index])
            bm25_debug.append(
                {
                    "chunk_index": document.metadata.get("chunk_index", "unknown"),
                    "score": float(bm25_scores[index]),
                }
            )

    fused_results = []
    for candidate in candidates.values():
        rrf_score = 0.0
        if candidate["dense_rank"] is not None:
            rrf_score += 1 / (rrf_k + candidate["dense_rank"])
        if candidate["bm25_rank"] is not None:
            rrf_score += 1 / (rrf_k + candidate["bm25_rank"])

        candidate["rrf_score"] = rrf_score
        fused_results.append(candidate)

    fused_results.sort(
        key=lambda item: (
            -item["rrf_score"],
            item["dense_rank"] if item["dense_rank"] is not None else float("inf"),
            item["bm25_rank"] if item["bm25_rank"] is not None else float("inf"),
        )
    )

    return fused_results[:final_k], dense_debug, bm25_debug


def get_retriever(vector_store: Chroma, k: int = 4):
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )

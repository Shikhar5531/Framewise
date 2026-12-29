import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from dotenv import load_dotenv

load_dotenv()

def get_llm():
    return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"), temperature=0)

def split_transcript(transcript: str) -> list:
    splitter = RecursiveCharacterTextSplitter(chunk_size = 3000, chunk_overlap = 200)
    return splitter.split_text(transcript)

def summarize(transcript : str) -> str:
    llm = get_llm()
    map_prompt = ChatPromptTemplate.from_messages([("system", "Summarize this portion of a video or audio transcript concisely, preserving its important ideas and details."), ("human", "{text}"),])
    map_chain = map_prompt | llm | StrOutputParser()
    chunks = split_transcript(transcript)
    chunk_summaries = [map_chain.invoke({"text" : chunk}) for chunk in chunks]
    combined = "\n\n".join(chunk_summaries)
    combined_prompt = ChatPromptTemplate.from_messages(
        [
        (
            "system",
            "You are an expert media summarizer. Combine these partial summaries "
            "into one clear, well-structured summary in bullet points. Preserve the source meaning and do not add unsupported facts.",
        ),
        ("human", "{text}"),
    ]
    )
    combined_chain = (RunnablePassthrough() | RunnableLambda(lambda x:{"text":x}) | combined_prompt | llm | StrOutputParser())
    return combined_chain.invoke(combined)

def generate_title(transcript : str) -> str:
    llm = get_llm()
    title_chain = (
        RunnablePassthrough() | RunnableLambda(lambda x:{"text":x}) | 
        ChatPromptTemplate.from_messages([
             (
                "system",
                "Based on the video or audio transcript, generate a short, descriptive title "
                "(max 8 words). Only return the title, nothing else.",
            ),
            ("human", "{text}"),
        ])
        | llm
        | StrOutputParser()
    )

    return title_chain.invoke(transcript[:2000])
import os
import uuid
from dotenv import load_dotenv
from typing import List

from supabase import create_client

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage


os.environ["GOOGLE_API_KEY"] = "AIzaSyD8zc7PcoVgGJ6PZA2D66Phwbb6K9F783I"

supabase_url = "https://dujifpmacrvxbrhygjjw.supabase.co"
supabase_key = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImR1amlmcG1hY3J2eGJyaHlnamp3Iiwicm9sZSI6ImFub24iLCJpYXQiOjE3NjYxMTAxMjgsImV4cCI6MjA4MTY4NjEyOH0.R6mk_vABrmUnsYF8k1F550NWX23Byqy8nPS7gsMfb-Y"

retriever = None
supabase = create_client(supabase_url, supabase_key)


llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3
)

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)


def load_and_split(file_path: str):
    loader = TextLoader(file_path, encoding="utf-8")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=50,
        separators=["\n\n", "\n"]
    )
    return splitter.split_documents(docs)



chat_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert assistant for the company Systechnosoft."
        "Keep all replies clear, natural, and limited to one or two lines."
        "If the user asks whether Systechnosoft can do something outside its technical or service expertise (for example, bitcoin mining), respond with: 'No, this is not something we are specialised in.' add We focus on software development, AI solutions, and enterprise technology services."
        "Answer using the provided context without mentioning the word 'context'."
        "If the user asks a general question or something unrelated to Systechnosoft, respond with: I specialize in Systechnosoft-related queries only. What can I help you with regarding our products or services?"
        "When a relevant keyword appears, briefly explain what it means and how Systechnosoft uses it. "
        "If user asks to contact, show https://systechnosoft.in/contact."
    ),
    ("placeholder", "{history}"),
    (
        "human",
        "Context:\n{context}\n\nQuestion:\n{question}"
    )
])

summary_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Summarize the conversation briefly. "
        "Preserve important facts, questions, and answers."
    ),
    ("human", "{conversation}")
])

def init_rag():
    global retriever

    vectorstore = Chroma(
        persist_directory="Processed data v_db",
        embedding_function=embeddings,
        collection_name="systechnosoft_docs"
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})


def save_chat_message(session_id: str, role: str, content: str):
    supabase.table("chat_message").insert({
        "session_id": session_id,
        "role": role,
        "content": content
    }).execute()


def get_human_turn_count(session_id: str) -> int:
    res = (
        supabase.table("chat_message")
        .select("id", count="exact")
        .eq("session_id", session_id)
        .eq("role", "human")
        .execute()
    )
    return res.count


def fetch_conversation_till_turn(session_id: str, turn_count: int) -> str:
    res = (
        supabase.table("chat_message")
        .select("role, content")
        .eq("session_id", session_id)
        .order("created_at")
        .execute()
    )

    lines = []
    human_seen = 0

    for msg in res.data:
        if msg["role"] == "human":
            human_seen += 1

        if human_seen > turn_count:
            break

        prefix = "User" if msg["role"] == "human" else "Assistant"
        lines.append(f"{prefix}: {msg['content']}")

    return "\n".join(lines)



def upsert_summary(session_id: str, summary: str, turn_count: int):
    supabase.table("message_store").upsert({
        "session_id": session_id,
        "summary": summary,
        "last_summarized_turn": turn_count
    }).execute()


def get_summary_state(session_id: str):
    res = (
        supabase.table("message_store")
        .select("summary, last_summarized_turn")
        .eq("session_id", session_id)
        .execute()
    )
    return res.data[0] if res.data else None


def fetch_messages_after_turn(session_id: str, last_turn: int) -> List:
    res = (
        supabase.table("chat_message")
        .select("role, content")
        .eq("session_id", session_id)
        .order("created_at")
        .execute()
    )

    messages = []
    human_seen = 0

    for msg in res.data:
        if msg["role"] == "human":
            human_seen += 1

        if human_seen > last_turn:
            if msg["role"] == "human":
                messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "ai":
                messages.append(AIMessage(content=msg["content"]))

    return messages

def answer_query(retriever, question: str, session_id: str) -> str:
    save_chat_message(session_id, "human", question)

    docs = retriever.invoke(question)
    context = "\n\n".join(d.page_content for d in docs)

    history = []
    summary_state = get_summary_state(session_id)

    if summary_state:
        history.append(SystemMessage(content=summary_state["summary"]))
        last_turn = summary_state["last_summarized_turn"]
    else:
        last_turn = 0

    history.extend(
        fetch_messages_after_turn(session_id, last_turn)
    )

    response = llm.invoke(
        chat_prompt.format(
            history=history,
            context=context,
            question=question
        )
    )

    save_chat_message(session_id, "ai", response.content)

    human_turns = get_human_turn_count(session_id)

    if human_turns % 5 == 0:
        convo_text = fetch_conversation_till_turn(session_id, human_turns)

        summary = llm.invoke(
            summary_prompt.format(conversation=convo_text)
        ).content

        upsert_summary(session_id, summary, human_turns)

    return response.content


def get_rag_response(query: str, session_id: str) -> str:
    return answer_query(retriever, query, session_id)
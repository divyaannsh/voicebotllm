"""
RAG Voice Bot — Ask questions from documents using voice
Stack: Groq (LLM + STT) · LangChain · FAISS · Gradio · gTTS
Author: Divyansh Srivastava
"""

import os
import tempfile
from dotenv import load_dotenv
import gradio as gr
from gtts import gTTS
from groq import Groq

# Load environment variables from .env file
load_dotenv()

# Disable Hugging Face tokenizers parallelism warning
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.chains import RetrievalQA
from langchain_groq import ChatGroq

# ── CONFIG ──────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
EMBED_MODEL  = "sentence-transformers/all-MiniLM-L6-v2"  # free, local
LLM_MODEL    = "llama-3.1-8b-instant"   # Groq free tier model

# ── GLOBALS ──────────────────────────────────────────────────────────────────
vector_store = None
qa_chain     = None
groq_client  = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

# ── HELPERS ──────────────────────────────────────────────────────────────────

def load_documents(files):
    """Load PDFs and TXT files, chunk them, build FAISS index and switch tabs."""
    global vector_store, qa_chain

    if not files:
        return "❌ Please upload at least one document.", gr.Tabs(selected=0)

    all_docs = []
    for file in files:
        path = file.name
        if path.endswith(".pdf"):
            loader = PyPDFLoader(path)
        else:
            loader = TextLoader(path, encoding="utf-8")
        all_docs.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks   = splitter.split_documents(all_docs)

    embeddings  = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vector_store = FAISS.from_documents(chunks, embeddings)

    llm = ChatGroq(
        model=LLM_MODEL,
        groq_api_key=GROQ_API_KEY,
        temperature=0.2,
    )
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs={"k": 4}),
        return_source_documents=False,
    )

    status_msg = f"✅ Indexed {len(chunks)} chunks from {len(files)} file(s). Ready to answer!"
    return status_msg, gr.Tabs(selected=1)


def transcribe_audio(audio_path: str) -> str:
    """Use Groq Whisper to transcribe voice input."""
    if not groq_client:
        return ""
    with open(audio_path, "rb") as f:
        result = groq_client.audio.transcriptions.create(
            file=(os.path.basename(audio_path), f),
            model="whisper-large-v3",
            language="en",
        )
    return result.text.strip()


def text_to_speech(text: str) -> str:
    """Convert answer text to MP3 using gTTS, return file path."""
    tts  = gTTS(text=text, lang="en", slow=False)
    path = tempfile.mktemp(suffix=".mp3")
    tts.save(path)
    return path


def answer_from_text(question: str):
    """Answer a typed question using the RAG chain."""
    if not qa_chain:
        return "", "⚠️ No documents loaded. Please upload and index documents first.", None
    if not question.strip():
        return "", "⚠️ Please type or speak a question.", None

    response = qa_chain.invoke(question)
    answer = response["result"]
    audio  = text_to_speech(answer)
    return "", answer, audio


def answer_from_voice(audio_path):
    """Transcribe voice → RAG answer → TTS reply."""
    if not groq_client:
        return "", "❌ Groq API Key is not set in environment variables.", None
    if audio_path is None:
        return "", "⚠️ No audio detected.", None

    question = transcribe_audio(audio_path)
    if not question:
        return "", "⚠️ Could not transcribe audio.", None

    _, answer, audio = answer_from_text(question)
    return question, answer, audio


# ── UI ───────────────────────────────────────────────────────────────────────

CSS = """
.container { max-width: 900px; margin: auto; padding-top: 2rem; }
.header { text-align: center; margin-bottom: 2rem; }
.header h1 { font-size: 2.5rem; font-weight: 800; background: linear-gradient(90deg, #6c63ff, #3f3d56); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.header p { color: #666; font-size: 1.1rem; }
.section-card { background: white; border-radius: 16px; padding: 24px; border: 1px solid #f0f0f0; box-shadow: 0 4px 12px rgba(0,0,0,0.03); margin-bottom: 24px; }
.status-msg { font-weight: 600; padding: 10px; border-radius: 8px; margin-top: 10px; }
.footer { text-align: center; margin-top: 3rem; color: #999; font-size: 0.9rem; }
"""

with gr.Blocks(title="RAG Voice Bot | AI Document Assistant") as demo:
    with gr.Column(elem_classes="container"):
        # Header
        with gr.Group(elem_classes="header"):
            gr.Markdown("# 🎙️ RAG Voice Bot")
            gr.Markdown("Ask questions from your documents using voice or text. Get instant spoken replies.")

        with gr.Tabs() as tabs:
            # Tab 1: Knowledge Base
            with gr.TabItem("📁 Step 1: Build Knowledge Base", id=0):
                with gr.Group(elem_classes="section-card"):
                    gr.Markdown("### 📄 Upload Documents\nUpload your PDF or Text files to create a searchable index.")
                    file_upload = gr.File(
                        file_count="multiple", 
                        file_types=[".pdf", ".txt"], 
                        label="Drop PDF/TXT files here",
                        elem_id="file-drop"
                    )
                    index_btn = gr.Button("📥 Process & Index Documents", variant="primary", size="lg")
                    index_status = gr.Markdown(value="*Awaiting documents...*", elem_classes="status-msg")
                    
                    index_btn.click(load_documents, inputs=file_upload, outputs=[index_status, tabs])

            # Tab 2: Chat
            with gr.TabItem("💬 Step 2: Ask Questions", id=1):
                with gr.Group(elem_classes="section-card"):
                    with gr.Row():
                        with gr.Column(scale=1):
                            gr.Markdown("### ✍️ Ask via Text")
                            text_input = gr.Textbox(
                                placeholder="e.g., What is the summary of this document?", 
                                label="Type your question",
                                lines=2
                            )
                            text_btn = gr.Button("🔍 Get Answer", variant="primary")
                        
                        with gr.Column(scale=1):
                            gr.Markdown("### 🎙️ Ask via Voice")
                            voice_input = gr.Audio(
                                sources=["microphone"], 
                                type="filepath", 
                                label="Record your question",
                                streaming=False
                            )
                            voice_btn = gr.Button("🎤 Transcribe & Answer", variant="primary")

                # Shared Answer Section
                with gr.Group(elem_classes="section-card"):
                    gr.Markdown("### 🤖 Assistant's Reply")
                    with gr.Row():
                        with gr.Column(scale=2):
                            transcribed_q = gr.Textbox(label="Transcribed Question (if voice)", interactive=False)
                            answer_output = gr.Textbox(label="Text Answer", lines=6, interactive=False)
                        with gr.Column(scale=1):
                            audio_output = gr.Audio(label="🔊 Spoken Answer", type="filepath", interactive=False)

                    # Wire up events
                    text_btn.click(
                        answer_from_text, 
                        inputs=text_input, 
                        outputs=[transcribed_q, answer_output, audio_output]
                    )
                    voice_btn.click(
                        answer_from_voice, 
                        inputs=voice_input, 
                        outputs=[transcribed_q, answer_output, audio_output]
                    )

        # Footer
        gr.Markdown(
            "Built with ❤️ by Divyansh Srivastava · "
            "Powered by Groq LLaMA 3.1 & Whisper · LangChain · FAISS",
            elem_classes="footer"
        )

if __name__ == "__main__":
    demo.launch(share=True, css=CSS)

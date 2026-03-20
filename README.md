# 🎙️ RAG Voice Bot

Ask questions from your documents using voice or text and get instant spoken replies. Powered by **Groq (Whisper + LLaMA 3.1)**, **LangChain**, and **FAISS**.

## 🚀 Demo
You can try the live demo here (expires in 1 week): [Live Demo](https://6fcb02a10daeface2c.gradio.live)

## ✨ Features
- **Voice-to-Voice RAG**: Speak your question and hear the answer.
- **Text Support**: Traditional text-based Q&A with audio playback.
- **Multi-Document Support**: Upload multiple PDF or TXT files.
- **Fast Inference**: Powered by Groq for ultra-fast response times.
- **Modern UI**: Beautiful and intuitive Gradio interface.

## 🛠️ Tech Stack
- **LLM**: Groq (Llama 3.1 8B)
- **STT**: Groq Whisper (whisper-large-v3)
- **TTS**: gTTS (Google Text-to-Speech)
- **Framework**: LangChain
- **Vector Store**: FAISS
- **Embeddings**: HuggingFace (sentence-transformers)
- **UI**: Gradio

## ⚙️ Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/divyaannsh/voicebotllm.git
cd voicebotllm
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Environment Variables
Create a `.env` file in the root directory and add your Groq API Key:
```env
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Run the Application
```bash
python app.py
```

## 📄 License
MIT License - Built by [Divyansh Srivastava](https://github.com/divyanshsrivastav72)

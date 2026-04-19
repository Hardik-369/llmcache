# CacheX: Enterprise Semantic Cache for AI APIs

![CacheX Dashboard](https://img.shields.io/badge/Status-Production--Ready-emerald)
![License](https://img.shields.io/badge/License-MIT-blue)

**CacheX** is a lightweight, high-performance semantic cache designed for any AI API. It acts as an intelligent middleware that uses Locality Sensitive Hashing (LSH) and Vector Embeddings to detect semantically similar prompts, reducing API costs and latency for your AI applications.

## ✨ Key Features

- 🧠 **Semantic Matching**: Beyond exact-string matching; uses BERT embeddings to find similar intent.
- ⚡ **Ultra-Fast LSH**: Uses Random Projection Hashing for sub-millisecond retrieval.
- 🎨 **Modern SaaS UI**: A professional light-themed dashboard for real-time monitoring and configuration.
- 🔌 **Plug-and-Play**: Works with OpenAI, Anthropic, Mistral, NVIDIA NIM, and custom endpoints like OpenRouter.
- 🗄️ **Persistent & Lightweight**: Powered by SQLite3 (no external vector DB required).

## 🚀 Quick Start

### Installation
```bash
pip install -r requirements.txt
```

### Start the Dashboard
```bash
python -m llmcache.cli.main run --port 5000
```
Open `http://localhost:5000` to configure and test your cache.

---

## ☁️ Deployment on Render

1. **New Web Service**: Connect your GitHub repository to Render.
2. **Configuration**: 
   - **Environment**: Python
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn llmcache.api.server:app`
3. **Persistent Disk**: Add a **Render Disk** (e.g. 1GB) mounted at `/data`.
4. **Environment Variables**:
   - `LLM_PROVIDER`: `openai` (or `custom`, `anthropic`, etc.)
   - `LLM_API_KEY`: Your provider key.
   - `LLM_BASE_URL`: (Optional) For custom endpoints like NVIDIA.

---

## 🤖 Integration with Claude Code

To use CacheX as a "plug-and-play" tool within **Claude Code**, follow these steps:

### 1. Add it as a Tool
Save the following script as `cache_tool.py` in your project:

```python
import sys
import requests

def query_cache(prompt):
    res = requests.post("YOUR_DEPLOYED_URL/query", json={"prompt": prompt})
    return res.json()["response"]

if __name__ == "__main__":
    print(query_cache(sys.argv[1]))
```

### 2. Instruct Claude
Tell Claude: *"Whenever you need to generate text or code, use `python cache_tool.py 'your prompt'` to check if a similar response is already cached. This will save credits and speed up development."*

---

## 🛠️ Tech Stack
- **Backend**: Flask, SQLite3, NumPy
- **NLP**: Sentence-Transformers (BERT)
- **Frontend**: Tailwind CSS, Google Fonts (Outfit)
- **Deployment**: Render, Gunicorn

## 📄 License
MIT License. Feel free to use and extend.

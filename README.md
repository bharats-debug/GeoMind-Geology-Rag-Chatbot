# 🪨 GeoMind — AI-Powered Geology Research Assistant

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.58+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3+-1C3C3C?style=for-the-badge&logo=chainlink&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Persistent-orange?style=for-the-badge)
![Groq](https://img.shields.io/badge/Groq-LLaMA_3.3_70B-F55036?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**A domain-specific RAG chatbot that retrieves cited, scientifically precise answers from 32 geology textbooks and papers — powered by LLaMA 3.3 70B via Groq.**

[Live Demo](#) · [Report Bug](#) · [Request Feature](#)

</div>

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Tech Stack](#-tech-stack)
- [Architecture](#-architecture)
- [Knowledge Base](#-knowledge-base)
- [Project Structure](#-project-structure)
- [Local Setup](#-local-setup)
- [Building the Vector Database](#-building-the-vector-database)
- [Deployment](#-deployment-streamlit-community-cloud)
- [Environment Variables](#-environment-variables)
- [How It Works](#-how-it-works)
- [Known Limitations](#-known-limitations)
- [Future Scope](#-future-scope)

---

## 🔭 Overview

GeoMind is a **Retrieval-Augmented Generation (RAG)** chatbot built specifically for the geology domain. Unlike general-purpose LLMs that hallucinate scientific facts, GeoMind grounds every answer in real textbook content retrieved via semantic search.

**The core problem it solves:**
- Geology students navigate thousands of pages across multiple textbooks with no unified access point
- General LLMs (GPT-4, etc.) fabricate mineral properties, chemical formulas, and formation conditions
- No existing AI tool is purpose-built for petrology, sedimentology, structural geology, and economic mineralogy

**How GeoMind fixes this:**  
It embeds 32 authoritative geology PDFs into a ChromaDB vector store. At query time, the 4 most semantically relevant chunks are retrieved and injected into a structured prompt before the LLM ever generates a word — making hallucination structurally impossible for well-covered topics.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🔎 **Semantic Search** | Vector similarity search across all 32 sources — not just keyword matching |
| 📄 **Research Paper Upload** | Upload any PDF/DOCX paper; GeoMind cross-references it with textbooks in real time using FAISS |
| 📊 **Retrieval Strength Badge** | Every answer shows a `Strong ●` / `Moderate ◑` / `Weak ◌` score so you always know how grounded the response is |
| 🗂️ **Citation Cards** | Expandable source excerpts — every claim is traceable to the exact textbook and page number |
| 💬 **Multi-turn Chat** | Maintains conversation history across up to 10 turns for follow-up questions |
| 🌗 **Dark / Light Mode** | Full sky-blue ocean theme with one-click toggle |
| ☁️ **Cloud-ready** | Pre-built vector DB downloaded from Google Drive on first start — no PDFs in the repo |

---

## 🛠️ Tech Stack

```
Frontend         →  Streamlit + custom CSS (dark ocean theme, animations)
RAG Orchestration→  LangChain (ChatPromptTemplate, MessagesPlaceholder, streaming)
LLM              →  LLaMA 3.3 70B via Groq API (temperature 0.2, streaming)
Embeddings       →  HuggingFace all-MiniLM-L6-v2 (normalized cosine similarity)
Vector Store     →  ChromaDB (persistent, textbooks) + FAISS (session, uploaded paper)
PDF Parsing      →  PyMuPDF (page-level metadata preserved)
DB Delivery      →  Google Drive + gdown (handles large-file confirmation page)
Deployment       →  Streamlit Community Cloud + GitHub CI/CD
```

---

## 🏗️ Architecture

```
User Query
    │
    ▼
Embed Query (all-MiniLM-L6-v2)
    │
    ├──► ChromaDB similarity_search(k=4)  ← textbook chunks
    └──► FAISS similarity_search(k=4)     ← uploaded paper (if any)
    │
    ▼
Build Context Block
    [TB-1] source_name, p.42 → chunk text
    [TB-2] source_name, p.87 → chunk text
    [UP-1] uploaded_paper, p.3 → chunk text
    │
    ▼
LangChain ChatPromptTemplate
    System prompt + chat history + question + context block
    │
    ▼
Groq API → LLaMA 3.3 70B (streaming)
    │
    ▼
Streamlit UI — streamed response + strength badge + citation cards
```

**Cold Start Flow (Streamlit Cloud):**
```
App starts → chroma_db/ missing → gdown downloads chroma_db.zip from Drive
           → zipfile extracts → Chroma loads → @st.cache_resource caches → Ready
```

---

## 📚 Knowledge Base

GeoMind is built on **32 geology PDFs** covering the full undergraduate curriculum:

### Full Textbooks
- Geochemistry — *William M. White*
- Global Tectonics — *Kearey, Klepeis & Vine*
- Ore Geology & Industrial Minerals — *Evans*
- Principles of Igneous & Metamorphic Petrology
- Principles of Sedimentology & Stratigraphy

### Chapter-level References
Convergent / Divergent / Transform Plate Boundaries · Igneous Rocks · Metamorphic Rocks · Sedimentary Rocks · Minerals · Glacier Systems · River Systems · Slope Systems · Shoreline Systems · Eolian Systems · Seismicity & Earth's Interior · Geologic Time · Hotspots & Mantle Plumes · Geologic Systems · Groundwater Systems

### Applied & Planetary
Tectonics & Landscapes · Structure of Rock Bodies · Earth Materials: Introduction to Mineralogy · Earth's Resources · Other Planets · Planet Earth · The Atmosphere–Ocean System · Weathering · Evolution — What the Fossils Say

**Chunking parameters:** 800 tokens / chunk · 150 token overlap · ~150,000 total chunks

---

## 📁 Project Structure

```
geomind/
├── app.py                  ← Main Streamlit application
├── build_chroma_db.py      ← One-time local script to build the vector DB
├── requirements.txt        ← Python dependencies for Streamlit Cloud
├── .env                    ← Local secrets (never committed)
├── .gitignore
└── textbooks/              ← Local PDFs (gitignored — not in repo)
    ├── Klein_Philpotts.pdf
    └── ...
```

> `chroma_db/` is also gitignored. It is built locally and served from Google Drive at runtime.

---

## ⚙️ Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/your-username/geomind.git
cd geomind
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> First install downloads the `all-MiniLM-L6-v2` model (~90MB). This is cached after the first run.

### 4. Create your `.env` file

```
GROQ_API_KEY=gsk_your_actual_key_here
```

Get your free API key at [console.groq.com](https://console.groq.com).

### 5. Run the app

```bash
streamlit run app.py
```

On first run locally, if `chroma_db/` doesn't exist, the app will attempt to download it from Google Drive (see [Building the Vector Database](#-building-the-vector-database) to build it yourself first).

---

## 🗄️ Building the Vector Database

The vector database must be built **once locally** from your PDFs before deployment. The app never rebuilds it on Streamlit Cloud.

### Step 1 — Add your PDFs

Place all geology PDFs in the `textbooks/` folder. The filenames become the `source_name` shown in citation cards, so name them clearly (e.g., `Evans_OreGeology.pdf`).

### Step 2 — Run the build script

```bash
python build_chroma_db.py
```

This will:
1. Load each PDF via PyMuPDF (preserving page metadata)
2. Split into 800-token chunks with 150-token overlap
3. Embed each chunk using `all-MiniLM-L6-v2`
4. Persist everything to `chroma_db/`

**Expected time:** 20–40 minutes for 32 PDFs. Run it once, never again.

### Step 3 — Create the zip with the correct structure

```bash
# Mac / Linux (run from project root)
zip -r chroma_db.zip chroma_db/

# Windows PowerShell
Compress-Archive -Path chroma_db -DestinationPath chroma_db.zip
```

Verify the structure is correct:
```bash
unzip -l chroma_db.zip | head -10
# Should show entries starting with chroma_db/...
# NOT bare filenames at the top level
```

### Step 4 — Upload to Google Drive

1. Upload `chroma_db.zip` to Google Drive
2. Right-click → **Share** → **"Anyone with the link"** → **Viewer**
3. Copy the file ID from the share link:  
   `https://drive.google.com/file/d/`**`1aBcDeFgHiJkLmNoPqR`**`/view`
4. Paste the ID into `app.py`:

```python
# Line ~55 in app.py
CHROMA_FILE_ID = "1aBcDeFgHiJkLmNoPqR"   # ← your real ID here
```

---

## 🚀 Deployment (Streamlit Community Cloud)

### Step 1 — Push to GitHub

```bash
git add app.py requirements.txt build_chroma_db.py .gitignore
git commit -m "Initial deploy — GeoMind RAG chatbot"
git push origin main
```

Confirm that `textbooks/`, `chroma_db/`, and `.env` are **not** visible in the repo.

### Step 2 — Create a new app on Streamlit Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Click **New app**
3. Select your GitHub repo, branch `main`, file `app.py`
4. Click **Advanced settings**

### Step 3 — Add your secret

In the **Secrets** box:

```toml
GROQ_API_KEY = "gsk_your_actual_key_here"
```

### Step 4 — Deploy

Click **Deploy**. The first build takes 3–5 minutes. On first visit the app downloads `chroma_db.zip` from Drive (~30–90 seconds), extracts it, and caches it in memory. Subsequent queries are instant.

---

## 🔐 Environment Variables

| Variable | Where to set | Description |
|---|---|---|
| `GROQ_API_KEY` | `.env` (local) / Streamlit Secrets (cloud) | Required. Get from [console.groq.com](https://console.groq.com) |
| `CHROMA_FILE_ID` | `app.py` line ~55 | Google Drive file ID for `chroma_db.zip` |
| `DRIVE_FOLDER_URL` | `app.py` line ~63 | Google Drive folder link shown in sidebar for textbook downloads |

---

## 💡 How It Works

### RAG Pipeline (step by step)

```
1.  User submits a query via Streamlit chat input
2.  Query is embedded using all-MiniLM-L6-v2 (same model used at index time)
3.  ChromaDB runs similarity_search(query, k=4) → top 4 textbook chunks
4.  If a paper is uploaded, FAISS runs similarity_search(query, k=4) → top 4 paper chunks
5.  All chunks are formatted into a context block:
        [TB-1] Klein_Philpotts, p.142
        <chunk text>
        [UP-1] uploaded_paper.pdf, p.7
        <chunk text>
6.  LangChain ChatPromptTemplate assembles:
        system prompt + last 10 messages history + user question + context block
7.  Groq API streams LLaMA 3.3 70B output token by token
8.  Streamlit renders the response live, then appends source chips and citation cards
```

### System Prompt (key rules)
- Use correct chemical notation: SiO₂, CaMg(CO₃)₂, KAlSi₃O₈
- Always cite `[TB-n]` (textbook) or `[UP-n]` (uploaded paper) for each claim
- If context is insufficient, say so — never hallucinate
- Use `##` headers and bullet points for long answers
- Geochemical reactions use arrow notation: CaCO₃ + CO₂ + H₂O → Ca²⁺ + 2HCO₃⁻

### Retrieval Strength Scoring

| Chunks Retrieved | Label | Score |
|---|---|---|
| ≥ 4 | Strong ● | 92% |
| 2–3 | Moderate ◑ | 65% |
| 1 | Weak ◌ | 30% |
| 0 | No Results ○ | 0% |

---

## ⚠️ Known Limitations

- **Cold start download:** Every time Streamlit Cloud restarts (after inactivity or a new deploy), `chroma_db.zip` is re-downloaded. For a 32-PDF database this takes ~30–90 seconds once per session.
- **Drive quota:** Google Drive has anonymous download limits. If many users trigger cold starts simultaneously, Drive may throttle. For production, migrate to [Hugging Face Hub](https://huggingface.co) which has no quota.
- **Retrieval ceiling:** If a topic isn't covered in any of the 32 PDFs, retrieval strength will be low and the LLM will fall back to its training data (with a disclaimer).
- **Ephemeral filesystem:** Streamlit Cloud's filesystem resets on every restart. The DB download is by design, not a bug.

---

## 🔮 Future Scope

### Short Term
- [ ] Migrate DB hosting to Hugging Face Hub (no download quota)
- [ ] Add cross-encoder re-ranking for better chunk relevance
- [ ] Hybrid search: BM25 keyword + vector similarity

### Medium Term
- [ ] GPT-4 Vision for thin-section image analysis (petrography)
- [ ] Auto-generate geochemical diagrams (AFM, TAS, spider diagrams)
- [ ] Per-user conversation history with authentication

### Long Term
- [ ] 3D CNN seismic cube interpretation (U-Net architecture)
- [ ] Multimodal LLM integration for SEG-Y seismic data
- [ ] Full Geospatial LLM: neural interpretation of subsurface geology

---

## 📦 requirements.txt

```
streamlit
python-dotenv
langchain
langchain-core
langchain-text-splitters
langchain-groq
langchain-community
langchain-huggingface
langchain-chroma
chromadb
sentence-transformers
faiss-cpu
pymupdf
docx2txt
gdown
```

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you'd like to change.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 👤 Author

**Bharat**  
Earth Sciences (3rd Year) · IIT Roorkee  
GitHub: [@your-username](https://github.com/your-username)

---

<div align="center">

Built with 🪨 and a lot of geology textbooks.

*"Rocks don't lie. Neither does GeoMind."*

</div>

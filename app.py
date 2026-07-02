"""
GeoMind RAG — Production Geology Research Assistant
Redesigned: Sky-blue ocean palette, sidebar toggle, smooth animations,
fixed text visibility, dark/light mode, retrieval scoring, citation cards.
"""

from dotenv import load_dotenv
load_dotenv()

import os
import tempfile
import hashlib
import time
import zipfile
import gdown
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="GeoMind · Geology RAG",
    page_icon="🪨",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": "GeoMind — AI-powered geology research assistant."},
)

from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyMuPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# ── Constants ─────────────────────────────────────────────────────────────────
TEXTBOOKS_DIR = Path("textbooks")
CHROMA_DIR    = Path("chroma_db")
EMBED_MODEL   = "all-MiniLM-L6-v2"
LLM_MODEL     = "llama-3.3-70b-versatile"
CHUNK_SIZE    = 800
CHUNK_OVERLAP = 150
TOP_K         = 4
MAX_UPLOAD_MB = 20

# Pre-built Chroma vector DB, hosted on Google Drive so the heavy textbook
# PDFs and the DB itself never have to live in the (size-limited) git repo.
# gdown takes the bare file ID (not the full sharing URL) and transparently
# handles Google Drive's "can't scan this file for viruses" confirmation
# page that breaks plain requests.get() downloads for files over ~100MB.
# Replace YOUR_DRIVE_FILE_ID_HERE with the real file ID before deploying —
# it's the long string in the file's share link: drive.google.com/file/d/<ID>/view
CHROMA_FILE_ID = "1D308y5Y0-2wFTRZ8R6PxDymkLiOwQhmP"
ZIP_FILE_NAME  = "chroma_db_fixed.zip"

KNOWN_BOOKS = {
    "Earth materials introduction to mineralo...": "Mineralogy & Petrology",
    "Evolution what the fossils say and why it ...": "Paleontology & Evolution",
    "Geochemistry by William M White":         "Geochemistry",
    "Global Tectonics by Philip Kearey Keith A...": "Tectonics",
    "Ore geology and industrial minerals an in...": "Economic Geology",
    "Principles of Igneous and Metamorphic P...":  "Petrology",
    "Principles of sedimentology and stratigra...": "Sedimentology & Stratigraphy",
}

# Google Drive folder where users can browse/download the source textbook
# PDFs themselves. Replace with the real shared-folder link before deploying.
DRIVE_FOLDER_URL = "https://drive.google.com/drive/folders/1k5OvHN9Z8qXx1jf9RTRQ8w65xlhLCfPe?usp=sharing"



# ── CSS ───────────────────────────────────────────────────────────────────────
def inject_css(dark: bool) -> None:
    if dark:
        p = dict(
            bg="#070E1A",        bg2="#0B1525",      bg3="#0F1E35",
            bg4="#152840",       bg5="#1A3050",      
            bd="#1E3A55",        bd2="rgba(30,58,85,0.55)",
            t1="#E8F4FF",        t2="#8FB8D8",        t3="#4A7A9B",
            t4="#1E3A55",
            sky="#3B9EFF",       sky_s="rgba(59,158,255,0.12)",  sky_b="rgba(59,158,255,0.35)",
            sky2="#60B4FF",      sky3="#1A7FD4",
            teal="#00C4CC",      teal_s="rgba(0,196,204,0.10)",  teal_b="rgba(0,196,204,0.30)",
            amber="#F0A500",     amber_s="rgba(240,165,0,0.10)", amber_b="rgba(240,165,0,0.30)",
            red="#FF5B5B",       red_s="rgba(255,91,91,0.10)",   red_b="rgba(255,91,91,0.30)",
            grad1="linear-gradient(135deg, #0B1525 0%, #071020 100%)",
            grad2="linear-gradient(135deg, #3B9EFF 0%, #00C4CC 100%)",
            grad3="linear-gradient(135deg, rgba(59,158,255,0.15) 0%, rgba(0,196,204,0.05) 100%)",
            sh="0 8px 32px rgba(0,0,0,0.6)",
            sh2="0 2px 12px rgba(0,0,0,0.4)",
            sh3="0 0 0 1px rgba(59,158,255,0.2), 0 8px 32px rgba(0,0,0,0.6)",
            glow="0 0 20px rgba(59,158,255,0.25)",
        )
    else:
        p = dict(
            bg="#F0F7FF",        bg2="#FFFFFF",       bg3="#F5FAFF",
            bg4="#E8F2FF",       bg5="#DCE9FA",       
            bd="#B8D4EE",        bd2="rgba(140,180,220,0.40)",
            t1="#0A1A2E",        t2="#2A4D6E",        t3="#6A96B8",
            t4="#B8D4EE",
            sky="#1A7FD4",       sky_s="rgba(26,127,212,0.10)", sky_b="rgba(26,127,212,0.30)",
            sky2="#0D5FA0",      sky3="#3B9EFF",
            teal="#009AA0",      teal_s="rgba(0,154,160,0.08)", teal_b="rgba(0,154,160,0.25)",
            amber="#C07800",     amber_s="rgba(192,120,0,0.08)", amber_b="rgba(192,120,0,0.25)",
            red="#CC2A2A",       red_s="rgba(204,42,42,0.08)",  red_b="rgba(204,42,42,0.25)",
            grad1="linear-gradient(135deg, #EAF4FF 0%, #F5FAFF 100%)",
            grad2="linear-gradient(135deg, #1A7FD4 0%, #009AA0 100%)",
            grad3="linear-gradient(135deg, rgba(26,127,212,0.08) 0%, rgba(0,154,160,0.03) 100%)",
            sh="0 8px 32px rgba(0,100,180,0.12)",
            sh2="0 2px 12px rgba(0,100,180,0.08)",
            sh3="0 0 0 1px rgba(26,127,212,0.2), 0 8px 32px rgba(0,100,180,0.12)",
            glow="0 0 20px rgba(26,127,212,0.15)",
        )

    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Syne:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {{
    --bg:    {p['bg']};    --bg2:  {p['bg2']};   --bg3:  {p['bg3']};
    --bg4:   {p['bg4']};   --bg5:  {p['bg5']};   
    --bd:    {p['bd']};    --bd2:  {p['bd2']};
    --t1:    {p['t1']};    --t2:   {p['t2']};    --t3:   {p['t3']};  --t4: {p['t4']};
    --sky:   {p['sky']};   --sky-s:{p['sky_s']}; --sky-b:{p['sky_b']};
    --sky2:  {p['sky2']};  --sky3: {p['sky3']};
    --teal:  {p['teal']};  --teal-s:{p['teal_s']}; --teal-b:{p['teal_b']};
    --amber: {p['amber']}; --amber-s:{p['amber_s']}; --amber-b:{p['amber_b']};
    --red:   {p['red']};   --red-s:{p['red_s']}; --red-b:{p['red_b']};
    --grad1: {p['grad1']}; --grad2:{p['grad2']}; --grad3:{p['grad3']};
    --sh:    {p['sh']};    --sh2:  {p['sh2']};   --sh3:  {p['sh3']};
    --glow:  {p['glow']};
    --fh: 'Syne', sans-serif;
    --fb: 'Inter', sans-serif;
    --fm: 'JetBrains Mono', monospace;
    --radius: 12px;
    --radius-sm: 8px;
    --radius-xs: 5px;
    --transition: 0.2s cubic-bezier(0.4, 0, 0.2, 1);
}}

/* ── ANIMATIONS ──────────────────────────────────────────── */
@keyframes fadeInUp {{
    from {{ opacity: 0; transform: translateY(12px); }}
    to   {{ opacity: 1; transform: translateY(0); }}
}}
@keyframes fadeIn {{
    from {{ opacity: 0; }}
    to   {{ opacity: 1; }}
}}
@keyframes pulseGlow {{
    0%, 100% {{ box-shadow: 0 0 0 0 rgba(59,158,255,0.4); }}
    50%       {{ box-shadow: 0 0 0 6px rgba(59,158,255,0); }}
}}
@keyframes slideInLeft {{
    from {{ opacity: 0; transform: translateX(-16px); }}
    to   {{ opacity: 1; transform: translateX(0); }}
}}
@keyframes borderGlow {{
    0%, 100% {{ border-color: var(--sky-b); box-shadow: none; }}
    50%       {{ border-color: var(--sky); box-shadow: var(--glow); }}
}}

/* ── GLOBAL ─────────────────────────────────────────────── */
html, body, [class*="css"], .stApp {{
    font-family: var(--fb) !important;
    background: var(--bg) !important;
    color: var(--t1) !important;
}}
* {{ box-sizing: border-box; }}
#MainMenu {{ visibility: hidden !important; }}
footer {{ visibility: hidden !important; }}
header {{ visibility: hidden !important; }}
[data-testid="stToolbar"] {{ visibility: visible !important; background: transparent !important; }}
[data-testid="stDecoration"] {{ display: none !important; }}
[data-testid="stStatusWidget"] {{ visibility: hidden !important; }}
.block-container {{
    padding: 1.5rem 2rem 120px !important;
    max-width: 960px !important;
    margin: 0 auto !important;
}}
::-webkit-scrollbar {{ width: 4px; height: 4px; }}
::-webkit-scrollbar-track {{ background: transparent; }}
::-webkit-scrollbar-thumb {{ background: var(--bd); border-radius: 2px; }}
::-webkit-scrollbar-thumb:hover {{ background: var(--sky-b); }}

/* ── SIDEBAR ─────────────────────────────────────────────── */
[data-testid="stSidebar"] {{
    background: var(--bg2) !important;
    border-right: 1px solid var(--bd) !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
}}
[data-testid="stSidebar"] > div:first-child {{ padding: 0 !important; }}

/* Sidebar collapse button (shown when sidebar is open) — this testid wraps
   a real nested <button>, so descendant selectors are correct here. */
[data-testid="stSidebarCollapseButton"] button {{
    background: var(--bg3) !important;
    border: 1px solid var(--bd) !important;
    border-radius: 8px !important;
    width: 34px !important;
    height: 34px !important;
    color: var(--t2) !important;
    transition: all var(--transition) !important;
}}
[data-testid="stSidebarCollapseButton"] button:hover {{
    background: var(--sky-s) !important;
    border-color: var(--sky-b) !important;
    color: var(--sky) !important;
    box-shadow: var(--glow) !important;
}}
/* The icon is a Material-symbols font glyph (data-testid="stIconMaterial")
   that uses color:inherit, not an SVG — fill/stroke do nothing to it. */
[data-testid="stSidebarCollapseButton"] button [data-testid="stIconMaterial"] {{
    color: inherit !important;
}}

/* Sidebar EXPAND button (shown when sidebar is collapsed). In current
   Streamlit this testid sits directly ON the button element itself —
   there is no separate wrapper, so we style it directly, not as an
   ancestor of "button". */
[data-testid="stExpandSidebarButton"] {{
    position: fixed !important;
    top: 12px !important; left: 12px !important;
    z-index: 999999 !important;
    background: var(--bg4) !important;
    border: 1.5px solid var(--sky-b) !important;
    border-radius: 10px !important;
    width: 42px !important; height: 42px !important;
    color: var(--sky) !important;
    box-shadow: var(--glow), 0 4px 16px rgba(0,0,0,0.45) !important;
    transition: all var(--transition) !important;
    padding: 0 !important;
}}
[data-testid="stExpandSidebarButton"]:hover {{
    background: var(--sky-s) !important;
    border-color: var(--sky) !important;
    color: var(--sky2) !important;
    box-shadow: var(--glow), 0 4px 16px rgba(0,0,0,0.35) !important;
    transform: scale(1.08) !important;
}}
[data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"] {{
    color: inherit !important;
    font-size: 20px !important;
}}

/* ── SIDEBAR BRAND ───────────────────────────────────────── */
.gm-brand {{
    padding: 1.4rem 1.2rem 1.1rem;
    border-bottom: 1px solid var(--bd);
    animation: fadeIn 0.4s ease;
    background: var(--grad3);
}}
.gm-brand-row {{ display: flex; align-items: center; gap: 0.7rem; }}
.gm-brand-icon {{
    width: 40px; height: 40px;
    border-radius: var(--radius-sm);
    background: var(--grad2);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.3rem; flex-shrink: 0;
    box-shadow: 0 4px 12px rgba(59,158,255,0.3);
}}
.gm-brand-name {{
    font-family: var(--fh); font-size: 1.25rem; font-weight: 700;
    color: var(--t1); letter-spacing: -0.02em; line-height: 1;
}}
.gm-brand-sub {{
    font-family: var(--fm); font-size: 0.58rem; color: var(--sky);
    letter-spacing: 0.14em; text-transform: uppercase; margin-top: 0.22rem; opacity: 0.8;
}}

/* ── SIDEBAR SECTIONS ────────────────────────────────────── */
.gm-sec {{
    font-family: var(--fm); font-size: 0.59rem; font-weight: 500;
    color: var(--t3); letter-spacing: 0.16em; text-transform: uppercase;
    padding: 1rem 1.2rem 0.4rem;
    display: flex; align-items: center; gap: 0.5rem;
}}
.gm-sec::after {{
    content: ''; flex: 1; height: 1px; background: var(--bd); margin-left: 0.3rem;
}}
.gm-p {{ padding: 0 1rem; }}

/* ── STATUS CELLS ────────────────────────────────────────── */
.gm-status-grid {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 0.35rem; padding: 0 1rem;
}}
.gm-status-cell {{
    display: flex; align-items: center; gap: 0.4rem;
    padding: 0.4rem 0.6rem; border-radius: var(--radius-sm);
    border: 1px solid transparent; font-family: var(--fm); font-size: 0.67rem;
    line-height: 1.3; transition: all var(--transition);
    animation: slideInLeft 0.3s ease both;
}}
.gm-sc-ok   {{ background:var(--sky-s);   border-color:var(--sky-b);   color:var(--sky); }}
.gm-sc-warn {{ background:var(--amber-s); border-color:var(--amber-b); color:var(--amber); }}
.gm-sc-err  {{ background:var(--red-s);   border-color:var(--red-b);   color:var(--red); }}
.gm-sc-info {{ background:var(--teal-s);  border-color:var(--teal-b);  color:var(--teal); }}
.gm-dot {{ width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0; }}
.gm-dot-ok   {{ background:var(--sky);   animation: pulseGlow 2s infinite; }}
.gm-dot-warn {{ background:var(--amber); }}
.gm-dot-err  {{ background:var(--red); }}
.gm-dot-info {{ background:var(--teal); }}

/* ── STATS ───────────────────────────────────────────────── */
.gm-stats {{
    display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 0.4rem; padding: 0 1rem;
}}
.gm-stat-box {{
    background: var(--bg3); border: 1px solid var(--bd);
    border-radius: var(--radius-sm); padding: 0.65rem 0.4rem;
    text-align: center; transition: all var(--transition); cursor: default;
}}
.gm-stat-box:hover {{
    border-color: var(--sky-b); background: var(--sky-s);
    transform: translateY(-2px); box-shadow: var(--sh2);
}}
.gm-stat-num {{
    font-family: var(--fh); font-size: 1.4rem; font-weight: 700;
    color: var(--sky); line-height: 1;
}}
.gm-stat-label {{
    font-family: var(--fm); font-size: 0.55rem; color: var(--t3);
    text-transform: uppercase; letter-spacing: 0.08em; margin-top: 0.25rem; line-height: 1.3;
}}

/* ── BOOK LIST ───────────────────────────────────────────── */
.gm-book {{
    display: flex; align-items: flex-start; gap: 0.45rem;
    font-size: 0.74rem; font-family: var(--fb);
    padding: 0.35rem 1.2rem; color: var(--t2); line-height: 1.45;
    transition: all var(--transition); border-left: 2px solid transparent; margin: 0.05rem 0;
}}
.gm-book:hover {{
    color: var(--t1); border-left-color: var(--sky);
    background: var(--sky-s); padding-left: 1.4rem;
}}
.gm-bmark {{ color: var(--sky); flex-shrink: 0; margin-top: 2px; font-size: 0.7rem; }}
.gm-btag {{
    font-family: var(--fm); font-size: 0.59rem; color: var(--t3);
    display: block; margin-top: 0.1rem;
}}

/* ── SIDEBAR TEXT INPUT ──────────────────────────────────── */
[data-testid="stSidebar"] .stTextInput input {{
    background: var(--bg3) !important; border: 1.5px solid var(--bd) !important;
    border-radius: var(--radius-sm) !important; color: var(--t1) !important;
    font-family: var(--fm) !important; font-size: 0.82rem !important;
    padding: 0.5rem 0.75rem !important;
    transition: border-color var(--transition), box-shadow var(--transition) !important;
    caret-color: var(--sky) !important;
}}
[data-testid="stSidebar"] .stTextInput input:focus {{
    border-color: var(--sky) !important;
    box-shadow: 0 0 0 3px var(--sky-s), var(--glow) !important;
    outline: none !important;
}}
[data-testid="stSidebar"] .stTextInput input::placeholder {{ color: var(--t3) !important; }}
[data-testid="stSidebar"] .stTextInput label {{
    font-size: 0.72rem !important; color: var(--t2) !important; font-family: var(--fm) !important;
}}

/* ── FIX 1: FILE UPLOADER ──────────────────────────────────────────────
   Verified against the actual component markup: the uploader is
   data-testid="stFileUploader" containing a single clickable
   data-testid="stFileUploaderDropzone" (drag/drop + click-to-browse,
   no separate <section> or browse <button> exists in current Streamlit). */
[data-testid="stFileUploaderDropzone"] {{
    width: 100% !important;
    background: var(--bg3) !important;
    border: 1.5px dashed var(--bd) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--t2) !important;
    font-family: var(--fb) !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    padding: 0.6rem 1rem !important;
    transition: all var(--transition) !important;
    cursor: pointer !important;
    letter-spacing: 0.01em !important;
}}
[data-testid="stFileUploaderDropzone"]:hover {{
    border-color: var(--sky) !important;
    border-style: solid !important;
    color: var(--sky) !important;
    background: var(--sky-s) !important;
    box-shadow: var(--glow) !important;
}}
[data-testid="stFileUploaderDropzone"] * {{
    color: inherit !important;
}}
[data-testid="stFileUploaderDropzoneInstructions"] {{
    font-size: 0.72rem !important;
    color: var(--t3) !important;
    font-family: var(--fm) !important;
}}

/* ── SIDEBAR CLEAR BUTTON — scoped so it doesn't bleed to main ── */
[data-testid="stSidebar"] [data-testid^="stBaseButton-"] {{
    background: transparent !important;
    border: 1px solid var(--bd) !important;
    color: var(--t2) !important;
    border-radius: var(--radius-sm) !important;
    font-family: var(--fb) !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    padding: 0.45rem 0.8rem !important;
    width: 100%;
    transition: all var(--transition) !important;
}}
[data-testid="stSidebar"] [data-testid^="stBaseButton-"]:hover {{
    border-color: var(--red-b) !important;
    color: var(--red) !important;
    background: var(--red-s) !important;
    transform: translateY(-1px) !important;
}}

/* Sidebar footer */
.gm-sb-footer {{
    padding: 1rem 1.2rem; margin-top: 0.5rem;
    border-top: 1px solid var(--bd);
    font-family: var(--fm); font-size: 0.58rem; color: var(--t3); line-height: 2;
}}
.gm-sb-footer span {{ color: var(--sky); opacity: 0.7; }}

/* ── MAIN AREA ───────────────────────────────────────────── */
.gm-topbar {{
    display: flex; align-items: flex-end; justify-content: space-between;
    margin-bottom: 0; gap: 1rem; animation: fadeInUp 0.5s ease both;
}}
.gm-title {{
    font-family: var(--fh); font-size: 2rem; font-weight: 700;
    color: var(--t1); letter-spacing: -0.03em; line-height: 1;
}}
.gm-title span {{
    background: var(--grad2);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
}}
.gm-subtitle {{
    font-size: 0.8rem; color: var(--t3); margin-top: 0.4rem;
    font-family: var(--fb); letter-spacing: 0.01em;
}}

/* FIX 2: THEME TOGGLE
   NOTE: opening a <div class="gm-theme-marker"> in one st.markdown() call and
   the button in the next st.* call does NOT nest the button inside that div —
   Streamlit renders every call as its own sibling container. We instead drop
   a zero-size marker right before the button and use :has() + the adjacent-
   sibling combinator to reach the *next* element-container, which is where
   Streamlit actually puts the button. */
div:has(> .gm-theme-marker) + div button[kind="secondary"],
div:has(> .gm-theme-marker) + div [data-testid^="stBaseButton-"],
div:has(> .gm-theme-marker) + div [data-testid^="stBaseButton-"]:focus,
div:has(> .gm-theme-marker) + div [data-testid^="stBaseButton-"]:active {{
    background: var(--bg2) !important;
    border: 1.5px solid var(--bd) !important;
    border-radius: 20px !important;
    color: var(--t1) !important;          /* always high-contrast regardless of theme */
    font-family: var(--fm) !important;
    font-size: 0.74rem !important;
    font-weight: 500 !important;
    padding: 0.38rem 1rem !important;
    white-space: nowrap !important;
    width: 100% !important;
    transition: all var(--transition) !important;
    letter-spacing: 0.03em !important;
    box-shadow: var(--sh2) !important;
}}
/* The label text/emoji sits in a nested markdown <p> that carries its own
   color — force every descendant too, or the text stays invisible. */
div:has(> .gm-theme-marker) + div button[kind="secondary"] *,
div:has(> .gm-theme-marker) + div [data-testid^="stBaseButton-"] * {{
    color: var(--t1) !important;
}}
div:has(> .gm-theme-marker) + div button[kind="secondary"]:hover,
div:has(> .gm-theme-marker) + div [data-testid^="stBaseButton-"]:hover {{
    background: var(--sky-s) !important;
    border-color: var(--sky) !important;
    color: var(--sky) !important;
    box-shadow: var(--glow) !important;
}}
div:has(> .gm-theme-marker) + div button[kind="secondary"]:hover *,
div:has(> .gm-theme-marker) + div [data-testid^="stBaseButton-"]:hover * {{
    color: var(--sky) !important;
}}

/* Wave divider */
.gm-wave {{
    margin: 1.2rem 0 1.5rem; height: 4px; border-radius: 2px;
    background: var(--grad2); position: relative; overflow: visible;
    opacity: 0.6; animation: fadeIn 0.8s ease both 0.3s;
}}
.gm-wave::before {{
    content: ''; position: absolute; inset: 0;
    background: var(--grad2); filter: blur(6px); opacity: 0.5; border-radius: 2px;
}}

/* ── WELCOME ─────────────────────────────────────────────── */
.gm-welcome {{
    text-align: center; padding: 3.5rem 1.5rem 2.5rem; animation: fadeInUp 0.6s ease both;
}}
.gm-welcome-icon {{
    width: 64px; height: 64px; border-radius: 18px; background: var(--grad2);
    display: flex; align-items: center; justify-content: center;
    font-size: 2rem; margin: 0 auto 1.2rem;
    box-shadow: 0 8px 24px rgba(59,158,255,0.35);
    animation: pulseGlow 3s ease-in-out infinite;
}}
.gm-welcome-h {{
    font-family: var(--fh); font-size: 1.5rem; font-weight: 700;
    color: var(--t1); margin-bottom: 0.6rem; letter-spacing: -0.02em;
}}
.gm-welcome-p {{
    font-size: 0.87rem; color: var(--t2); line-height: 1.75;
    max-width: 430px; margin: 0 auto 2rem;
}}
.gm-examples {{
    display: flex; flex-wrap: wrap; gap: 0.45rem;
    justify-content: center; max-width: 580px; margin: 0 auto;
}}
.gm-ex {{
    font-size: 0.76rem; color: var(--t2); background: var(--bg3);
    border: 1px solid var(--bd); border-radius: 20px; padding: 0.32rem 0.82rem;
    font-family: var(--fb); transition: all var(--transition); cursor: default;
    animation: fadeInUp 0.4s ease both;
}}
.gm-ex:hover {{
    border-color: var(--sky-b); color: var(--sky); background: var(--sky-s);
    transform: translateY(-2px); box-shadow: var(--sh2);
}}

/* ── CHAT MESSAGES ───────────────────────────────────────── */
[data-testid="stChatMessage"] {{
    background: var(--bg2) !important; border: 1px solid var(--bd) !important;
    border-radius: var(--radius) !important; padding: 1.1rem 1.3rem !important;
    margin-bottom: 0.75rem !important; box-shadow: var(--sh2) !important;
    animation: fadeInUp 0.35s ease both !important;
    transition: box-shadow var(--transition) !important;
}}
[data-testid="stChatMessage"]:hover {{ box-shadow: var(--sh) !important; }}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {{
    border-left: 3px solid var(--amber) !important; background: var(--bg3) !important;
}}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {{
    border-left: 3px solid var(--sky) !important; background: var(--bg2) !important;
}}
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] td,
[data-testid="stChatMessage"] .stMarkdown,
[data-testid="stChatMessage"] .stMarkdown p,
[data-testid="stChatMessage"] .stMarkdown li {{
    color: var(--t1) !important; font-size: 0.91rem !important; line-height: 1.78 !important;
}}
[data-testid="stChatMessage"] h2 {{
    font-family: var(--fh) !important; font-size: 1.08rem !important; font-weight: 600 !important;
    color: var(--t1) !important; margin: 1rem 0 0.35rem !important; letter-spacing: -0.01em !important;
}}
[data-testid="stChatMessage"] h3 {{
    font-family: var(--fh) !important; font-size: 0.95rem !important; font-weight: 600 !important;
    color: var(--sky) !important; margin: 0.75rem 0 0.3rem !important;
}}
[data-testid="stChatMessage"] strong {{ color: var(--t1) !important; font-weight: 600 !important; }}
[data-testid="stChatMessage"] em {{ color: var(--t2) !important; }}
[data-testid="stChatMessage"] code {{
    font-family: var(--fm) !important; font-size: 0.82em !important;
    background: var(--bg4) !important; color: var(--teal) !important;
    border: 1px solid var(--bd) !important; border-radius: 4px !important; padding: 0.08em 0.38em !important;
}}
[data-testid="stChatMessage"] pre {{
    background: var(--bg4) !important; border: 1px solid var(--bd) !important;
    border-radius: var(--radius-sm) !important; padding: 0.9rem 1rem !important;
}}
[data-testid="stChatMessage"] pre code {{
    background: transparent !important; border: none !important;
    color: var(--t1) !important; padding: 0 !important;
}}
[data-testid="stChatMessage"] table {{
    border-collapse: collapse; width: 100%; font-size: 0.84rem;
    margin: 0.7rem 0; border: 1px solid var(--bd); border-radius: var(--radius-sm); overflow: hidden;
}}
[data-testid="stChatMessage"] th {{
    background: var(--bg4) !important; color: var(--sky) !important;
    font-family: var(--fh) !important; font-weight: 600 !important;
    padding: 0.5rem 0.75rem; border-bottom: 1px solid var(--bd);
    text-align: left; font-size: 0.82rem; letter-spacing: 0.01em;
}}
[data-testid="stChatMessage"] td {{
    padding: 0.4rem 0.75rem; border-bottom: 1px solid var(--bd2);
    color: var(--t1) !important; vertical-align: top;
}}
[data-testid="stChatMessage"] tr:last-child td {{ border-bottom: none; }}
[data-testid="stChatMessage"] tr:hover td {{ background: var(--sky-s); }}
[data-testid="stChatMessage"] blockquote {{
    border-left: 3px solid var(--amber-b); margin: 0.6rem 0;
    padding: 0.4rem 0.85rem; background: var(--amber-s);
    border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
}}
[data-testid="stChatMessage"] blockquote p {{
    color: var(--t2) !important; font-style: italic; margin: 0 !important;
}}
[data-testid="stChatMessage"] ul,
[data-testid="stChatMessage"] ol {{
    color: var(--t1) !important; font-size: 0.91rem !important;
    line-height: 1.78 !important; padding-left: 1.4rem; margin: 0.4rem 0;
}}
[data-testid="stChatMessage"] ul li::marker {{ color: var(--sky) !important; }}
[data-testid="chatAvatarIcon-user"] {{ background: var(--grad2) !important; opacity: 0.85; }}
[data-testid="chatAvatarIcon-assistant"] {{
    background: linear-gradient(135deg, var(--sky3), var(--teal)) !important;
}}

/* ── STRENGTH BADGE ──────────────────────────────────────── */
.gm-strength {{
    display: inline-flex; align-items: center; gap: 0.45rem;
    padding: 0.25rem 0.7rem; border-radius: var(--radius-xs);
    font-family: var(--fm); font-size: 0.67rem; font-weight: 500;
    margin-bottom: 0.65rem; border: 1px solid transparent;
    letter-spacing: 0.04em; text-transform: uppercase;
}}
.gm-str-high   {{ background:var(--sky-s);   border-color:var(--sky-b);   color:var(--sky); }}
.gm-str-medium {{ background:var(--amber-s); border-color:var(--amber-b); color:var(--amber); }}
.gm-str-low    {{ background:var(--red-s);   border-color:var(--red-b);   color:var(--red); }}

/* ── CITATION CARDS ──────────────────────────────────────── */
.gm-cite {{
    background: var(--bg3); border: 1px solid var(--bd);
    border-radius: var(--radius-sm); padding: 0.9rem 1.05rem;
    margin-bottom: 0.6rem; position: relative; overflow: hidden;
    transition: all var(--transition); animation: fadeInUp 0.3s ease both;
}}
.gm-cite:hover {{ border-color: var(--sky-b); box-shadow: var(--sh2); transform: translateX(2px); }}
.gm-cite::before {{
    content: ''; position: absolute; top: 0; left: 0; right: 0;
    height: 2px; background: var(--grad2); opacity: 0.7;
}}
.gm-cite-head {{
    display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.35rem;
}}
.gm-cite-src {{ font-family: var(--fh); font-size: 0.84rem; font-weight: 600; color: var(--sky); }}
.gm-cite-pg {{
    font-family: var(--fm); font-size: 0.62rem; color: var(--t3);
    background: var(--bg4); border: 1px solid var(--bd);
    border-radius: var(--radius-xs); padding: 0.1rem 0.42rem;
}}
.gm-cite-meta {{
    font-family: var(--fm); font-size: 0.62rem; color: var(--t3);
    margin-bottom: 0.5rem; display: flex; gap: 0.8rem; flex-wrap: wrap;
}}
.gm-cite-meta b {{ color: var(--t2); font-weight: 500; }}
.gm-cite-body {{
    font-size: 0.81rem; line-height: 1.68; color: var(--t2);
    font-family: var(--fb); word-break: break-word;
}}

/* Source chips */
.gm-chips {{
    display: flex; flex-wrap: wrap; gap: 0.3rem;
    margin-top: 0.7rem; padding-top: 0.6rem; border-top: 1px solid var(--bd2);
}}
.gm-chip {{
    font-family: var(--fm); font-size: 0.62rem; padding: 0.15rem 0.5rem;
    border-radius: var(--radius-xs); white-space: nowrap; letter-spacing: 0.03em;
    transition: all var(--transition); cursor: default;
}}
.gm-chip:hover {{ transform: translateY(-1px); opacity: 0.9; }}
.gm-chip-tb {{ background:var(--sky-s);   border:1px solid var(--sky-b);   color:var(--sky); }}
.gm-chip-up {{ background:var(--amber-s); border:1px solid var(--amber-b); color:var(--amber); }}

/* ── FIX 3: CHAT INPUT WITH HIDDEN FILE UPLOADER TRIGGER ─── */
/* Outer input box */
[data-testid="stChatInput"],
[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] > div > div {{
    background: var(--bg2) !important; border-color: var(--bd) !important;
}}
[data-testid="stChatInput"] {{
    border: 1.5px solid var(--bd) !important; border-radius: 14px !important;
    box-shadow: var(--sh) !important; transition: all var(--transition) !important;
    overflow: hidden !important;
}}
[data-testid="stChatInput"]:focus-within {{
    border-color: var(--sky) !important;
    box-shadow: 0 0 0 3px var(--sky-s), var(--glow) !important;
}}
[data-testid="stChatInput"] textarea,
[data-testid="stChatInput"] textarea:focus,
[data-testid="stChatInput"] textarea:not(:focus),
[data-testid="stChatInput"] textarea:active {{
    color: var(--t1) !important; background: var(--bg2) !important;
    font-family: var(--fb) !important; font-size: 0.91rem !important;
    caret-color: var(--sky) !important; line-height: 1.6 !important;
    -webkit-text-fill-color: var(--t1) !important;
}}
[data-testid="stChatInput"] textarea::placeholder {{
    color: var(--t3) !important; opacity: 1 !important;
    -webkit-text-fill-color: var(--t3) !important;
}}
/* Send button */
[data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"] {{
    background: var(--grad2) !important; border: none !important;
    border-radius: var(--radius-sm) !important; transition: all var(--transition) !important;
}}
[data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"]:hover {{
    opacity: 0.85 !important;
    box-shadow: 0 4px 12px rgba(59,158,255,0.4) !important;
    transform: scale(1.05) !important;
}}

/* The + attach button next to the chat input.
   Same DOM reality as the theme toggle above: the wrapper div never actually
   contains the button, so we use a marker + :has() + adjacent-sibling combo
   to reach the real button container Streamlit creates. */
div:has(> .gm-attach-marker) + div button[kind="secondary"],
div:has(> .gm-attach-marker) + div [data-testid^="stBaseButton-"] {{
    background: var(--bg3) !important;
    border: 1.5px solid var(--bd) !important;
    border-radius: 10px !important;
    color: var(--t2) !important;
    font-size: 1.2rem !important;
    font-weight: 400 !important;
    width: 44px !important;
    height: 44px !important;
    padding: 0 !important;
    min-width: unset !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    transition: all var(--transition) !important;
    box-shadow: var(--sh2) !important;
    line-height: 1 !important;
}}
/* Streamlit renders the "+" label inside an inner <p>/<div> with its own
   color — without this the glyph is the same color as the background and
   looks like an empty/invisible button. */
div:has(> .gm-attach-marker) + div button[kind="secondary"] *,
div:has(> .gm-attach-marker) + div [data-testid^="stBaseButton-"] * {{
    color: var(--t2) !important;
    font-size: 1.2rem !important;
    line-height: 1 !important;
}}
div:has(> .gm-attach-marker) + div button[kind="secondary"]:hover,
div:has(> .gm-attach-marker) + div [data-testid^="stBaseButton-"]:hover {{
    background: var(--sky-s) !important;
    border-color: var(--sky) !important;
    color: var(--sky) !important;
    box-shadow: var(--glow) !important;
    transform: scale(1.08) !important;
}}
div:has(> .gm-attach-marker) + div button[kind="secondary"]:hover *,
div:has(> .gm-attach-marker) + div [data-testid^="stBaseButton-"]:hover * {{
    color: var(--sky) !important;
}}
/* The inline uploader (triggered by the + button) intentionally has no
   special-case CSS here anymore — it reuses the global
   [data-testid="stFileUploaderDropzone"] rule above, so it looks and
   behaves exactly like the sidebar uploader, as requested. */

/* ── SPINNER ─────────────────────────────────────────────── */
.stSpinner > div {{ border-top-color: var(--sky) !important; border-right-color: var(--teal) !important; }}

/* ── EXPANDER ────────────────────────────────────────────── */
[data-testid="stExpander"] {{
    background: var(--bg3) !important; border: 1px solid var(--bd) !important;
    border-radius: var(--radius-sm) !important; overflow: hidden; transition: all var(--transition) !important;
}}
[data-testid="stExpander"]:hover {{ border-color: var(--sky-b) !important; }}
[data-testid="stExpander"] summary {{
    font-family: var(--fm) !important; font-size: 0.77rem !important;
    color: var(--t2) !important; padding: 0.6rem 0.85rem !important;
    transition: color var(--transition) !important;
}}
[data-testid="stExpander"] summary:hover {{ color: var(--sky) !important; }}

/* ── ALERTS ──────────────────────────────────────────────── */
[data-testid="stAlert"] {{
    border-radius: var(--radius-sm) !important; border: 1px solid var(--sky-b) !important;
    background: var(--sky-s) !important; font-family: var(--fb) !important;
    font-size: 0.85rem !important; color: var(--t1) !important;
}}

/* Misc text fixes */
.stMarkdown, .stMarkdown * {{ color: var(--t1) !important; }}
div[class*="stChatMessageContent"] p {{ color: var(--t1) !important; }}
div[class*="stChatMessageContent"] {{ color: var(--t1) !important; }}

/* Bottom padding so chat input doesn't hide content */
section[data-testid="stMain"] > div:first-child {{ padding-bottom: 100px !important; }}
</style>
""", unsafe_allow_html=True)


# ── Wave divider ──────────────────────────────────────────────────────────────
WAVE_HTML = '<div class="gm-wave"></div>'


# ── Retrieval strength ─────────────────────────────────────────────────────────
def compute_retrieval_strength(docs: list) -> tuple:
    if not docs:
        return 0.0, "No Results", "○", "gm-str-low"
    n = len(docs)
    if n >= 4:
        return 0.92, "Strong", "●", "gm-str-high"
    elif n >= 2:
        return 0.65, "Moderate", "◑", "gm-str-medium"
    else:
        return 0.30, "Weak", "◌", "gm-str-low"


# ── Helpers ───────────────────────────────────────────────────────────────────
def get_api_key() -> str | None:
    return os.environ.get("GROQ_API_KEY") or st.session_state.get("groq_api_key") or None

def status_cell(text: str, kind: str) -> str:
    return (f'<div class="gm-status-cell gm-sc-{kind}">'
            f'<span class="gm-dot gm-dot-{kind}"></span>{text}</div>')

def list_pdfs() -> list:
    if not TEXTBOOKS_DIR.exists():
        return []
    return sorted(TEXTBOOKS_DIR.glob("*.pdf"))

def file_hash(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ── Embedding model ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# ── Permanent Chroma vector store ──────────────────────────────────────────────
def _chroma_dir_ready() -> bool:
    """True only if CHROMA_DIR exists AND actually contains files — an empty
    folder (e.g. left over from a failed download) should not count as ready."""
    return CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir())


def _download_and_extract_chroma_db() -> bool:
    """Download chroma_db.zip from Google Drive (via gdown, so the large-file
    'can't scan for viruses' confirmation page doesn't break the download)
    and extract it into the project root (which then contains chroma_db/).
    Returns True on success, False on any failure (after showing st.error)."""
    try:
        with st.spinner("Downloading vector database from Google Drive\u2026"):
            result = gdown.download(id=CHROMA_FILE_ID, output=ZIP_FILE_NAME, quiet=False)
            if result is None or not os.path.exists(ZIP_FILE_NAME):
                st.error("Download failed \u2014 gdown returned no file. Check that "
                         "CHROMA_FILE_ID is correct and the file is shared "
                         "as \u201cAnyone with the link.\u201d")
                return False

        with zipfile.ZipFile(ZIP_FILE_NAME, "r") as zf:
            zf.extractall(".")

        return True

    except Exception as e:
        st.error(f"Couldn't download or extract the vector database: {e}")
        return False

    finally:
        # Always clean up the zip, whether the download/extract succeeded or not.
        try:
            if os.path.exists(ZIP_FILE_NAME):
                os.remove(ZIP_FILE_NAME)
        except Exception:
            pass


@st.cache_resource(show_spinner=False)
def load_vectorstore():
    # 1) Make sure CHROMA_DIR exists and has content — download the
    #    pre-built DB from Drive if it doesn't (e.g. fresh Streamlit
    #    Cloud deploy where chroma_db/ was never committed to git).
    if not _chroma_dir_ready():
        if not _download_and_extract_chroma_db() or not _chroma_dir_ready():
            return None, [], ["Vector database unavailable \u2014 download failed or the archive was empty."]

    # 2) The directory is present (either it already was, or we just
    #    downloaded it) — load the persisted Chroma store from it.
    try:
        embeddings = load_embeddings()
        vs     = Chroma(persist_directory=str(CHROMA_DIR), embedding_function=embeddings)
        stored = vs.get(include=["metadatas"])
        names  = sorted({m.get("source_name", "?") for m in stored["metadatas"]})
        return vs, names, []
    except Exception as e:
        st.error(f"Failed to load the vector database: {e}")
        return None, [], [str(e)]


# ── Upload → FAISS ─────────────────────────────────────────────────────────────
def process_upload(uf) -> "FAISS | None":
    embeddings = load_embeddings()
    splitter   = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    suffix     = Path(uf.name).suffix.lower()
    tmp_path   = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uf.read())
            tmp_path = tmp.name
        loader = PyMuPDFLoader(tmp_path) if suffix == ".pdf" else Docx2txtLoader(tmp_path)
        docs   = splitter.split_documents(loader.load())
        for d in docs:
            d.metadata["source_name"] = uf.name
            d.metadata["source_type"] = "upload"
        return FAISS.from_documents(docs, embeddings) if docs else None
    except Exception as e:
        st.error(f"Upload error: {e}")
        return None
    finally:
        if tmp_path:
            try: os.unlink(tmp_path)
            except: pass


# ── LLM & Prompt ──────────────────────────────────────────────────────────────
def build_llm(api_key: str) -> ChatGroq:
    return ChatGroq(model=LLM_MODEL, temperature=0.2, api_key=api_key, streaming=True)

SYSTEM_PROMPT = """\
You are GeoMind, an expert geology research assistant. Your knowledge covers:
- Mineralogy and petrology (igneous, metamorphic, sedimentary)
- Ore geology and economic mineralogy
- Sedimentology, stratigraphy, and basin analysis
- Structural geology and tectonics

RESPONSE RULES:
1. Be precise and scientific. Use correct terminology throughout.
2. Chemical formulas in proper notation: (Zn,Fe)S, SiO\u2082, CaMg(CO\u2083)\u2082, KAlSi\u2083O\u2088.
3. Compare minerals/rocks in markdown tables when helpful.
4. Cite which source (TEXTBOOK or UPLOADED PAPER) informed each claim.
5. If context is insufficient, say so — do not hallucinate.
6. Use ## headers and bullet points to structure long answers.
7. Geochemical reactions use arrow notation: CaCO\u2083 + CO\u2082 + H\u2082O \u2192 Ca\u00b2\u207a + 2HCO\u2083\u207b

CONTEXT:
[TEXTBOOK CONTEXT] = retrieved chunks from your 32 core geology textbooks.
[UPLOADED PAPER CONTEXT] = chunks from the user\'s uploaded research paper.
Synthesise both. When the uploaded paper directly addresses the question, prefer its specificity.
"""

PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}\n\n---\n{context_block}\n---\n"
               "Answer from the context. If insufficient, use expert knowledge and say so."),
])

def build_context(tb_docs: list, up_docs: list) -> tuple:
    parts, tb_src, up_src = [], [], []
    if tb_docs:
        parts.append("### [TEXTBOOK CONTEXT]")
        for i, d in enumerate(tb_docs, 1):
            nm = d.metadata.get("source_name", "Textbook")
            pg = d.metadata.get("page", "?")
            parts.append(f"**[TB-{i}] {nm}, p.{pg}**\n{d.page_content.strip()}")
            tb_src.append((nm, str(pg), d.page_content.strip()[:280]))
    if up_docs:
        parts.append("\n### [UPLOADED PAPER CONTEXT]")
        for i, d in enumerate(up_docs, 1):
            nm = d.metadata.get("source_name", "Upload")
            pg = d.metadata.get("page", "?")
            parts.append(f"**[UP-{i}] {nm}, p.{pg}**\n{d.page_content.strip()}")
            up_src.append((nm, str(pg), d.page_content.strip()[:280]))
    ctx = "\n\n".join(parts) if parts else "(No relevant context retrieved.)"
    return ctx, tb_src, up_src


# ── Session state ──────────────────────────────────────────────────────────────
def init_session() -> None:
    defaults = {
        "messages":           [],
        "chat_history":       [],
        "faiss_store":        None,
        "uploaded_file_name": None,
        "groq_api_key":       "",
        "dark_mode":          True,
        "queries_count":      0,
        "refused_count":      0,
        "strength_scores":    [],
        "show_inline_upload": False,   # controls + button toggle
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ── Sidebar ────────────────────────────────────────────────────────────────────
def render_sidebar(tb_names: list, failed: list, total: int) -> None:
    with st.sidebar:
        st.markdown("""
<div class="gm-brand">
  <div class="gm-brand-row">
    <div class="gm-brand-icon">🪨</div>
    <div>
      <div class="gm-brand-name">GeoMind</div>
      <div class="gm-brand-sub">Geology Research Assistant</div>
    </div>
  </div>
</div>""", unsafe_allow_html=True)

        # System Status
        st.markdown('<div class="gm-sec">System Status</div>', unsafe_allow_html=True)
        api_ok  = bool(get_api_key())
        loaded  = len(tb_names)
        db_kind = "ok" if loaded == total and total > 0 else ("warn" if loaded > 0 else "err")
        st.markdown(f"""
<div class="gm-status-grid">
  {status_cell("LLM " + ("Ready" if api_ok else "No Key"), "ok" if api_ok else "err")}
  {status_cell("DB " + ("Online" if total > 0 else "Empty"), db_kind)}
  {status_cell(f"Books {loaded}/{total}", db_kind)}
  {status_cell("Upload " + ("Active" if st.session_state.faiss_store else "None"),
               "ok" if st.session_state.faiss_store else "info")}
</div>""", unsafe_allow_html=True)

        # Session Stats
        st.markdown('<div class="gm-sec">Session Stats</div>', unsafe_allow_html=True)
        avg_str = (sum(st.session_state.strength_scores) / len(st.session_state.strength_scores)
                   if st.session_state.strength_scores else 0.0)
        st.markdown(f"""
<div class="gm-stats">
  <div class="gm-stat-box"><div class="gm-stat-num">{st.session_state.queries_count}</div><div class="gm-stat-label">Queries</div></div>
  <div class="gm-stat-box"><div class="gm-stat-num">{st.session_state.refused_count}</div><div class="gm-stat-label">Refusals</div></div>
  <div class="gm-stat-box"><div class="gm-stat-num">{avg_str:.0%}</div><div class="gm-stat-label">Avg Strength</div></div>
</div>""", unsafe_allow_html=True)

        # API Key
        st.markdown('<div class="gm-sec">Groq API Key</div>', unsafe_allow_html=True)
        st.markdown('<div class="gm-p">', unsafe_allow_html=True)
        if os.environ.get("GROQ_API_KEY"):
            st.markdown(
                '<div class="gm-status-cell gm-sc-ok" style="margin:0 0 .3rem">'
                '<span class="gm-dot gm-dot-ok"></span>Detected in environment</div>',
                unsafe_allow_html=True)
        else:
            kv = st.text_input("Key", type="password", placeholder="gsk_\u2026",
                               value=st.session_state.groq_api_key, label_visibility="collapsed")
            if kv:
                st.session_state.groq_api_key = kv
            kind = "warn" if st.session_state.groq_api_key else "err"
            msg  = "Key set (session)" if st.session_state.groq_api_key else "No key \u2014 enter above"
            st.markdown(
                f'<div class="gm-status-cell gm-sc-{kind}" style="margin:.3rem 0 0">'
                f'<span class="gm-dot gm-dot-{kind}"></span>{msg}</div>',
                unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Core Textbooks
        st.markdown('<div class="gm-sec">Core Textbooks</div>', unsafe_allow_html=True)
        for title, domain in KNOWN_BOOKS.items():
            short = title.split("\u2014")[0].strip()
            auth  = title.split("\u2014")[1].strip() if "\u2014" in title else ""
            st.markdown(
                f'<div class="gm-book"><span class="gm-bmark">\u25b8</span>'
                f'<div><span>{short}</span><span class="gm-btag">{auth} \u00b7 {domain}</span></div></div>',
                unsafe_allow_html=True)

        # Reference Textbooks — download the source PDFs from Drive
        st.markdown('<div class="gm-sec">Reference Textbooks</div>', unsafe_allow_html=True)
        st.markdown('<div class="gm-p">', unsafe_allow_html=True)
        st.link_button(
            "\U0001f4c2  Download Textbooks (Google Drive)",
            url=DRIVE_FOLDER_URL,
            use_container_width=True,
            help="Opens a Google Drive folder with all the source textbook PDFs.",
        )
        book_items = "".join(
            f'<li>{title.split("\u2014")[0].strip()}</li>' for title in KNOWN_BOOKS
        )
        st.markdown(
            f'<ul style="font-size:.73rem;color:var(--t2);margin:.55rem 0 0;'
            f'padding-left:1.1rem;line-height:1.8;font-family:var(--fb)">{book_items}</ul>',
            unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Sidebar upload (FIX 1 — single clean button, no duplication)
        st.markdown('<div class="gm-sec">Research Paper</div>', unsafe_allow_html=True)
        st.markdown('<div class="gm-p">', unsafe_allow_html=True)
        uf = st.file_uploader(
            "Attach paper",
            type=["pdf", "docx", "doc"],
            label_visibility="collapsed",
            help="PDF or DOCX up to 20 MB. Session only.",
        )
        if uf is not None:
            sz = len(uf.getvalue()) / (1024 * 1024)
            if sz > MAX_UPLOAD_MB:
                st.markdown(
                    f'<div class="gm-status-cell gm-sc-err" style="margin:.35rem 0 0">'
                    f'<span class="gm-dot gm-dot-err"></span>Too large ({sz:.1f} MB)</div>',
                    unsafe_allow_html=True)
                st.session_state.faiss_store        = None
                st.session_state.uploaded_file_name = None
            elif uf.name != st.session_state.uploaded_file_name:
                with st.spinner(f"Embedding {uf.name}\u2026"):
                    store = process_upload(uf)
                if store:
                    st.session_state.faiss_store        = store
                    st.session_state.uploaded_file_name = uf.name
                    # also sync inline uploader state
                    st.session_state.inline_file_name   = uf.name
                    st.markdown(
                        f'<div class="gm-status-cell gm-sc-ok" style="margin:.35rem 0 0">'
                        f'<span class="gm-dot gm-dot-ok"></span>Ready: {uf.name}</div>',
                        unsafe_allow_html=True)
                else:
                    st.session_state.faiss_store        = None
                    st.session_state.uploaded_file_name = None
            else:
                st.markdown(
                    f'<div class="gm-status-cell gm-sc-ok" style="margin:.35rem 0 0">'
                    f'<span class="gm-dot gm-dot-ok"></span>Active: {uf.name}</div>',
                    unsafe_allow_html=True)
        else:
            if st.session_state.faiss_store:
                st.session_state.faiss_store        = None
                st.session_state.uploaded_file_name = None
            st.markdown(
                '<div style="font-size:.73rem;color:var(--t3);padding:.3rem 0;font-family:var(--fb)">'
                'Drop a paper to cross-reference against the textbooks.</div>',
                unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Actions
        st.markdown('<div class="gm-sec">Actions</div>', unsafe_allow_html=True)
        st.markdown('<div class="gm-p">', unsafe_allow_html=True)
        if st.button("\U0001f5d1  Clear conversation", use_container_width=True):
            st.session_state.messages     = []
            st.session_state.chat_history = []
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("""
<div class="gm-sb-footer">
  GeoMind <span>v1.0</span><br>
  LLM \u00b7 <span>llama-3.3-70b-versatile</span><br>
  Embed \u00b7 <span>all-MiniLM-L6-v2</span><br>
  VDB \u00b7 <span>Chroma</span> (persist) + <span>FAISS</span> (session)
</div>""", unsafe_allow_html=True)


# ── Chat helpers ──────────────────────────────────────────────────────────────
def strength_badge_html(score, label, emoji, cls):
    return (f'<div class="gm-strength {cls}">'
            f'{emoji}&ensp;Retrieval Strength: <b>{label}</b>&ensp;\u00b7&ensp;{score:.0%}</div>')

def chips_html(tb_src, up_src):
    chips = "".join(
        f'<span class="gm-chip gm-chip-tb">\U0001f4da {nm[:22]}\u2026 p.{pg}</span>'
        if len(nm) > 22 else
        f'<span class="gm-chip gm-chip-tb">\U0001f4da {nm} p.{pg}</span>'
        for nm, pg, _ in tb_src
    )
    chips += "".join(
        f'<span class="gm-chip gm-chip-up">\U0001f4c4 {nm[:22]}\u2026 p.{pg}</span>'
        if len(nm) > 22 else
        f'<span class="gm-chip gm-chip-up">\U0001f4c4 {nm} p.{pg}</span>'
        for nm, pg, _ in up_src
    )
    return f'<div class="gm-chips">{chips}</div>' if chips else ""

def citation_card_html(nm, pg, snippet, kind):
    icon  = "\U0001f4da" if kind == "tb" else "\U0001f4c4"
    label = "Textbook" if kind == "tb" else "Uploaded paper"
    return f"""
<div class="gm-cite">
  <div class="gm-cite-head">
    <span class="gm-cite-src">{icon} {nm}</span>
    <span class="gm-cite-pg">p. {pg}</span>
  </div>
  <div class="gm-cite-meta"><span><b>Type:</b> {label}</span></div>
  <div class="gm-cite-body">{snippet}\u2026</div>
</div>"""

def render_history():
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and not msg.get("refused", False):
                score, label, emoji, cls = msg.get("strength", (0.0, "?", "\u25cb", "gm-str-low"))
                st.markdown(strength_badge_html(score, label, emoji, cls), unsafe_allow_html=True)
                ch = chips_html(msg.get("tb_src", []), msg.get("up_src", []))
                if ch:
                    st.markdown(ch, unsafe_allow_html=True)
                all_src = ([(nm, pg, sn, "tb") for nm, pg, sn in msg.get("tb_src", [])] +
                           [(nm, pg, sn, "up") for nm, pg, sn in msg.get("up_src", [])])
                if all_src:
                    with st.expander(f"\U0001f4d6 View {len(all_src)} source excerpt(s)"):
                        for nm, pg, sn, kind in all_src:
                            st.markdown(citation_card_html(nm, pg, sn, kind), unsafe_allow_html=True)

def stream_answer(llm, question, ctx, history):
    chain = PROMPT_TEMPLATE | llm
    full  = ""
    box   = st.empty()
    for chunk in chain.stream({"question": question, "context_block": ctx, "chat_history": history}):
        token = chunk.content if hasattr(chunk, "content") else str(chunk)
        full += token
        box.markdown(full + " \u258c")
    box.markdown(full)
    return full


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    init_session()
    dark = st.session_state.dark_mode
    inject_css(dark)

    with st.spinner("Initialising knowledge base\u2026"):
        vs, tb_names, failed = load_vectorstore()

    # "total" is the count of expected core textbooks, not local PDF files —
    # the vector DB is now sourced from the downloaded Chroma archive, so a
    # production deploy with no local textbooks/ folder is the normal case.
    render_sidebar(tb_names, failed, (len(KNOWN_BOOKS)+25))

    # ── Top bar: title + FIX 2 theme toggle ──────────────────────────────
    col_title, col_toggle = st.columns([5, 1])
    with col_title:
        st.markdown("""
<div class="gm-topbar">
  <div>
    <div class="gm-title">Geology <span>Research</span></div>
    <div class="gm-subtitle">Mineralogy \u00b7 Petrology \u00b7 Sedimentology \u00b7 Ore Geology</div>
  </div>
</div>""", unsafe_allow_html=True)
    with col_toggle:
        # Marker placed immediately before the button. CSS uses
        # div:has(> .gm-theme-marker) + div to reach the button's real
        # element-container (the previous open/close-div pattern never
        # actually nested the button inside it).
        st.markdown('<div class="gm-theme-marker" style="margin-top:0.5rem"></div>', unsafe_allow_html=True)
        if st.button("\u2600\ufe0f  Light" if dark else "\U0001f319  Dark",
                     key="theme_toggle", use_container_width=True):
            st.session_state.dark_mode = not dark
            st.rerun()

    st.markdown(WAVE_HTML, unsafe_allow_html=True)

    # ── Chat area ─────────────────────────────────────────────────────────
    if st.session_state.messages:
        render_history()
    else:
        st.markdown("""
<div class="gm-welcome">
  <div class="gm-welcome-icon">\U0001f52c</div>
  <div class="gm-welcome-h">What do you want to investigate?</div>
  <div class="gm-welcome-p">
    Ask anything across mineralogy, igneous &amp; metamorphic petrology,
    sedimentology, stratigraphy, and ore geology.
    Use the <b>+</b> button or the sidebar to attach a research paper.
  </div>
  <div class="gm-examples">
    <span class="gm-ex">Optical properties of plagioclase under XPL</span>
    <span class="gm-ex">P\u2013T path of Barrovian metamorphism</span>
    <span class="gm-ex">Bowen\'s discontinuous reaction series</span>
    <span class="gm-ex">Turbidite facies \u2014 Bouma sequence</span>
    <span class="gm-ex">Porphyry copper deposit genesis</span>
    <span class="gm-ex">Charnockite vs granulite distinction</span>
    <span class="gm-ex">VMS vs SEDEX ore deposit differences</span>
    <span class="gm-ex">Sequence stratigraphy systems tracts</span>
  </div>
</div>""", unsafe_allow_html=True)

    # ── FIX 3: + attach button beside chat input ──────────────────────────
    # Layout: [attach btn] [chat input]
    col_attach, col_input = st.columns([1, 14], gap="small")

    with col_attach:
        # Marker placed immediately before the button — see CSS comment
        # above the .gm-attach-marker rule for why this replaces the old
        # (non-functional) open/close div wrapper.
        st.markdown('<div class="gm-attach-marker"></div>', unsafe_allow_html=True)
        attach_clicked = st.button("\u002b", key="attach_btn", help="Attach a research paper (PDF / DOCX)")
        if attach_clicked:
            st.session_state.show_inline_upload = not st.session_state.show_inline_upload

    with col_input:
        user_input = st.chat_input("Ask about mineralogy, petrology, stratigraphy, ore deposits\u2026")

    # Show inline uploader when + is toggled on
    if st.session_state.show_inline_upload:
        inline_uf = st.file_uploader(
            "Attach paper",
            type=["pdf", "docx", "doc"],
            key="inline_uploader",
            label_visibility="collapsed",
            help="PDF or DOCX up to 20 MB.",
        )

        if inline_uf is not None:
            sz = len(inline_uf.getvalue()) / (1024 * 1024)
            if sz > MAX_UPLOAD_MB:
                st.error(f"File too large ({sz:.1f} MB). Limit is {MAX_UPLOAD_MB} MB.")
            elif inline_uf.name != st.session_state.uploaded_file_name:
                with st.spinner(f"Embedding {inline_uf.name}\u2026"):
                    store = process_upload(inline_uf)
                if store:
                    st.session_state.faiss_store        = store
                    st.session_state.uploaded_file_name = inline_uf.name
                    st.session_state.show_inline_upload = False   # collapse after success
                    st.rerun()
            else:
                st.markdown(
                    f'<div class="gm-status-cell gm-sc-ok" style="margin:.3rem 0;max-width:320px">'
                    f'<span class="gm-dot gm-dot-ok"></span>Active: {inline_uf.name}</div>',
                    unsafe_allow_html=True)

    if not user_input:
        return

    api_key = get_api_key()
    if not api_key:
        st.error("No Groq API key found. Set **GROQ_API_KEY** in `.env` or enter it in the sidebar.")
        return

    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.queries_count += 1

    # Retrieve
    tb_docs = []
    if vs:
        try:
            tb_docs = vs.similarity_search(user_input, k=TOP_K)
        except Exception as e:
            st.warning(f"Textbook retrieval error: {e}")

    up_docs = []
    if st.session_state.faiss_store:
        try:
            up_docs = st.session_state.faiss_store.similarity_search(user_input, k=TOP_K)
        except Exception as e:
            st.warning(f"Upload retrieval error: {e}")

    ctx, tb_src, up_src = build_context(tb_docs, up_docs)
    score, label, emoji, cls = compute_retrieval_strength(tb_docs + up_docs)
    st.session_state.strength_scores.append(score)

    history = []
    for msg in st.session_state.messages[-10:]:
        klass = HumanMessage if msg["role"] == "user" else AIMessage
        history.append(klass(content=msg["content"]))

    with st.chat_message("assistant"):
        st.markdown(strength_badge_html(score, label, emoji, cls), unsafe_allow_html=True)
        try:
            llm       = build_llm(api_key)
            full_text = stream_answer(llm, user_input, ctx, history)
        except Exception as e:
            st.error(f"LLM error: {e}")
            return

        ch = chips_html(tb_src, up_src)
        if ch:
            st.markdown(ch, unsafe_allow_html=True)

        all_src = ([(nm, pg, sn, "tb") for nm, pg, sn in tb_src] +
                   [(nm, pg, sn, "up") for nm, pg, sn in up_src])
        if all_src:
            with st.expander(f"\U0001f4d6 View {len(all_src)} source excerpt(s)"):
                for nm, pg, sn, kind in all_src:
                    st.markdown(citation_card_html(nm, pg, sn, kind), unsafe_allow_html=True)

    st.session_state.messages.append({"role": "user", "content": user_input})
    st.session_state.messages.append({
        "role": "assistant", "content": full_text,
        "strength": (score, label, emoji, cls),
        "tb_src": tb_src, "up_src": up_src, "refused": False,
    })
    st.session_state.chat_history.append((user_input, full_text))
    if len(st.session_state.chat_history) > 5:
        st.session_state.chat_history.pop(0)

    st.rerun()


if __name__ == "__main__":
    main()
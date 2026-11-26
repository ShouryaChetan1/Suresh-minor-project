"""FastAPI web interface for CodePilot AI repository analysis and grounded Q&A."""
import os
from pathlib import Path
import time

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

import Codepilot
import ask_repository
import chunk_pipeline
from embeddings import EmbeddingError, LocalEmbeddingModel
from retrieval_orchestration import (
    RetrievalOrchestrationError,
    build_retrieval_context,
    search_context,
)
from grounded_answer import AnswerGenerationError, answer_from_results

from openai_compatible import (
    LLMConfigurationError,
    LLMConnectionError,
    LLMHTTPError,
    LLMResponseError,
    LLMTimeoutError,
    OpenAICompatibleClient,
)

app = FastAPI(title="CodePilot AI", version="1.0.0")

_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CodePilot AI</title>
  <style>
    :root {
      --bg: #0b0f19;
      --sidebar: #101423;
      --card: #151a2c;
      --card-inner: #0e1322;
      --border: #232942;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --purple: #7c3aed;
      --indigo: #4f46e5;
      --green-bg: rgba(16, 185, 129, 0.14);
      --green-border: rgba(16, 185, 129, 0.35);
      --green-text: #34d399;
      font-family: Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      color-scheme: dark;
    }
    * { box-sizing: border-box; }
    body { margin: 0; background: var(--bg); color: var(--text); display: flex; min-height: 100vh; }

    /* Sidebar */
    .sidebar {
      width: 260px; flex-shrink: 0; background: var(--sidebar);
      border-right: 1px solid var(--border); padding: 1.25rem 1rem;
      display: flex; flex-direction: column; gap: 1.15rem;
    }
    .brand { display: flex; align-items: center; gap: 0.7rem; padding: 0.2rem 0.25rem; }
    .logo-badge {
      width: 36px; height: 36px; border-radius: 10px; flex-shrink: 0;
      background: linear-gradient(135deg, #3b82f6, #8b5cf6);
      display: grid; place-items: center; font-weight: 800; font-size: 0.9rem; color: #fff;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .brand-title { font-weight: 700; font-size: 1.1rem; letter-spacing: -0.01em; }
    .brand-title span { color: #a855f7; }
    .brand-sub { font-size: 0.72rem; color: var(--muted); margin-top: 2px; }

    .nav { display: flex; flex-direction: column; gap: 0.3rem; }
    .nav-item {
      display: flex; align-items: center; gap: 0.65rem; padding: 0.6rem 0.85rem;
      border-radius: 8px; color: #cbd5e1; font-size: 0.88rem; font-weight: 500;
      cursor: pointer; border: none; background: transparent; text-align: left; width: 100%;
      transition: background 0.15s, color 0.15s;
    }
    .nav-item:hover { background: rgba(255,255,255,0.05); color: #fff; }
    .nav-item.active {
      background: linear-gradient(90deg, rgba(124,58,237,0.85), rgba(79,70,229,0.55));
      color: #fff; box-shadow: 0 2px 12px rgba(109,40,217,0.28);
    }

    .side-card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 10px; padding: 0.85rem;
    }
    .side-card-title { font-size: 0.82rem; font-weight: 600; color: #e2e8f0; margin-bottom: 0.65rem; display: flex; align-items: center; gap: 0.45rem; }
    .status-pill {
      display: flex; align-items: center; gap: 0.45rem; padding: 0.4rem 0.65rem;
      border-radius: 7px; font-size: 0.78rem; font-weight: 600; margin-bottom: 0.75rem;
      background: var(--green-bg); border: 1px solid var(--green-border); color: var(--green-text);
    }
    .status-pill.pending {
      background: rgba(245, 158, 11, 0.12); border-color: rgba(245, 158, 11, 0.35); color: #fbbf24;
    }
    .stat-row { display: flex; justify-content: space-between; font-size: 0.8rem; padding: 0.28rem 0; color: var(--muted); }
    .stat-row strong { color: #f8fafc; font-weight: 600; }

    .side-label { font-size: 0.78rem; color: var(--muted); margin-bottom: 0.35rem; display: flex; align-items: center; gap: 0.4rem; }
    select, .side-input {
      width: 100%; background: var(--card-inner); color: #f8fafc;
      border: 1px solid var(--border); border-radius: 8px; padding: 0.5rem 0.65rem;
      font-size: 0.82rem; outline: none;
    }
    select:focus, input:focus { border-color: #7c3aed; }

    /* Main */
    .main { flex: 1; padding: 1.5rem 2rem; max-width: 1200px; width: 100%; overflow-x: hidden; }
    .hero { display: flex; align-items: center; gap: 0.9rem; margin-bottom: 1.25rem; }
    .hero .logo-badge { width: 46px; height: 46px; font-size: 1.05rem; border-radius: 12px; }
    .hero h1 { margin: 0; font-size: 1.75rem; font-weight: 700; letter-spacing: -0.02em; }
    .hero h1 span { color: #a855f7; }
    .hero p { margin: 0.2rem 0 0; color: var(--muted); font-size: 0.92rem; }

    .feature-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.9rem; margin-bottom: 1.15rem; }
    .feature-card {
      background: var(--card); border: 1px solid var(--border); border-radius: 10px;
      padding: 0.95rem 1rem; display: flex; gap: 0.8rem; align-items: flex-start;
      cursor: pointer; transition: border-color 0.15s, transform 0.15s;
    }
    .feature-card:hover { border-color: #4f46e5; transform: translateY(-1px); }
    .feature-icon {
      width: 36px; height: 36px; border-radius: 9px; flex-shrink: 0;
      display: grid; place-items: center; font-size: 1rem;
    }
    .fi-blue { background: rgba(59,130,246,0.16); color: #60a5fa; border: 1px solid rgba(59,130,246,0.3); }
    .fi-purple { background: rgba(168,85,247,0.16); color: #c084fc; border: 1px solid rgba(168,85,247,0.3); }
    .fi-indigo { background: rgba(99,102,241,0.16); color: #818cf8; border: 1px solid rgba(99,102,241,0.3); }
    .feature-title { font-size: 0.92rem; font-weight: 600; margin-bottom: 0.25rem; }
    .feature-desc { font-size: 0.78rem; color: var(--muted); line-height: 1.4; }

    .section-title { font-size: 1.05rem; font-weight: 600; margin-bottom: 0.65rem; display: flex; align-items: center; gap: 0.5rem; }
    .analysis-bar {
      background: var(--card); border: 1px solid var(--border); border-radius: 10px;
      padding: 0.95rem 1.15rem; margin-bottom: 1.1rem;
      display: grid; grid-template-columns: 1.5fr 1.3fr auto; gap: 1rem; align-items: center;
    }
    .repo-box { display: flex; align-items: center; gap: 0.75rem; min-width: 0; }
    .repo-path-input {
      background: transparent; border: 1px dashed transparent; color: #60a5fa;
      font-size: 0.84rem; padding: 0.2rem 0.4rem; border-radius: 5px; width: 100%;
    }
    .repo-path-input:hover, .repo-path-input:focus { border-color: #475569; background: var(--card-inner); outline: none; }
    .metrics-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.4rem 1.25rem; font-size: 0.82rem; color: var(--muted); }
    .metrics-grid strong { color: #f8fafc; }
    .analysis-right { text-align: right; }
    .btn-green {
      background: rgba(16, 185, 129, 0.16); border: 1px solid rgba(16, 185, 129, 0.45);
      color: #34d399; padding: 0.42rem 0.85rem; border-radius: 7px; font-size: 0.8rem;
      font-weight: 600; cursor: pointer;
    }
    .btn-green:hover { background: rgba(16, 185, 129, 0.25); }
    .elapsed { font-size: 0.73rem; color: var(--muted); margin-top: 0.35rem; }

    /* Tabs */
    .tabs { display: flex; gap: 0.5rem; border-bottom: 1px solid var(--border); margin-bottom: 1rem; }
    .tab-btn {
      background: transparent; border: none; color: var(--muted); padding: 0.65rem 1rem;
      font-size: 0.88rem; font-weight: 600; cursor: pointer; border-bottom: 2px solid transparent;
      display: flex; align-items: center; gap: 0.45rem;
    }
    .tab-btn:hover { color: #fff; }
    .tab-btn.active { color: #fff; border-bottom-color: #8b5cf6; background: rgba(139, 92, 246, 0.12); border-radius: 8px 8px 0 0; }

    /* Ask bar */
    .ask-row { display: flex; gap: 0.65rem; margin-bottom: 1rem; }
    .ask-input {
      flex: 1; background: var(--card); border: 1px solid var(--border); color: #f8fafc;
      border-radius: 9px; padding: 0.75rem 1rem; font-size: 0.92rem; outline: none;
    }
    .ask-input:focus { border-color: #7c3aed; }
    .ask-btn {
      background: linear-gradient(135deg, #7c3aed, #4f46e5); color: #fff; border: none;
      border-radius: 9px; padding: 0 1.35rem; font-weight: 600; font-size: 0.9rem;
      cursor: pointer; display: flex; align-items: center; gap: 0.45rem;
    }
    .ask-btn:disabled { opacity: 0.6; cursor: wait; }

    /* Answer card */
    .answer-card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 1.15rem; }
    .answer-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.65rem; }
    .answer-title { display: flex; align-items: center; gap: 0.6rem; font-weight: 600; font-size: 0.98rem; }
    .confidence-badge { font-size: 0.75rem; padding: 0.2rem 0.6rem; border-radius: 999px; background: rgba(99,102,241,0.18); color: #a5b4fc; border: 1px solid rgba(99,102,241,0.35); }
    .answer-body { font-size: 0.9rem; line-height: 1.6; color: #e2e8f0; margin-bottom: 1rem; white-space: pre-wrap; }
    .answer-body code { background: #0f172a; border: 1px solid #334155; padding: 0.1rem 0.35rem; border-radius: 4px; font-size: 0.84rem; color: #93c5fd; }

    .evidence-grid { display: grid; grid-template-columns: 1.6fr 1fr; gap: 0.9rem; }
    .code-box, .sources-box {
      background: var(--card-inner); border: 1px solid var(--border); border-radius: 8px; overflow: hidden;
    }
    .box-header {
      padding: 0.55rem 0.85rem; border-bottom: 1px solid var(--border); font-size: 0.8rem;
      color: #cbd5e1; font-weight: 600; display: flex; align-items: center; gap: 0.45rem;
      background: rgba(255,255,255,0.02);
    }
    .code-lines { padding: 0.7rem 0.85rem; margin: 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.79rem; line-height: 1.55; overflow-x: auto; color: #cbd5e1; }
    .code-line { display: flex; gap: 0.9rem; }
    .ln { color: #64748b; user-select: none; min-width: 2.2rem; text-align: right; }

    .source-list { padding: 0.65rem 0.85rem; display: flex; flex-direction: column; gap: 0.5rem; }
    .source-item {
      background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 0.45rem 0.6rem;
      color: #60a5fa; font-size: 0.82rem; text-align: left; cursor: pointer; display: flex;
      justify-content: space-between; align-items: center;
    }
    .source-item:hover, .source-item.active { background: rgba(59,130,246,0.12); border-color: rgba(59,130,246,0.35); }

    .list-panel { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 1rem; }
    .file-list { max-height: 360px; overflow-y: auto; display: grid; grid-template-columns: repeat(auto-fill, minmax(270px, 1fr)); gap: 0.45rem; }
    .file-chip { background: var(--card-inner); border: 1px solid var(--border); border-radius: 6px; padding: 0.45rem 0.65rem; font-size: 0.8rem; color: #cbd5e1; font-family: ui-monospace, monospace; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .err-text { color: #fca5a5; }
    .hidden { display: none !important; }

    @media (max-width: 960px) {
      body { flex-direction: column; }
      .sidebar { width: 100%; }
      .feature-grid, .analysis-bar, .evidence-grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <aside class="sidebar">
    <div class="brand">
      <div class="logo-badge">&lt;/&gt;</div>
      <div>
        <div class="brand-title">CodePilot <span>AI</span></div>
        <div class="brand-sub">Repository-Aware Coding Assistant</div>
      </div>
    </div>

    <nav class="nav">
      <button class="nav-item active" onclick="switchNav('home', this)">&#127968; Home</button>
      <button class="nav-item" onclick="switchNav('analyze', this)">&#128269; Analyze Repository</button>
      <button class="nav-item" onclick="switchNav('ask', this)">&#128172; Ask a Question</button>
      <button class="nav-item" onclick="switchNav('insights', this)">&#128202; Repository Insights</button>
      <button class="nav-item" onclick="switchNav('settings', this)">&#9881;&#65039; Settings</button>
    </nav>

    <div class="side-card">
      <div class="side-card-title">&#9745; Repository Status</div>
      <div id="sideStatus" class="status-pill pending">&#9203; Analyzing...</div>
      <div class="stat-row"><span>Files</span><strong id="sFiles">-</strong></div>
      <div class="stat-row"><span>Functions</span><strong id="sFuncs">-</strong></div>
      <div class="stat-row"><span>Classes</span><strong id="sClasses">-</strong></div>
      <div class="stat-row"><span>Code Chunks</span><strong id="sChunks">-</strong></div>
    </div>

    <div>
      <div class="side-label">&#129302; Model</div>
      <select id="modelSelect">
        <option value="qwen2.5-coder:1.5b">Qwen2.5-Coder-1.5B</option>
      </select>
    </div>

    <div>
      <div class="side-label">&#129521; Embedding Model</div>
      <select id="embedSelect">
        <option value="jinaai/jina-embeddings-v2-base-code">jina-embeddings-v2-base-code</option>
      </select>
    </div>
  </aside>

  <main class="main">
    <div class="hero">
      <div class="logo-badge">&lt;/&gt;</div>
      <div>
        <h1>CodePilot <span>AI</span></h1>
        <p>Understand, Explore, and Query Your Codebase with AI</p>
      </div>
    </div>

    <div class="feature-grid">
      <div class="feature-card" onclick="runAnalyze()">
        <div class="feature-icon fi-blue">&#128193;</div>
        <div>
          <div class="feature-title">Analyze Repository</div>
          <div class="feature-desc">Parse your code, build indexes, and create a semantic search space.</div>
        </div>
      </div>
      <div class="feature-card" onclick="switchTab('ask')">
        <div class="feature-icon fi-purple">&#128172;</div>
        <div>
          <div class="feature-title">Ask Questions</div>
          <div class="feature-desc">Get repository-specific answers with source references.</div>
        </div>
      </div>
      <div class="feature-card" onclick="switchTab('summary')">
        <div class="feature-icon fi-indigo">&#128218;</div>
        <div>
          <div class="feature-title">Explore Insights</div>
          <div class="feature-desc">View repository structure, symbols, and dependencies.</div>
        </div>
      </div>
    </div>

    <div class="section-title">Repository Analysis <span id="analysisCheck" style="color:#34d399;">&#10004;</span></div>
    <div class="analysis-bar">
      <div class="repo-box">
        <div style="font-size:1.5rem;">&#128194;</div>
        <div style="flex:1; min-width:0;">
          <div style="font-size:0.86rem; font-weight:600;">Repository</div>
          <input id="repoPath" class="repo-path-input" value="." title="Click to edit repository path" />
        </div>
      </div>
      <div class="metrics-grid">
        <div>Files Analyzed: <strong id="mFiles">-</strong></div>
        <div>Functions: <strong id="mFuncs">-</strong></div>
        <div>Classes: <strong id="mClasses">-</strong></div>
        <div>Code Chunks: <strong id="mChunks">-</strong></div>
      </div>
      <div class="analysis-right">
        <button id="analyzeBtn" class="btn-green" onclick="runAnalyze()">&#10003; Analysis Completed</button>
        <div id="elapsedText" class="elapsed">Running initial scan...</div>
      </div>
    </div>

    <div class="tabs">
      <button id="tabBtn-ask" class="tab-btn active" onclick="switchTab('ask')">&#128172; Ask a Question</button>
      <button id="tabBtn-structure" class="tab-btn" onclick="switchTab('structure')">&#128193; Repository Structure</button>
      <button id="tabBtn-summary" class="tab-btn" onclick="switchTab('summary')">&#128200; Analysis Summary</button>
      <button id="tabBtn-settings" class="tab-btn" onclick="switchTab('settings')">&#9881;&#65039; Settings</button>
    </div>

    <!-- Ask Tab -->
    <section id="tab-ask">
      <div class="ask-row">
        <input id="question" class="ask-input" placeholder="How is vector search implemented in this project?" onkeydown="if(event.key==='Enter') runAsk()" />
        <button id="askBtn" class="ask-btn" onclick="runAsk()">&#10148; Ask</button>
      </div>

      <div class="answer-card">
        <div class="answer-head">
          <div class="answer-title">
            <div class="logo-badge" style="width:28px;height:28px;font-size:0.72rem;border-radius:7px;">&lt;/&gt;</div>
            Answer
          </div>
          <span id="confidenceBadge" class="confidence-badge hidden"></span>
        </div>
        <div id="answerBody" class="answer-body">Ask any question about the analyzed repository to get a grounded answer with exact file and line citations.</div>

        <div id="evidenceGrid" class="evidence-grid hidden">
          <div class="code-box">
            <div id="codeHeader" class="box-header">&#128196; Source Snippet</div>
            <div id="codeLines" class="code-lines"></div>
          </div>
          <div class="sources-box">
            <div class="box-header">&#128279; Sources</div>
            <div id="sourceList" class="source-list"></div>
          </div>
        </div>
      </div>
    </section>

    <!-- Structure Tab -->
    <section id="tab-structure" class="list-panel hidden">
      <div style="font-size:0.9rem;font-weight:600;margin-bottom:0.75rem;">Analyzed Files</div>
      <div id="fileList" class="file-list"></div>
    </section>

    <!-- Summary Tab -->
    <section id="tab-summary" class="list-panel hidden">
      <div style="font-size:0.9rem;font-weight:600;margin-bottom:0.75rem;">Analysis Summary</div>
      <pre id="summaryPre" style="margin:0;font-size:0.83rem;color:#cbd5e1;white-space:pre-wrap;"></pre>
    </section>

    <!-- Settings Tab -->
    <section id="tab-settings" class="list-panel hidden">
      <div style="font-size:0.9rem;font-weight:600;margin-bottom:0.75rem;">Configuration</div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.85rem;">
        <div>
          <div class="side-label">Ollama / OpenAI Base URL</div>
          <input id="baseUrl" class="side-input" value="http://localhost:11434/v1" />
        </div>
        <div>
          <div class="side-label">Top K Results</div>
          <input id="topK" class="side-input" type="number" min="1" value="5" />
        </div>
      </div>
    </section>
  </main>

  <script>
    let currentCitations = [];

    function switchTab(name) {
      for (const t of ['ask', 'structure', 'summary', 'settings']) {
        document.getElementById('tab-' + t).classList.toggle('hidden', t !== name);
        document.getElementById('tabBtn-' + t).classList.toggle('active', t === name);
      }
    }

    function switchNav(name, el) {
      document.querySelectorAll('.nav-item').forEach(b => b.classList.remove('active'));
      el.classList.add('active');
      if (name === 'home' || name === 'ask') switchTab('ask');
      else if (name === 'analyze') { switchTab('structure'); runAnalyze(); }
      else if (name === 'insights') switchTab('summary');
      else if (name === 'settings') switchTab('settings');
    }

    function formatAnswerHtml(text) {
      const esc = text.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
      return esc.replace(/`([^`]+)`/g, '<code>$1</code>');
    }

    function showCitation(idx) {
      const c = currentCitations[idx];
      if (!c) return;
      document.querySelectorAll('.source-item').forEach((el, i) => el.classList.toggle('active', i === idx));
      document.getElementById('codeHeader').textContent = `${c.file_path} (L${c.start_line} – L${c.end_line})`;
      const box = document.getElementById('codeLines');
      box.innerHTML = '';
      (c.lines || []).forEach(item => {
        const row = document.createElement('div');
        row.className = 'code-line';
        row.innerHTML = `<span class="ln">${item.line}</span><span>${item.text.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')}</span>`;
        box.appendChild(row);
      });
    }

    async function loadModels() {
      try {
        const res = await fetch('/api/models');
        const data = await res.json();
        if (data.models && data.models.length) {
          const sel = document.getElementById('modelSelect');
          sel.innerHTML = '';
          data.models.forEach(m => {
            const opt = document.createElement('option');
            opt.value = m;
            opt.textContent = m === 'qwen2.5-coder:1.5b' ? 'Qwen2.5-Coder-1.5B' : m;
            if (m === 'qwen2.5-coder:1.5b') opt.selected = true;
            sel.appendChild(opt);
          });
        }
      } catch (_) {}
    }

    async function runAnalyze() {
      const btn = document.getElementById('analyzeBtn');
      const pill = document.getElementById('sideStatus');
      btn.textContent = 'Analyzing...';
      pill.className = 'status-pill pending';
      pill.textContent = 'Analyzing...';
      try {
        const res = await fetch('/api/analyze', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ repo_path: document.getElementById('repoPath').value })
        });
        const d = await res.json();
        if (d.error) throw new Error(d.error);
        for (const id of ['sFiles', 'mFiles']) document.getElementById(id).textContent = d.files_analyzed;
        for (const id of ['sFuncs', 'mFuncs']) document.getElementById(id).textContent = d.functions;
        for (const id of ['sClasses', 'mClasses']) document.getElementById(id).textContent = d.classes;
        for (const id of ['sChunks', 'mChunks']) document.getElementById(id).textContent = d.chunks_built.toLocaleString();
        pill.className = 'status-pill';
        pill.innerHTML = '&#10004; Repository Analyzed';
        btn.innerHTML = '&#10003; Analysis Completed';
        document.getElementById('elapsedText').textContent = `Completed in ${d.elapsed_seconds}s`;
        const fileList = document.getElementById('fileList');
        fileList.innerHTML = d.files.map(f => `<div class="file-chip" title="${f}">${f}</div>`).join('');
        document.getElementById('summaryPre').textContent = JSON.stringify({
          root: d.root,
          files_analyzed: d.files_analyzed,
          symbols_indexed: d.symbols_indexed,
          functions: d.functions,
          classes: d.classes,
          chunks_built: d.chunks_built,
          inspection_complete: d.inspection_complete,
          chunk_complete: d.chunk_complete,
          chunk_failures: d.chunk_failures,
          elapsed_seconds: d.elapsed_seconds
        }, null, 2);
      } catch (e) {
        pill.className = 'status-pill pending';
        pill.textContent = 'Analysis Failed';
        btn.textContent = 'Retry Analysis';
        document.getElementById('elapsedText').textContent = e.message;
      }
    }

    async function runAsk() {
      const q = document.getElementById('question').value.trim();
      if (!q) return;
      const btn = document.getElementById('askBtn');
      const body = document.getElementById('answerBody');
      const badge = document.getElementById('confidenceBadge');
      const grid = document.getElementById('evidenceGrid');
      btn.disabled = true;
      body.className = 'answer-body';
      body.textContent = 'Embedding repository and querying ' + document.getElementById('modelSelect').value + '...';
      badge.classList.add('hidden');
      grid.classList.add('hidden');
      try {
        const res = await fetch('/api/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            repo_path: document.getElementById('repoPath').value,
            question: q,
            base_url: document.getElementById('baseUrl').value,
            model: document.getElementById('modelSelect').value,
            top_k: Number(document.getElementById('topK').value) || 5
          })
        });
        const d = await res.json();
        if (!res.ok || d.error) throw new Error(d.error || d.detail || 'Request failed');
        body.innerHTML = formatAnswerHtml(d.answer);
        badge.textContent = 'Confidence: ' + d.confidence;
        badge.classList.remove('hidden');
        currentCitations = d.citations || [];
        const srcList = document.getElementById('sourceList');
        srcList.innerHTML = '';
        if (currentCitations.length) {
          currentCitations.forEach((c, idx) => {
            const b = document.createElement('button');
            b.className = 'source-item' + (idx === 0 ? ' active' : '');
            b.innerHTML = `<span>&#8226; ${c.file_path} (L${c.start_line} – L${c.end_line})</span><span>&#8599;</span>`;
            b.onclick = () => showCitation(idx);
            srcList.appendChild(b);
          });
          showCitation(0);
          grid.classList.remove('hidden');
        }
      } catch (e) {
        body.className = 'answer-body err-text';
        body.textContent = 'Error: ' + e.message;
      } finally {
        btn.disabled = false;
      }
    }

    loadModels();
    runAnalyze();
  </script>
</body>
</html>
"""


class AnalyzeRequest(BaseModel):
    """Request payload for repository inspection and chunking."""

    repo_path: str = "."


class AskRequest(BaseModel):
    """Request payload for grounded repository Q&A."""

    repo_path: str = "."
    question: str
    base_url: str = os.environ.get("OPENAI_BASE_URL") or ask_repository.DEFAULT_BASE_URL
    model: str = os.environ.get("CODEPILOT_MODEL") or ask_repository.DEFAULT_MODEL
    top_k: int = ask_repository.DEFAULT_TOP_K
    api_key: str | None = None


def _read_snippet(repo_root: str, file_path: str, start_line: int, end_line: int) -> list[dict]:
    """Read cited lines safely from the repository for UI display."""
    root = Path(repo_root).resolve()
    target = Path(file_path)
    if not target.is_absolute():
        target = root / target
    target = target.resolve()
    try:
        target.relative_to(root)
    except ValueError:
        return []
    if not target.is_file():
        return []
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    lo = max(1, start_line)
    hi = min(len(lines), end_line)
    return [{"line": n, "text": lines[n - 1]} for n in range(lo, hi + 1)]


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """Serve the CodePilot AI web UI."""
    return _HTML


@app.get("/health")
def health() -> dict:
    """Return service health status."""
    return {"status": "ok"}


@app.get("/api/models")
def list_models() -> dict:
    """Return locally available Ollama model names if reachable."""
    import json
    import urllib.request

    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1.5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        names = [m["name"] for m in payload.get("models", []) if isinstance(m, dict) and "name" in m]
        if ask_repository.DEFAULT_MODEL in names:
            names.remove(ask_repository.DEFAULT_MODEL)
            names.insert(0, ask_repository.DEFAULT_MODEL)
        return {"models": names}
    except Exception:
        return {"models": [ask_repository.DEFAULT_MODEL]}


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest) -> dict:
    """Inspect a repository, count symbols, and build chunks."""
    started = time.perf_counter()
    try:
        report = Codepilot.inspect_repository(req.repo_path, retain_source=True)
        defs = Codepilot.build_definition_index(report.results)
        chunk_report = chunk_pipeline.build_chunk_report(report)
    except (Codepilot.RepositoryDiscoveryError, ValueError, TypeError) as exc:
        return {"error": str(exc)}

    classes = 0
    functions = 0
    for item in report.results:
        for sym in item.get("code_structure", {}).get("symbols", ()):
            kind = sym.get("kind")
            if kind == "class":
                classes += 1
            elif kind in ("function", "method", "async_function", "async_method"):
                functions += 1

    root_path = Path(report.root).resolve()
    rel_files = []
    for r in report.results:
        p = Path(r["file_path"])
        try:
            rel_files.append(str(p.relative_to(root_path)))
        except ValueError:
            rel_files.append(str(p))

    return {
        "root": report.root,
        "files_analyzed": len(report.results),
        "inspection_complete": report.complete,
        "truncated": report.truncated,
        "truncation_reason": report.truncation_reason,
        "symbols_indexed": len(defs),
        "functions": functions,
        "classes": classes,
        "chunks_built": len(chunk_report.index.chunks),
        "chunk_complete": chunk_report.complete,
        "chunk_failures": len(chunk_report.failures),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "files": rel_files,
    }


class _SafeLocalEmbeddingModel:
    """Wrap LocalEmbeddingModel with small batches and 1-by-1 fallback to bound ONNX memory."""

    def __init__(self):
        self._inner = LocalEmbeddingModel()
        self.model_name = self._inner.model_name
        self.dimension = self._inner.dimension

    def embed(self, texts):
        """Embed texts in small batches, falling back to 1-by-1 on memory spikes."""
        items = list(texts)
        out = []
        for idx in range(0, len(items), 4):
            batch = items[idx : idx + 4]
            try:
                out.extend(self._inner.embed(batch))
            except Exception:
                for item in batch:
                    out.append(self._inner.embed([item])[0])
        return tuple(out)

    def close(self):
        """Release the underlying LocalEmbeddingModel."""
        self._inner.close()


_CONTEXT_CACHE: dict[str, object] = {}


@app.post("/api/ask")
def ask(req: AskRequest) -> dict:
    """Answer one repository question using cached local embeddings and an LLM."""
    try:
        resolved_key = req.api_key or os.environ.get("OPENAI_API_KEY") or None
        if resolved_key:
            client = OpenAICompatibleClient(
                base_url=req.base_url,
                model=req.model,
                api_key=resolved_key,
                timeout=ask_repository.DEFAULT_TIMEOUT,
                temperature=0,
            )
        else:
            client = ask_repository.make_client(
                base_url=req.base_url,
                model=req.model,
                timeout=ask_repository.DEFAULT_TIMEOUT,
            )
        cache_key = str(Path(req.repo_path).resolve())
        context = _CONTEXT_CACHE.get(cache_key)
        if context is None:
            embedding_model = _SafeLocalEmbeddingModel()
            context = build_retrieval_context(
                req.repo_path,
                model=embedding_model,
                batch_size=16,
            )
            _CONTEXT_CACHE[cache_key] = context
        results = search_context(context, req.question, top_k=req.top_k)
        found = answer_from_results(results, req.question, llm=client)
    except (
        Codepilot.RepositoryDiscoveryError,
        RetrievalOrchestrationError,
        EmbeddingError,
        LLMConfigurationError,
        LLMConnectionError,
        LLMTimeoutError,
        LLMHTTPError,
        LLMResponseError,
        AnswerGenerationError,
        TypeError,
        ValueError,
    ) as exc:
        return {"error": str(exc)}
    except Exception as exc:
        return {"error": f"Unexpected error: {exc}"}

    return {
        "answer": found.answer,
        "confidence": found.confidence,
        "citations": [
            {
                "file_path": c.file_path,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "lines": _read_snippet(req.repo_path, c.file_path, c.start_line, c.end_line),
            }
            for c in found.citations
        ],
        "formatted": ask_repository.format_answer(found),
    }

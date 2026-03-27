"""
ScholarGraph Web Server
========================
啟動：
    python server.py           # http://localhost:7860
    uvicorn server:app --reload

功能：
- 前端輸入論文標題 → Semantic Scholar 搜尋確認 → 動態建圖 → vis.js 視覺化
- 進度透過 Server-Sent Events (SSE) 即時串流，不需重新整理頁面
- 不依賴 WebAI-to-API（純爬圖 + Embedding 模式）
"""

import asyncio
import io
import json
import os
import queue
import sys
import threading
import uuid
from typing import Any, Dict

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

sys.path.insert(0, os.path.dirname(__file__))

app = FastAPI(title="ScholarGraph")

# job_id → {"status", "queue", "graph", "error"}
_jobs: Dict[str, Dict[str, Any]] = {}
_build_lock = threading.Lock()   # 同時只能一個 build job（stdout redirect 需要）


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def index():
    return _FRONTEND_HTML


@app.post("/api/search")
async def api_search(body: dict):
    """以標題搜尋 Semantic Scholar，回傳最多 5 筆候選。"""
    title = (body.get("title") or "").strip()
    if not title:
        return JSONResponse({"error": "title required"}, status_code=400)
    s2_key = (body.get("s2_api_key") or "").strip()

    from scholar_graph import search_paper_by_title, set_s2_api_key
    if s2_key:
        set_s2_api_key(s2_key)

    loop = asyncio.get_event_loop()
    results = await loop.run_in_executor(
        None, lambda: search_paper_by_title(title, limit=5)
    )
    return JSONResponse({"results": results})


@app.post("/api/build")
async def api_build(body: dict):
    """啟動背景建圖工作，回傳 job_id。"""
    paper_id = (body.get("paper_id") or "").strip()
    if not paper_id:
        return JSONResponse({"error": "paper_id required"}, status_code=400)

    job_id = str(uuid.uuid4())
    msg_queue: queue.Queue = queue.Queue()
    _jobs[job_id] = {"status": "running", "queue": msg_queue, "graph": None, "error": None}

    params = {
        "paper_id": paper_id,
        "depth":     max(1, min(3,  int(  body.get("depth",     2)))),
        "citations": max(1, min(20, int(  body.get("citations", 5)))),
        "references":max(1, min(20, int(  body.get("references",5)))),
        "delay":     max(0.5, min(5.0, float(body.get("delay",  1.5)))),
        "s2_api_key":(body.get("s2_api_key") or "").strip(),
        "nv_api_key":(body.get("nv_api_key") or "").strip(),
    }

    t = threading.Thread(target=_run_build, args=(job_id, params), daemon=True)
    t.start()
    return JSONResponse({"job_id": job_id})


@app.get("/api/progress/{job_id}")
async def api_progress(job_id: str):
    """SSE 串流：即時回傳建圖進度訊息。"""
    job = _jobs.get(job_id)
    if not job:
        return JSONResponse({"error": "not found"}, status_code=404)

    async def _stream():
        while True:
            # 清空佇列
            while True:
                try:
                    msg = job["queue"].get_nowait()
                    yield f"data: {json.dumps(msg, ensure_ascii=False)}\n\n"
                except queue.Empty:
                    break

            if job["status"] in ("done", "error"):
                # 最後清空
                while True:
                    try:
                        msg = job["queue"].get_nowait()
                        yield f"data: {json.dumps(msg, ensure_ascii=False)}\n\n"
                    except queue.Empty:
                        break
                yield f"data: {json.dumps({'type':'done','status':job['status']}, ensure_ascii=False)}\n\n"
                break

            await asyncio.sleep(0.25)

    return StreamingResponse(
        _stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/graph/{job_id}")
async def api_graph(job_id: str):
    """建圖完成後回傳圖結構 JSON。"""
    job = _jobs.get(job_id)
    if not job:
        return JSONResponse({"error": "not found"}, status_code=404)
    if job["status"] == "error":
        return JSONResponse({"error": job["error"]}, status_code=500)
    if job["status"] != "done":
        return JSONResponse({"status": "running"}, status_code=202)
    return JSONResponse(job["graph"])


# ─────────────────────────────────────────────────────────────────────────────
# 背景建圖
# ─────────────────────────────────────────────────────────────────────────────

class _QueueLogger:
    """把 print() 輸出導向 Queue，讓 SSE 串流到前端。"""

    def __init__(self, q: queue.Queue):
        self._q = q
        self._buf = ""

    def write(self, s: str) -> int:
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.strip():
                self._q.put({"type": "log", "text": line})
        return len(s)

    def flush(self):
        if self._buf.strip():
            self._q.put({"type": "log", "text": self._buf})
            self._buf = ""

    def isatty(self) -> bool:
        return False

    def readable(self) -> bool:
        return False

    def writable(self) -> bool:
        return True


def _run_build(job_id: str, params: dict) -> None:
    job = _jobs[job_id]
    msg_q = job["queue"]

    # 用 lock 確保同時只有一個 build 在重導 sys.stdout
    with _build_lock:
        old_stdout = sys.stdout
        sys.stdout = _QueueLogger(msg_q)
        root = None
        try:
            from scholar_graph import LiteratureGraph, set_s2_api_key, to_dict
            from similarity import EmbeddingClient

            if params["s2_api_key"]:
                set_s2_api_key(params["s2_api_key"])

            embedding_client = EmbeddingClient(api_key=params["nv_api_key"])

            lg = LiteratureGraph(
                max_depth=params["depth"],
                citations_per_node=params["citations"],
                references_per_node=params["references"],
                request_delay=params["delay"],
                embedding_client=embedding_client,
                abstracts_json="",   # server 模式不寫檔
            )

            root = lg.build_graph(params["paper_id"])

        except Exception as exc:
            sys.stdout = old_stdout
            import traceback
            traceback.print_exc()
            job["status"] = "error"
            job["error"] = str(exc)
            msg_q.put({"type": "error", "text": str(exc)})
            return

        finally:
            sys.stdout = old_stdout

    if not root:
        job["status"] = "error"
        job["error"] = "找不到論文或 API 回應失敗"
        msg_q.put({"type": "error", "text": "找不到論文或 API 回應失敗"})
        return

    from scholar_graph import to_dict
    job["graph"] = to_dict(root)
    job["status"] = "done"
    msg_q.put({"type": "log", "text": "✅ 圖譜建構完成！"})


# ─────────────────────────────────────────────────────────────────────────────
# 前端 HTML（單頁應用）
# ─────────────────────────────────────────────────────────────────────────────

_FRONTEND_HTML = r"""<!DOCTYPE html>
<html lang="zh-TW">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ScholarGraph — 文獻拓撲圖</title>
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#0d1117;color:#c9d1d9;height:100vh;display:flex;flex-direction:column;overflow:hidden}

/* ── Header ── */
#header{background:#161b22;padding:10px 20px;display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #30363d;flex-shrink:0;z-index:10}
#header h1{font-size:14px;color:#58a6ff;letter-spacing:.5px;user-select:none}
#header-right{display:flex;align-items:center;gap:12px}
.stats span{margin-left:8px;background:#21262d;padding:2px 10px;border-radius:12px;border:1px solid #30363d;font-size:12px;color:#8b949e}

/* ── Content wrapper ── */
#content{flex:1;overflow:hidden;display:flex;flex-direction:column}
.screen{flex:1;overflow:auto;display:none}
.screen.active{display:flex}

/* ── Home screen ── */
#screen-home{align-items:center;justify-content:center}
.center-box{width:100%;max-width:680px;padding:32px 24px;display:flex;flex-direction:column;align-items:center;gap:0}
.logo-big{font-size:40px;margin-bottom:10px;line-height:1}
.center-box h2{font-size:18px;color:#e6edf3;margin-bottom:6px}
.subtitle{color:#8b949e;font-size:12px;margin-bottom:22px;text-align:center}
.search-row{display:flex;width:100%;gap:8px;margin-bottom:16px}
.search-row input{flex:1;background:#161b22;border:1px solid #30363d;border-radius:8px;padding:8px 12px;color:#c9d1d9;font-size:13px;outline:none;transition:border-color .15s}
.search-row input:focus{border-color:#58a6ff}
.search-row input::placeholder{color:#484f58}
.btn-primary{background:#238636;border:1px solid #2ea043;border-radius:8px;color:#fff;padding:8px 16px;font-size:13px;cursor:pointer;white-space:nowrap;transition:background .15s}
.btn-primary:hover{background:#2ea043}
.btn-primary:disabled{opacity:.5;cursor:not-allowed}

/* Advanced options */
details.adv{width:100%;background:#161b22;border:1px solid #30363d;border-radius:8px;padding:0}
details.adv summary{padding:8px 14px;cursor:pointer;font-size:12px;color:#8b949e;user-select:none;list-style:none}
details.adv summary::before{content:"▶ ";font-size:10px}
details.adv[open] summary::before{content:"▼ "}
.adv-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;padding:12px 14px 14px}
.adv-grid label,.adv-grid label.full{display:flex;flex-direction:column;gap:4px;font-size:11px;color:#8b949e}
.adv-grid label.full{grid-column:1/-1}
.adv-grid input{background:#0d1117;border:1px solid #30363d;border-radius:6px;padding:5px 9px;color:#c9d1d9;font-size:12px;outline:none;width:100%}
.adv-grid input:focus{border-color:#58a6ff}

/* ── Confirm screen ── */
#screen-confirm{align-items:flex-start;justify-content:center;padding:24px}
.center-box.wide{max-width:720px}
.center-box.wide h3{font-size:16px;color:#e6edf3;margin-bottom:16px;align-self:flex-start}
.result-card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:14px 16px;margin-bottom:10px;cursor:pointer;transition:border-color .15s,background .15s;width:100%}
.result-card:hover{border-color:#58a6ff;background:#1c2128}
.rc-title{font-size:13px;color:#e6edf3;margin-bottom:4px;line-height:1.4}
.rc-meta{font-size:11px;color:#8b949e}

/* ── Build screen ── */
#screen-build{flex-direction:column;overflow:hidden}
#build-header{background:#161b22;border-bottom:1px solid #30363d;padding:12px 20px;display:flex;align-items:center;gap:12px;flex-shrink:0}
#build-status{font-size:13px;color:#c9d1d9;flex:1}
#build-timer{font-size:13px;color:#8b949e;font-variant-numeric:tabular-nums;font-family:monospace}
.spinner{width:16px;height:16px;border:2px solid #30363d;border-top-color:#58a6ff;border-radius:50%;animation:spin .8s linear infinite;flex-shrink:0}
@keyframes spin{to{transform:rotate(360deg)}}
#log-container{flex:1;overflow-y:auto;padding:12px 18px;font-family:'SF Mono','Fira Code',monospace;font-size:11px;line-height:1.65}
.log-line{color:#8b949e;padding:1px 0}
.log-line.info{color:#c9d1d9}
.log-line.done{color:#3fb950}
.log-line.error{color:#f85149}
::-webkit-scrollbar{width:5px}
::-webkit-scrollbar-track{background:#0d1117}
::-webkit-scrollbar-thumb{background:#30363d;border-radius:3px}
::-webkit-scrollbar-thumb:hover{background:#484f58}

/* ── Graph screen ── */
#screen-graph{overflow:hidden;padding:0}
#graph-wrap{display:flex;flex:1;overflow:hidden;height:100%}
#graph-container{flex:1;position:relative;overflow:hidden}
#network{width:100%;height:100%}
#toolbar{position:absolute;top:14px;left:14px;display:flex;gap:6px;z-index:5}
.btn{background:rgba(22,27,34,.92);border:1px solid #30363d;border-radius:6px;color:#c9d1d9;padding:6px 12px;font-size:12px;cursor:pointer;backdrop-filter:blur(4px);transition:background .15s}
.btn:hover{background:rgba(33,38,45,.96);border-color:#484f58}
#legend{position:absolute;bottom:16px;left:16px;background:rgba(22,27,34,.92);border:1px solid #30363d;border-radius:8px;padding:12px 14px;font-size:12px;backdrop-filter:blur(4px);z-index:5}
#legend h4{color:#8b949e;margin-bottom:8px;font-size:10px;text-transform:uppercase;letter-spacing:.8px}
.li{display:flex;align-items:center;margin-bottom:5px}
.dot{width:11px;height:11px;border-radius:50%;margin-right:8px;flex-shrink:0}

/* ── Sidebar ── */
#sidebar{width:390px;background:#161b22;border-left:1px solid #30363d;overflow-y:auto;flex-shrink:0;display:none;flex-direction:column}
#sidebar.open{display:flex}
#sb-head{padding:14px 16px;border-bottom:1px solid #30363d;display:flex;align-items:center;justify-content:space-between;position:sticky;top:0;background:#161b22;z-index:1}
#sb-head h3{font-size:13px;color:#58a6ff}
#close-btn{background:none;border:none;color:#8b949e;cursor:pointer;font-size:18px;line-height:1;padding:0}
#close-btn:hover{color:#c9d1d9}
#sb-body{padding:16px}
.ptitle{font-size:13px;font-weight:600;color:#e6edf3;line-height:1.55;margin-bottom:10px}
.mrow{display:flex;align-items:flex-start;gap:8px;margin-bottom:5px;font-size:11px}
.ml{color:#8b949e;min-width:60px;flex-shrink:0}
.mv{color:#c9d1d9;line-height:1.4}
.badge{display:inline-block;padding:2px 9px;border-radius:12px;font-size:11px;font-weight:500}
.bs{background:#f97316;color:#fff}
.bc{background:#3b82f6;color:#fff}
.br{background:#22c55e;color:#1a1a1a}
.bh{background:#a855f7;color:#fff}
.bi{background:#4b5563;color:#c9d1d9}
hr.d{border:none;border-top:1px solid #30363d;margin:14px 0}
.sum-hd{font-size:12px;color:#58a6ff;margin-bottom:10px}
.si{margin-bottom:14px}
.si .st{font-size:12px;color:#c9d1d9;line-height:1.6;background:#0d1117;border-radius:6px;padding:8px 10px;border:1px solid #21262d;white-space:pre-wrap}
.skip-box{background:#1c1f25;border:1px solid #854d0e;border-radius:6px;padding:8px 10px;font-size:11px;color:#fbbf24;margin-top:8px;line-height:1.5}
.s2link{display:inline-flex;align-items:center;gap:4px;color:#58a6ff;text-decoration:none;font-size:11px;margin-top:8px}
.s2link:hover{text-decoration:underline}
.no-sum{text-align:center;color:#8b949e;font-size:12px;padding:14px 0}
</style>
</head>
<body>

<!-- ── Header ── -->
<div id="header">
  <h1>📚 ScholarGraph</h1>
  <div id="header-right">
    <div class="stats" id="stats" style="display:none">
      <span id="sn">—</span><span id="se">—</span><span id="sr">—</span><span id="ss">—</span><span id="st" style="display:none">—</span>
    </div>
    <button class="btn" id="new-btn" style="display:none" onclick="goHome()">🔍 新查詢</button>
  </div>
</div>

<div id="content">

  <!-- Screen 1: Home / Search -->
  <div id="screen-home" class="screen">
    <div class="center-box">
      <div class="logo-big">📚</div>
      <h2>ScholarGraph</h2>
      <p class="subtitle">輸入論文標題，自動建立文獻拓撲圖</p>
      <div class="search-row">
        <input id="title-input" type="text" placeholder="e.g. Attention is All You Need"
               onkeydown="if(event.key==='Enter')doSearch()">
        <button class="btn-primary" onclick="doSearch()" id="search-btn">搜尋論文</button>
      </div>
      <details class="adv">
        <summary>進階設定</summary>
        <div class="adv-grid">
          <label>爬取深度（1–3）<input id="opt-depth" type="number" value="2" min="1" max="3"></label>
          <label>每節點 Citations 上限<input id="opt-cits" type="number" value="5" min="1" max="20"></label>
          <label>每節點 References 上限<input id="opt-refs" type="number" value="5" min="1" max="20"></label>
          <label>API 請求延遲（秒）<input id="opt-delay" type="number" value="1.5" min="0.5" max="5" step="0.5"></label>
          <label class="full">Semantic Scholar API Key（可選，提升速率限制）<input id="opt-s2key" type="text" placeholder="在 semanticscholar.org 免費申請"></label>
          <label class="full">NVIDIA API Key（可選，使用雲端 NV-Embed 相似度計算）<input id="opt-nvkey" type="text" placeholder="nvapi-...（未填則自動選擇本地 / TF-IDF）"></label>
        </div>
      </details>
    </div>
  </div>

  <!-- Screen 2: Confirm paper selection -->
  <div id="screen-confirm" class="screen" style="align-items:flex-start;justify-content:center;padding:32px 24px">
    <div class="center-box wide" style="align-items:flex-start">
      <h3>選擇論文</h3>
      <div id="results-list" style="width:100%"></div>
      <button class="btn" onclick="goHome()" style="margin-top:8px">← 返回搜尋</button>
    </div>
  </div>

  <!-- Screen 3: Building progress -->
  <div id="screen-build" class="screen" style="flex-direction:column;overflow:hidden">
    <div id="build-header">
      <div class="spinner"></div>
      <span id="build-status">建立圖譜中...</span>
      <span id="build-timer"></span>
    </div>
    <div id="log-container">
      <div id="log-lines"></div>
    </div>
  </div>

  <!-- Screen 4: Graph visualization -->
  <div id="screen-graph" class="screen" style="overflow:hidden;flex-direction:row">
    <div id="graph-container">
      <div id="network"></div>
      <div id="toolbar">
        <button class="btn" onclick="net && net.fit()">⊡ 重置視角</button>
        <button class="btn" id="phys-btn" onclick="togglePhysics()">⏸ 暫停物理</button>
      </div>
      <div id="legend">
        <h4>圖例</h4>
        <div class="li"><div class="dot" style="background:#f97316"></div>種子論文 (Seed)</div>
        <div class="li"><div class="dot" style="background:#3b82f6"></div>引用此論文 (Citations)</div>
        <div class="li"><div class="dot" style="background:#22c55e"></div>參考文獻 (References)</div>
        <div class="li"><div class="dot" style="background:#a855f7"></div>作者其他論文</div>
        <div class="li"><div class="dot" style="background:#4b5563;opacity:.5"></div>不相關 (跳過深爬)</div>
        <div class="li" id="legend-topk" style="display:none">
          <div class="dot" style="background:#1e2a3a;border:1px solid #2d3f55;opacity:.6"></div>相似度低 (非 Top-K)
        </div>
      </div>
    </div>
    <div id="sidebar">
      <div id="sb-head">
        <h3>論文詳情</h3>
        <button id="close-btn" onclick="closeSB()">✕</button>
      </div>
      <div id="sb-body"></div>
    </div>
  </div>

</div><!-- #content -->

<script>
// ═══════════════════════════════════════════════════════════
// State
// ═══════════════════════════════════════════════════════════
let net = null;
let physOn = true;
let timerInterval = null;
let _searchResults = [];   // 暫存搜尋結果，供 selectPaper(index) 使用

// ═══════════════════════════════════════════════════════════
// Screen management
// ═══════════════════════════════════════════════════════════
function showScreen(name) {
  document.querySelectorAll('.screen').forEach(s => {
    s.style.display = s.id === 'screen-' + name ? (s.id === 'screen-graph' ? 'flex' : 'flex') : 'none';
  });
  // Fix: apply flex only to active screen
  const active = document.getElementById('screen-' + name);
  if (active) active.style.display = 'flex';

  document.getElementById('stats').style.display  = name === 'graph' ? '' : 'none';
  document.getElementById('new-btn').style.display = (name === 'graph' || name === 'build') ? '' : 'none';
}

function goHome() {
  clearInterval(timerInterval);
  showScreen('home');
}

// ═══════════════════════════════════════════════════════════
// Screen 1: Search
// ═══════════════════════════════════════════════════════════
async function doSearch() {
  const title = document.getElementById('title-input').value.trim();
  if (!title) {
    document.getElementById('title-input').focus();
    return;
  }

  const btn = document.getElementById('search-btn');
  btn.disabled = true;
  btn.textContent = '搜尋中...';

  try {
    const resp = await fetch('/api/search', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({title, s2_api_key: document.getElementById('opt-s2key').value}),
    });
    const data = await resp.json();

    if (data.error) throw new Error(data.error);
    if (!data.results || data.results.length === 0) {
      alert('找不到相關論文，請試試更精確的標題或英文標題');
      return;
    }
    showConfirm(data.results);
  } catch(e) {
    alert('搜尋失敗：' + e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = '搜尋論文';
  }
}

// ═══════════════════════════════════════════════════════════
// Screen 2: Confirm
// ═══════════════════════════════════════════════════════════
function showConfirm(results) {
  _searchResults = results;
  document.getElementById('results-list').innerHTML = results.map((p, i) => {
    const authors = (p.authors || []).slice(0, 3).map(a => a.name || a).filter(Boolean).join(', ');
    const extraAuth = (p.authors || []).length > 3 ? ' et al.' : '';
    return `
      <div class="result-card" onclick="selectPaper(${i})">
        <div class="rc-title">${esc(p.title || '(無標題)')}</div>
        <div class="rc-meta">${p.year || '????'} &nbsp;·&nbsp; ${esc(authors + extraAuth || '作者不明')}</div>
      </div>
    `;
  }).join('');
  showScreen('confirm');
}

// ═══════════════════════════════════════════════════════════
// Screen 3: Build + SSE progress
// ═══════════════════════════════════════════════════════════
function selectPaper(idx) {
  const p = _searchResults[idx];
  const paperId = p.paperId;
  const title   = p.title || '';
  document.getElementById('build-status').textContent = `建立「${title.substring(0, 50)}${title.length > 50 ? '…' : ''}」的文獻圖...`;
  document.getElementById('build-timer').textContent = '';
  document.getElementById('log-lines').innerHTML = '';
  showScreen('build');

  const params = {
    paper_id:   paperId,
    depth:      parseInt(document.getElementById('opt-depth').value)  || 2,
    citations:  parseInt(document.getElementById('opt-cits').value)   || 5,
    references: parseInt(document.getElementById('opt-refs').value)   || 5,
    delay:      parseFloat(document.getElementById('opt-delay').value) || 1.5,
    s2_api_key: document.getElementById('opt-s2key').value,
    nv_api_key: document.getElementById('opt-nvkey').value,
  };

  fetch('/api/build', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(params),
  })
  .then(r => r.json())
  .then(data => {
    if (data.error) { appendLog('❌ ' + data.error, 'error'); return; }
    startBuildTimer();
    streamProgress(data.job_id);
  })
  .catch(e => appendLog('❌ ' + e.message, 'error'));
}

function startBuildTimer() {
  const t0 = Date.now();
  clearInterval(timerInterval);
  timerInterval = setInterval(() => {
    const s = Math.floor((Date.now() - t0) / 1000);
    const mm = String(Math.floor(s / 60)).padStart(2, '0');
    const ss = String(s % 60).padStart(2, '0');
    document.getElementById('build-timer').textContent = mm + ':' + ss;
  }, 1000);
}

function appendLog(text, cls) {
  const lines = document.getElementById('log-lines');
  const d = document.createElement('div');
  d.className = 'log-line' + (cls ? ' ' + cls : '');
  d.textContent = text;
  lines.appendChild(d);
  // Auto-scroll
  const c = document.getElementById('log-container');
  c.scrollTop = c.scrollHeight;
}

function streamProgress(jobId) {
  const es = new EventSource('/api/progress/' + jobId);
  es.onmessage = e => {
    const msg = JSON.parse(e.data);
    if (msg.type === 'log') {
      const cls = msg.text.startsWith('✅') ? 'done' : msg.text.startsWith('[') ? 'info' : '';
      appendLog(msg.text, cls);
    } else if (msg.type === 'error') {
      appendLog('❌ ' + msg.text, 'error');
    } else if (msg.type === 'done') {
      es.close();
      clearInterval(timerInterval);
      if (msg.status === 'done') {
        document.getElementById('build-status').textContent = '完成！正在渲染圖譜...';
        fetch('/api/graph/' + jobId)
          .then(r => r.json())
          .then(g => renderGraph(g))
          .catch(err => appendLog('❌ 無法載入圖譜：' + err.message, 'error'));
      } else {
        document.getElementById('build-status').textContent = '建圖失敗';
        document.querySelector('.spinner').style.display = 'none';
      }
    }
  };
  es.onerror = () => { es.close(); };
}

// ═══════════════════════════════════════════════════════════
// Screen 4: vis.js graph rendering
// ═══════════════════════════════════════════════════════════
function renderGraph(G) {
  showScreen('graph');

  const nodeMap  = {};
  const visNodes = [];
  const visEdges = [];

  function nodeColor(depth, isRel, relType, inTopK) {
    if (!isRel)          return {background:'#374151',border:'#4b5563',highlight:{background:'#4b5563',border:'#6b7280'}};
    if (inTopK === false)return {background:'#1e2a3a',border:'#2d3f55',highlight:{background:'#2d3f55',border:'#3d5470'}};
    if (relType.includes('Seed'))   return {background:'#f97316',border:'#ea580c',highlight:{background:'#fb923c',border:'#ea580c'}};
    if (relType.includes('Author')) return {background:'#a855f7',border:'#9333ea',highlight:{background:'#c084fc',border:'#9333ea'}};
    if (depth > 0) {
      const b = ['#3b82f6','#2563eb','#1d4ed8'];
      return {background:b[Math.min(depth-1,2)],border:'#1e40af',highlight:{background:'#60a5fa',border:'#1e40af'}};
    }
    if (depth < 0) {
      const g = ['#22c55e','#16a34a','#15803d'];
      return {background:g[Math.min(-depth-1,2)],border:'#14532d',highlight:{background:'#4ade80',border:'#14532d'}};
    }
    return {background:'#64748b',border:'#475569'};
  }

  function nodeSize(cit, relType) {
    if (relType.includes('Seed')) return 42;
    return (relType.includes('Author') ? 16 : 20) + Math.min(Math.log10(cit + 1) * 5, 18);
  }

  function traverse(node, parentId, etype) {
    if (!node || nodeMap[node.paper_id]) return;
    nodeMap[node.paper_id] = node;

    const inTopK = node.in_top_k !== false;
    const color  = nodeColor(node.depth, node.is_relevant, node.relation_type, node.in_top_k);
    const size   = nodeSize(node.citation_count || 0, node.relation_type);
    const label  = (node.title||'Unknown').length > 32 ? (node.title||'Unknown').slice(0,32)+'…' : (node.title||'Unknown');
    const xPos   = node.relation_type.includes('Author') ? 0 : node.depth * 360;
    const simStr = (typeof node.similarity_score === 'number' && node.similarity_score >= 0)
      ? ` | 相似度 ${(node.similarity_score*100).toFixed(1)}%` : '';

    visNodes.push({
      id: node.paper_id, label,
      title: `${node.title}\n${node.year||'????'}  |  ${(node.citation_count||0).toLocaleString()} citations${simStr}`,
      size, color, x: xPos,
      fixed: {x: true},
      opacity: node.is_relevant === false ? 0.38 : (inTopK ? 1 : 0.22),
      font: {size:10, color:'#c9d1d9'},
      _data: node,
    });

    if (parentId) {
      const ec = {citation:'#3b82f6', reference:'#22c55e', horizontal:'#a855f7'}[etype] || '#555';
      visEdges.push({
        from: parentId, to: node.paper_id,
        color: {color:ec, opacity:.55},
        width: etype==='horizontal' ? 1 : 1.5,
        dashes: etype==='horizontal',
        arrows: etype==='citation'   ? {to:{enabled:true,scaleFactor:.45}}
               : etype==='reference' ? {from:{enabled:true,scaleFactor:.45}}
               : {},
      });
    }

    for (const c of (node.citations||[]))        traverse(c, node.paper_id, 'citation');
    for (const r of (node.references||[]))       traverse(r, node.paper_id, 'reference');
    for (const h of (node.horizontal_works||[])) traverse(h, node.paper_id, 'horizontal');
  }

  traverse(G, null, null);

  // Header stats
  document.getElementById('sn').textContent = visNodes.length + ' 節點';
  document.getElementById('se').textContent = visEdges.length + ' 連結';
  const relCnt  = visNodes.filter(n => n._data && n._data.is_relevant !== false).length;
  const skipCnt = visNodes.filter(n => n._data && n._data.is_relevant === false).length;
  const topKCnt = visNodes.filter(n => n._data && n._data.in_top_k !== false && n._data.is_relevant !== false).length;
  const hasTopK = visNodes.some(n => n._data && n._data.in_top_k === false);
  document.getElementById('sr').textContent = relCnt  + ' 相關';
  document.getElementById('ss').textContent = skipCnt + ' 跳過';
  if (hasTopK) {
    document.getElementById('st').textContent = topKCnt + ' Top-K';
    document.getElementById('st').style.display = '';
    document.getElementById('legend-topk').style.display = '';
  } else {
    document.getElementById('st').style.display = 'none';
    document.getElementById('legend-topk').style.display = 'none';
  }

  // Destroy old network if any
  if (net) { net.destroy(); net = null; }

  const container = document.getElementById('network');
  const visData = {
    nodes: new vis.DataSet(visNodes),
    edges: new vis.DataSet(visEdges),
  };
  const options = {
    nodes: {
      shape: 'dot', borderWidth: 2,
      shadow: {enabled:true, color:'rgba(0,0,0,.55)', size:8, x:2, y:2},
      font: {face:'-apple-system,sans-serif', size:10, color:'#c9d1d9'},
    },
    edges: {smooth: {type:'continuous', roundness:.35}},
    physics: {
      enabled: true,
      barnesHut: {gravitationalConstant:-9000, centralGravity:0, springLength:150, springConstant:.05, damping:.12},
      stabilization: {iterations:220},
    },
    interaction: {hover:true, tooltipDelay:200, keyboard:true, zoomView:true, navigationButtons:false},
  };

  net = new vis.Network(container, visData, options);
  physOn = true;

  net.on('stabilizationIterationsDone', () => {
    net.setOptions({physics:{enabled:false}});
    physOn = false;
    document.getElementById('phys-btn').textContent = '▶ 開啟物理';
  });

  net.on('click', params => {
    if (params.nodes.length > 0) {
      const n = visNodes.find(x => x.id === params.nodes[0]);
      if (n) showSB(n._data);
    }
  });
}

function togglePhysics() {
  if (!net) return;
  physOn = !physOn;
  net.setOptions({physics:{enabled:physOn}});
  document.getElementById('phys-btn').textContent = physOn ? '⏸ 暫停物理' : '▶ 開啟物理';
}

// ═══════════════════════════════════════════════════════════
// Sidebar
// ═══════════════════════════════════════════════════════════
function badgeClass(rt) {
  if (rt.includes('Seed'))      return 'bs';
  if (rt.includes('Citation'))  return 'bc';
  if (rt.includes('Reference')) return 'br';
  if (rt.includes('Author'))    return 'bh';
  return 'bi';
}

function esc(s) {
  if (s == null) return '';
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#039;');
}

function showSB(p) {
  const authors = (p.authors||[]).map(a => typeof a==='string'?a:(a.name||'')).filter(Boolean);
  const authStr = authors.slice(0,4).join(', ') + (authors.length>4?' et al.':'');

  let sumHTML = '';
  if (p.is_relevant === false) {
    sumHTML = `<hr class="d">
      <div class="skip-box">⚠️ 此論文被判斷為與種子論文主題相差較遠，已跳過深度爬取。<br><br>
        <strong>原因：</strong>${esc(p.skip_reason||'主題不相關')}</div>`;
    if (p.abstract) sumHTML += `<hr class="d"><div class="sum-hd">📄 原文摘要</div><div class="si"><div class="st">${esc(p.abstract)}</div></div>`;
  } else if (p.abstract_zh) {
    sumHTML = `<hr class="d"><div class="sum-hd">📝 中文摘要</div><div class="si"><div class="st">${esc(p.abstract_zh)}</div></div>`;
    if (p.abstract) sumHTML += `<hr class="d"><div class="sum-hd" style="color:#6e7681;font-size:11px">📄 原文摘要</div><div class="si"><div class="st" style="font-size:11px;color:#6e7681">${esc(p.abstract)}</div></div>`;
  } else if (p.abstract) {
    sumHTML = `<hr class="d"><div class="sum-hd">📄 摘要</div><div class="si"><div class="st">${esc(p.abstract)}</div></div>`;
  } else {
    sumHTML = `<hr class="d"><div class="no-sum">（無摘要資料）</div>`;
  }

  const simPct = (typeof p.similarity_score==='number' && p.similarity_score>=0)
    ? (p.similarity_score*100).toFixed(1)+'%' : '—';
  const simBar = (typeof p.similarity_score==='number' && p.similarity_score>=0)
    ? `<div style="margin-top:3px;height:4px;border-radius:2px;background:#21262d;overflow:hidden">
         <div style="height:100%;width:${(p.similarity_score*100).toFixed(1)}%;background:${p.similarity_score>0.3?'#58a6ff':p.similarity_score>0.1?'#f59e0b':'#6b7280'};transition:width .3s"></div>
       </div>` : '';
  const topKTag = p.in_top_k===false ? '<span style="color:#f59e0b;font-size:11px;margin-left:6px">（非 Top-K）</span>' : '';

  document.getElementById('sb-body').innerHTML = `
    <div class="ptitle">${esc(p.title||'Unknown')}</div>
    <div class="mrow"><span class="badge ${badgeClass(p.relation_type)}">${esc(p.relation_type)}</span></div>
    <div class="mrow"><span class="ml">年份</span><span class="mv">${p.year||'不明'}</span></div>
    <div class="mrow"><span class="ml">作者</span><span class="mv">${esc(authStr||'不明')}</span></div>
    <div class="mrow"><span class="ml">被引次數</span><span class="mv">${(p.citation_count||0).toLocaleString()}</span></div>
    <div class="mrow"><span class="ml">摘要相似度</span><span class="mv">${simPct}${topKTag}</span></div>
    ${simBar}
    <a href="https://www.semanticscholar.org/paper/${esc(p.paper_id)}" target="_blank" class="s2link">🔗 開啟 Semantic Scholar</a>
    ${sumHTML}
  `;
  document.getElementById('sidebar').classList.add('open');
}

function closeSB() {
  document.getElementById('sidebar').classList.remove('open');
}

// ── Init ──
showScreen('home');
document.getElementById('title-input').focus();
</script>
</body>
</html>
"""


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    print("ScholarGraph 伺服器啟動中...")
    print("開啟瀏覽器：http://localhost:7860")
    uvicorn.run(app, host="0.0.0.0", port=7860, reload=False)

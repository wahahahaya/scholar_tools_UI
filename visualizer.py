"""
互動式 HTML 視覺化模組。
使用 vis.js Network（CDN 載入）產生可互動的文獻拓撲圖。
"""

import json
from typing import Dict

from scholar_graph import PaperNode, to_dict

_HTML_TEMPLATE = r"""<!DOCTYPE html>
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
#header h1{font-size:16px;color:#58a6ff;letter-spacing:.5px}
.stats span{margin-left:10px;background:#21262d;padding:2px 10px;border-radius:12px;border:1px solid #30363d;font-size:12px;color:#8b949e}

/* ── Main layout ── */
#main{display:flex;flex:1;overflow:hidden}
#graph-container{flex:1;position:relative;overflow:hidden}
#network{width:100%;height:100%}

/* ── Toolbar ── */
#toolbar{position:absolute;top:14px;left:14px;display:flex;gap:6px;z-index:5}
.btn{background:rgba(22,27,34,.92);border:1px solid #30363d;border-radius:6px;color:#c9d1d9;padding:6px 12px;font-size:12px;cursor:pointer;backdrop-filter:blur(4px);transition:background .15s}
.btn:hover{background:rgba(33,38,45,.96);border-color:#484f58}

/* ── Legend ── */
#legend{position:absolute;bottom:16px;left:16px;background:rgba(22,27,34,.92);border:1px solid #30363d;border-radius:8px;padding:12px 14px;font-size:12px;backdrop-filter:blur(4px);z-index:5}
#legend h4{color:#8b949e;margin-bottom:8px;font-size:10px;text-transform:uppercase;letter-spacing:.8px}
.li{display:flex;align-items:center;margin-bottom:5px}
.dot{width:11px;height:11px;border-radius:50%;margin-right:8px;flex-shrink:0}

/* ── Sidebar ── */
#sidebar{width:390px;background:#161b22;border-left:1px solid #30363d;overflow-y:auto;flex-shrink:0;display:none;flex-direction:column}
#sidebar.open{display:flex}
#sb-head{padding:14px 16px;border-bottom:1px solid #30363d;display:flex;align-items:center;justify-content:space-between;position:sticky;top:0;background:#161b22;z-index:1}
#sb-head h3{font-size:14px;color:#58a6ff}
#close-btn{background:none;border:none;color:#8b949e;cursor:pointer;font-size:18px;line-height:1;padding:0}
#close-btn:hover{color:#c9d1d9}
#sb-body{padding:16px}

.ptitle{font-size:14px;font-weight:600;color:#e6edf3;line-height:1.55;margin-bottom:12px}
.mrow{display:flex;align-items:flex-start;gap:8px;margin-bottom:6px;font-size:12px}
.ml{color:#8b949e;min-width:60px;flex-shrink:0}
.mv{color:#c9d1d9;line-height:1.4}
.badge{display:inline-block;padding:2px 9px;border-radius:12px;font-size:11px;font-weight:500}
.bs{background:#f97316;color:#fff}
.bc{background:#3b82f6;color:#fff}
.br{background:#22c55e;color:#1a1a1a}
.bh{background:#a855f7;color:#fff}
.bi{background:#4b5563;color:#c9d1d9}
hr.d{border:none;border-top:1px solid #30363d;margin:14px 0}
.sum-hd{font-size:13px;color:#58a6ff;margin-bottom:12px}
.si{margin-bottom:14px}
.si .sl{font-size:10px;color:#8b949e;text-transform:uppercase;letter-spacing:.6px;margin-bottom:4px}
.si .st{font-size:13px;color:#c9d1d9;line-height:1.6;background:#0d1117;border-radius:6px;padding:8px 10px;border:1px solid #21262d;white-space:pre-wrap}
.skip-box{background:#1c1f25;border:1px solid #854d0e;border-radius:6px;padding:10px 12px;font-size:12px;color:#fbbf24;margin-top:8px;line-height:1.5}
.s2link{display:inline-flex;align-items:center;gap:4px;color:#58a6ff;text-decoration:none;font-size:12px;margin-top:10px}
.s2link:hover{text-decoration:underline}
.no-sum{text-align:center;color:#8b949e;font-size:13px;padding:16px 0}

/* Scrollbar */
::-webkit-scrollbar{width:5px}
::-webkit-scrollbar-track{background:#0d1117}
::-webkit-scrollbar-thumb{background:#30363d;border-radius:3px}
::-webkit-scrollbar-thumb:hover{background:#484f58}
</style>
</head>
<body>

<div id="header">
  <h1>📚 ScholarGraph</h1>
  <div class="stats">
    <span id="sn">— 節點</span>
    <span id="se">— 連結</span>
    <span id="sr">— 相關</span>
    <span id="ss">— 跳過</span>
    <span id="st" style="display:none">— Top-K</span>
  </div>
</div>

<div id="main">
  <div id="graph-container">
    <div id="network"></div>
    <div id="toolbar">
      <button class="btn" onclick="net.fit()">⊡ 重置視角</button>
      <button class="btn" id="phys-btn" onclick="togglePhysics()">⏸ 暫停物理</button>
    </div>
    <div id="legend">
      <h4>圖例</h4>
      <div class="li"><div class="dot" style="background:#f97316"></div>種子論文 (Seed)</div>
      <div class="li"><div class="dot" style="background:#3b82f6"></div>引用此論文 (Citations)</div>
      <div class="li"><div class="dot" style="background:#22c55e"></div>參考文獻 (References)</div>
      <div class="li"><div class="dot" style="background:#a855f7"></div>作者其他論文</div>
      <div class="li"><div class="dot" style="background:#4b5563;opacity:.5"></div>不相關 (跳過深爬)</div>
      <div class="li" id="legend-topk" style="display:none"><div class="dot" style="background:#1e2a3a;border:1px solid #2d3f55;opacity:.6"></div>相似度低 (非 Top-K)</div>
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

<script>
const G = __GRAPH_JSON__;

// ── 遞迴遍歷圖，收集節點與邊 ──────────────────────────────────────────
const nodeMap = {};
const visNodes = [];
const visEdges = [];

function nodeColor(depth, isRel, relType, inTopK) {
  if (!isRel) return {background:'#374151',border:'#4b5563',highlight:{background:'#4b5563',border:'#6b7280'}};
  if (inTopK === false) return {background:'#1e2a3a',border:'#2d3f55',highlight:{background:'#2d3f55',border:'#3d5470'}};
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
  const base = relType.includes('Author') ? 16 : 20;
  return base + Math.min(Math.log10(cit + 1) * 5, 18);
}

function traverse(node, parentId, etype) {
  if (!node || nodeMap[node.paper_id]) return;
  nodeMap[node.paper_id] = node;

  const inTopK = node.in_top_k !== false;
  const color = nodeColor(node.depth, node.is_relevant, node.relation_type, node.in_top_k);
  const size  = nodeSize(node.citation_count || 0, node.relation_type);
  const label = (node.title||'Unknown').length > 32
    ? (node.title||'Unknown').substring(0,32)+'…'
    : (node.title||'Unknown');

  // References 在左、Citations 在右；作者論文置中
  const xPos = node.relation_type.includes('Author') ? 0 : node.depth * 360;
  const simScore = typeof node.similarity_score === 'number' && node.similarity_score >= 0
    ? ` | 相似度 ${(node.similarity_score * 100).toFixed(1)}%` : '';
  visNodes.push({
    id: node.paper_id,
    label,
    title: `${node.title}\n${node.year||'????'}  |  ${(node.citation_count||0).toLocaleString()} citations${simScore}`,
    size,
    color,
    x: xPos,
    fixed: {x: true},
    opacity: node.is_relevant === false ? 0.38 : (inTopK ? 1 : 0.22),
    font: {size:11, color: inTopK ? '#c9d1d9' : '#4a5568'},
    _data: node,
  });

  if (parentId) {
    const ec = {citation:'#3b82f6', reference:'#22c55e', horizontal:'#a855f7'}[etype]||'#555';
    visEdges.push({
      from: parentId,
      to: node.paper_id,
      color: {color:ec, opacity:.55},
      width: etype==='horizontal' ? 1 : 1.5,
      dashes: etype==='horizontal',
      arrows: etype==='citation'  ? {to:{enabled:true,scaleFactor:.45}}
             : etype==='reference'? {from:{enabled:true,scaleFactor:.45}}
             : {},
    });
  }

  for (const c of (node.citations||[]))         traverse(c, node.paper_id, 'citation');
  for (const r of (node.references||[]))        traverse(r, node.paper_id, 'reference');
  for (const h of (node.horizontal_works||[])) traverse(h, node.paper_id, 'horizontal');
}

traverse(G, null, null);

// 更新 header 統計
document.getElementById('sn').textContent = visNodes.length + ' 節點';
document.getElementById('se').textContent = visEdges.length + ' 連結';
const relCnt   = visNodes.filter(n => n._data && n._data.is_relevant !== false).length;
const skipCnt  = visNodes.filter(n => n._data && n._data.is_relevant === false).length;
const topKCnt  = visNodes.filter(n => n._data && n._data.in_top_k !== false && n._data.is_relevant !== false).length;
const hasTopK  = visNodes.some(n => n._data && n._data.in_top_k === false);
document.getElementById('sr').textContent = relCnt  + ' 相關';
document.getElementById('ss').textContent = skipCnt + ' 跳過';
if (hasTopK) {
  document.getElementById('st').textContent = topKCnt + ' Top-K';
  document.getElementById('st').style.display = '';
  document.getElementById('legend-topk').style.display = '';
} else {
  document.getElementById('st').style.display = 'none';
}

// ── vis.js 初始化 ─────────────────────────────────────────────────────
const container = document.getElementById('network');
const data = {
  nodes: new vis.DataSet(visNodes),
  edges: new vis.DataSet(visEdges),
};
const options = {
  nodes: {
    shape: 'dot',
    borderWidth: 2,
    shadow: {enabled:true, color:'rgba(0,0,0,.55)', size:8, x:2, y:2},
    font: {face:'-apple-system,sans-serif', size:11, color:'#c9d1d9'},
  },
  edges: {
    smooth: {type:'continuous', roundness:.35},
  },
  physics: {
    enabled: true,
    barnesHut: {
      gravitationalConstant: -9000,
      centralGravity: 0,
      springLength: 150,
      springConstant: .05,
      damping: .12,
    },
    stabilization: {iterations:220},
  },
  interaction: {
    hover: true,
    tooltipDelay: 200,
    keyboard: true,
    zoomView: true,
    navigationButtons: false,
  },
};

const net = new vis.Network(container, data, options);
let physOn = true;

net.on('stabilizationIterationsDone', () => {
  net.setOptions({physics:{enabled:false}});
  physOn = false;
  document.getElementById('phys-btn').textContent = '▶ 開啟物理';
});

function togglePhysics() {
  physOn = !physOn;
  net.setOptions({physics:{enabled:physOn}});
  document.getElementById('phys-btn').textContent = physOn ? '⏸ 暫停物理' : '▶ 開啟物理';
}

// ── 點擊事件 → 側邊欄 ────────────────────────────────────────────────
net.on('click', params => {
  if (params.nodes.length > 0) {
    const n = visNodes.find(x => x.id === params.nodes[0]);
    if (n) showSB(n._data);
  }
});

function badgeClass(rt) {
  if (rt.includes('Seed'))   return 'bs';
  if (rt.includes('Citation')) return 'bc';
  if (rt.includes('Reference')) return 'br';
  if (rt.includes('Author')) return 'bh';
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
    sumHTML = `
      <hr class="d">
      <div class="skip-box">
        ⚠️ 此論文被判斷為與種子論文主題相差較遠，已跳過深度爬取。<br><br>
        <strong>原因：</strong>${esc(p.skip_reason || '主題不相關')}
      </div>`;
    if (p.abstract) {
      sumHTML += `<hr class="d"><div class="sum-hd">📄 原文摘要</div><div class="si"><div class="st">${esc(p.abstract)}</div></div>`;
    }
  } else if (p.abstract_zh) {
    sumHTML = `
      <hr class="d">
      <div class="sum-hd">📝 中文摘要</div>
      <div class="si"><div class="st">${esc(p.abstract_zh)}</div></div>
    `;
    if (p.abstract) {
      sumHTML += `<hr class="d"><div class="sum-hd" style="color:#6e7681;font-size:11px">📄 原文摘要</div><div class="si"><div class="st" style="font-size:11px;color:#6e7681">${esc(p.abstract)}</div></div>`;
    }
  } else if (p.abstract) {
    sumHTML = `
      <hr class="d">
      <div class="sum-hd">📄 摘要</div>
      <div class="si"><div class="st">${esc(p.abstract)}</div></div>
    `;
  } else {
    sumHTML = `<hr class="d"><div class="no-sum">（無摘要資料）</div>`;
  }

  const simPct = (typeof p.similarity_score === 'number' && p.similarity_score >= 0)
    ? (p.similarity_score * 100).toFixed(1) + '%' : '—';
  const simBar = (typeof p.similarity_score === 'number' && p.similarity_score >= 0)
    ? `<div style="margin-top:3px;height:4px;border-radius:2px;background:#21262d;overflow:hidden"><div style="height:100%;width:${(p.similarity_score*100).toFixed(1)}%;background:${p.similarity_score>0.3?'#58a6ff':p.similarity_score>0.1?'#f59e0b':'#6b7280'};transition:width .3s"></div></div>` : '';
  const topKTag = p.in_top_k === false ? '<span style="color:#f59e0b;font-size:11px;margin-left:6px">（非 Top-K）</span>' : '';

  document.getElementById('sb-body').innerHTML = `
    <div class="ptitle">${esc(p.title||'Unknown')}</div>
    <div class="mrow"><span class="badge ${badgeClass(p.relation_type)}">${esc(p.relation_type)}</span></div>
    <div class="mrow"><span class="ml">年份</span><span class="mv">${p.year||'不明'}</span></div>
    <div class="mrow"><span class="ml">作者</span><span class="mv">${esc(authStr||'不明')}</span></div>
    <div class="mrow"><span class="ml">被引次數</span><span class="mv">${(p.citation_count||0).toLocaleString()}</span></div>
    <div class="mrow"><span class="ml">摘要相似度</span><span class="mv">${simPct}${topKTag}</span></div>
    ${simBar}
    <a href="https://www.semanticscholar.org/paper/${p.paper_id}" target="_blank" class="s2link">🔗 開啟 Semantic Scholar</a>
    ${sumHTML}
  `;

  document.getElementById('sidebar').classList.add('open');
}

function closeSB() {
  document.getElementById('sidebar').classList.remove('open');
}
</script>
</body>
</html>
"""


def build_html(root_node: PaperNode, output_path: str) -> None:
    """
    將文獻圖序列化為互動式 HTML 並存檔。

    Parameters
    ----------
    root_node   : LiteratureGraph.build_graph() 回傳的根節點
    output_path : 輸出 HTML 路徑（如 graph.html）
    """
    graph_dict = to_dict(root_node)
    graph_json = json.dumps(graph_dict, ensure_ascii=False)

    html = _HTML_TEMPLATE.replace("__GRAPH_JSON__", graph_json)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"[視覺化] HTML → {output_path}")

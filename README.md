# ScholarGraph

> 以 Semantic Scholar API 為資料來源，結合**嵌入式相似度算法**自動建立**二維文獻拓撲圖**的 Python 工具。
> 輸入一篇論文 PDF 或 Paper ID，自動爬取引用關係、以語意相似度篩選相關論文，並輸出可互動的 HTML 拓撲圖；同時提供互動式前端網頁供即時操作。

---

## 概念架構

ScholarGraph 以「種子論文（Seed Paper）」為原點，向兩個維度同步擴張：

```
                    Citation (hop +2)
                    Citation (hop +1)
Author Work ══════ [SEED PAPER] ══════ Author Work
                    Reference (hop -1)
                    Reference (hop -2)
```

| 軸向 | 方向 | 說明 |
|------|------|------|
| **垂直軸（傳承）** | `depth > 0` | 引用此論文的後續研究 (Citations) |
| **垂直軸（傳承）** | `depth < 0` | 此論文所引用的參考文獻 (References) |
| **水平軸（團隊）** | `depth = 0` | 第一作者與通訊作者的近期其他論文 |

---

## 專案結構

```
paper_graph/
├── main.py               # CLI 入口
├── scholar_graph.py      # 核心模組：資料抓取、圖建構、輸出工具
├── similarity.py         # 嵌入式相似度模組（NV-Embed / TF-IDF）
├── pdf_parser.py         # PDF 文字擷取與標題抽取
├── visualizer.py         # 互動式 HTML 視覺化（vis.js Network）
├── translator.py         # 摘要翻譯（中文化，Google Translate）
├── server.py             # FastAPI 前端伺服器（SSE 即時進度推送）
└── requirements.txt      # Python 相依套件
```

---

## 安裝與環境

### 1. 虛擬環境

本專案使用位於以下路徑的虛擬環境：

```bash
/home/arlenchen/venv/scholargraph/
```

啟動虛擬環境：

```bash
source /home/arlenchen/venv/scholargraph/bin/activate
```

安裝相依套件：

```bash
pip install -r requirements.txt
```

### 2. 環境變數（選用）

| 環境變數 | 說明 |
|---------|------|
| `S2_API_KEY` | Semantic Scholar API Key（提高爬取速率至 100 req/s） |
| `NV_API_KEY` | NVIDIA API Key（使用雲端 NV-Embed 計算相似度） |

無上述 Key 時，程式仍可正常運行：S2 使用匿名限速，相似度自動降回本地模型或 TF-IDF。

---

## 快速開始

### 方式一：直接指定 Semantic Scholar Paper ID（最簡單）

```bash
python main.py --seed-id 204e3073870fae3d05bcbc2f6a8e263d9b72e776
```

> 如何找到 Paper ID：前往 [semanticscholar.org](https://www.semanticscholar.org)，搜尋論文後，URL 末段的 40 位十六進制字串即為 Paper ID。

### 方式二：輸入論文 PDF

```bash
python main.py --pdf your_paper.pdf
```

程式會：
1. 從 PDF 抽取標題（字體大小分析 → metadata → 啟發式規則）
2. 在 Semantic Scholar 搜尋對應論文
3. 讓你從候選結果中選擇正確的論文
4. 爬取文獻拓撲圖並生成 HTML

### 方式三：完整參數範例

```bash
python main.py \
  --pdf paper.pdf \
  --depth 2 \
  --citations 5 \
  --references 5 \
  --nv-api-key $NV_API_KEY \
  --s2-api-key $S2_API_KEY \
  --output my_graph.html \
  --json my_graph.json
```

### 方式四：互動式前端網頁

```bash
python server.py
```

開啟瀏覽器前往 `http://localhost:7860`，透過網頁表單填入論文標題與爬取參數，即時觀看進度並預覽結果。

---

## CLI 參數說明

### 種子論文來源（二擇一）

| 參數 | 說明 |
|------|------|
| `--pdf PATH` | 輸入論文 PDF 路徑 |
| `--seed-id ID` | Semantic Scholar Paper ID（40 位 hex） |
| `--title TITLE` | 手動指定標題，覆蓋自動抽取（用於搜尋 S2） |

### 相似度設定

| 參數 | 預設 | 說明 |
|------|------|------|
| `--nv-api-key KEY` | `$NV_API_KEY` 環境變數 | NVIDIA 雲端嵌入 API Key |
| `--embed-model MODEL` | `nvidia/nv-embed-v1` | 自訂嵌入模型名稱 |
| `--no-embed` | — | 停用相似度篩選，改用前 N 篇 |

### 爬取參數

| 參數 | 預設 | 說明 |
|------|------|------|
| `--depth N` | `2` | 最大爬取深度（Citations 與 References 各 N hop） |
| `--citations N` | `5` | 每節點最多爬取幾篇 Citations |
| `--references N` | `5` | 每節點最多爬取幾篇 References |
| `--author-works N` | `3` | 水平擴張每位作者最多取幾篇近期論文 |
| `--delay SEC` | `1.5` | Semantic Scholar API 請求間隔秒數 |
| `--s2-api-key KEY` | `$S2_API_KEY` 環境變數 | S2 API Key（大幅提高速率限制） |

### 輸出

| 參數 | 預設 | 說明 |
|------|------|------|
| `--output PATH` | `graph.html` | 輸出 HTML 路徑 |
| `--json PATH` | — | 同時儲存圖結構 JSON |
| `--abstracts-json PATH` | `abstracts.json` | 候選論文 + 相似度分數 JSON |

---

## 相似度算法

ScholarGraph 使用**嵌入式余弦相似度（Embedding Cosine Similarity）**，自動選出與種子論文最相關的候選論文，取代人工逐篇篩選。

### 算法流程

```
種子論文摘要 → Embedding → seed_emb (1, D)
候選論文摘要 → Embedding → cand_embs (N, D)

similarity_score = cand_embs · seed_emb  ← dot product（因向量已 L2 正規化，等同余弦相似度）

排序後取 Top-K → 選入圖；其餘標記 in_top_k=False（半透明顯示）
```

### 後端選擇策略（自動偵測）

| 優先順序 | 後端 | 條件 | 說明 |
|---------|------|------|------|
| 1 | **NVIDIA 雲端 API** | 提供 `--nv-api-key` | NV-Embed-v1，最高品質 |
| 2 | **本地 transformers** | 已安裝 torch + transformers | NV-Embed-v2，本機 CPU 推論 |
| 3 | **TF-IDF 退化模式** | 以上皆無 | scikit-learn，速度快但準確度較低 |

> 使用 `--no-embed` 可完全跳過相似度計算，改為直接取每節點前 N 篇結果。

### 相似度分數說明

每篇候選論文都會記錄 `similarity_score ∈ [0, 1]`（TF-IDF 為相對值，不具跨批次可比性）。
分數會：
- 顯示於節點詳情側欄（含進度條）
- 匯出至 `abstracts.json` 供後續分析

---

## 爬取流程

```
輸入（PDF 或 Paper ID）
        │
        ▼
[1] 取得種子論文
    • 呼叫 Semantic Scholar /paper/{id}
    • 計算種子嵌入向量（seed_emb）
        │
        ▼
[2] 水平擴張（seed only）
    • 第一作者近期論文
    • 通訊作者近期論文
        │
        ▼
[3] 垂直擴張（遞迴，直到 max_depth）
    ┌───────────────────────────────┐
    │ 蒐集所有 Citations + References│
    │ （來自 API inline 資料）        │
    └───────────┬───────────────────┘
                │
                ▼
    ┌───────────────────────────────┐
    │ 計算所有候選論文的嵌入向量     │
    │ similarity = dot(cand, seed)  │
    └───────────┬───────────────────┘
                │
                ▼
    ┌───────────────────────────────┐
    │ 取 Top-K 高相似度論文         │
    │ 其餘標記 in_top_k=False       │
    └───────────┬───────────────────┘
                │
                ▼
    ┌───────────────────────────────┐
    │ 對 Top-K 遞迴爬取              │
    │ 直到 depth 上限               │
    └───────────────────────────────┘
        │
        ▼
[4] 輸出
    • graph.html（互動 HTML）
    • graph.json（選用）
    • abstracts.json（候選論文 + 相似度）
```

---

## 互動式前端網頁（server.py）

```bash
python server.py  # 預設 http://localhost:7860
```

### 功能

| 功能 | 說明 |
|------|------|
| **論文搜尋** | 輸入標題，即時從 Semantic Scholar 搜尋候選結果 |
| **參數設定** | 網頁表單設定 depth、citations、references 等爬取參數 |
| **即時進度** | 透過 Server-Sent Events（SSE）串流顯示爬取進度訊息 |
| **結果預覽** | 完成後直接在頁面內嵌預覽互動圖 |

### API Endpoints

| 方法 | 路徑 | 說明 |
|------|------|------|
| `GET` | `/` | 前端 HTML 頁面 |
| `POST` | `/api/search` | 依標題搜尋 Semantic Scholar |
| `POST` | `/api/build` | 啟動背景爬圖任務，回傳 job_id |
| `GET` | `/api/progress/{job_id}` | SSE 串流回傳即時進度訊息 |

---

## 互動式 HTML 圖（vis.js）

輸出的 `graph.html` 可直接用瀏覽器開啟，支援：

| 功能 | 說明 |
|------|------|
| **拖曳** | 移動節點位置 |
| **縮放** | 滾輪縮放圖形 |
| **點擊節點** | 右側顯示論文詳情、相似度分數、中英文摘要、S2 連結 |
| **重置視角** | 按鈕：`⊡ 重置視角` |
| **物理模擬** | 按鈕：`⏸/▶ 暫停/開啟物理`（穩定後自動停止） |

### 節點顏色說明

| 顏色 | 代表 |
|------|------|
| 🟠 橘色 | 種子論文（Seed Paper） |
| 🔵 藍色（深淺）| Citations（引用種子論文的後續研究）|
| 🟢 綠色（深淺）| References（種子論文的參考文獻）|
| 🟣 紫色 | 作者其他近期論文（水平擴張）|
| 🔷 深藍（半透明）| 相似度偏低，未進入 Top-K（仍顯示但不深爬）|

節點大小與被引用次數（Citation Count）成比例。

---

## 架構細節

### `scholar_graph.py` — 核心模組

- **`PaperNode`** dataclass：儲存論文資訊、相似度分數、Top-K 標記
- **`LiteratureGraph.build_graph()`**：遞迴爬取，維護已訪問集合避免重複
- **`_expand_horizontal()`**：針對種子節點，爬取第一作者與通訊作者的近期論文
- **`_select_by_similarity()`**：呼叫 EmbeddingClient 對候選論文排名，取 Top-K
- **`_flush_scores_to_store()`**：將所有候選論文的相似度分數回填至 abstract store
- **`to_dict()` / `save_json()`**：序列化輸出

### `similarity.py` — 相似度模組

- **`EmbeddingClient`**：自動偵測後端（NVIDIA API → 本地 transformers → TF-IDF）
- **`encode(texts)`**：回傳 L2 正規化嵌入矩陣 (N, D)
- **`rank_candidates(seed_text, candidates, top_k)`**：主要介面，回傳依分數排序的 `(paper_id, score)` 清單，並快取種子嵌入向量

### `pdf_parser.py` — PDF 解析

- 優先使用 PyMuPDF (`fitz`)，失敗時使用 pdfplumber
- 標題抽取優先順序：PDF metadata → 字體大小分析 → 啟發式規則（Abstract 前最後長句）
- 回傳 `(full_text, first_page_text)` tuple

### `translator.py` — 摘要翻譯

- 使用 deep-translator 呼叫 Google Translate
- 自動截斷至 4500 字元（Google 上限 5000）
- 翻譯結果嵌入節點詳情側欄（繁體中文）

### `visualizer.py` — 視覺化

- 將圖資料內嵌為 JSON 至獨立 HTML 檔案
- 使用 vis.js Network（CDN 載入，無需安裝）
- 深色主題（`#0d1117`，GitHub 風格）
- 側欄展示相似度進度條與中英文摘要

---

## 注意事項

- **Semantic Scholar API Rate Limit**：無 API Key 時約 100 req/5min。若遇限流，建議調大 `--delay` 或申請並設定 `S2_API_KEY`。
- **爬取規模**：`--depth 2` 搭配 `--citations 5 --references 5` 最多可產生約 30–60 個節點，視論文而定。建議先以 `--depth 1` 測試。
- **嵌入模型首次使用**：本地 NV-Embed-v2 初次載入需下載模型（約 1–2GB），請確保磁碟空間充足。使用 NVIDIA 雲端 API 或 `--no-embed` 可跳過下載。
- **abstracts.json**：每次執行後自動產生，記錄所有候選論文與相似度分數，可用於後續人工審閱或調整 Top-K 策略。

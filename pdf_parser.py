"""
PDF 文字擷取與標題抽取模組。
優先使用 PyMuPDF，失敗時嘗試 pdfplumber。

標題抽取優先順序：
  1. --title 手動覆蓋（在 main.py 處理）
  2. PDF metadata（doc.metadata['title']）
  3. PyMuPDF 字體大小分析（第一頁最大字）
  4. Gemini LLM 抽取（若有 webai-url）
  5. 文字啟發式規則（最後備援）
"""

import re
from pathlib import Path
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# 全文擷取
# ---------------------------------------------------------------------------

def extract_text_from_pdf(pdf_path: str) -> Tuple[str, str]:
    """
    從 PDF 擷取純文字與第一頁文字。
    回傳 (full_text, first_page_text)。
    若無法擷取則拋出 RuntimeError。
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"找不到 PDF 檔案: {pdf_path}")

    result = _try_pymupdf_full(str(path))
    if result:
        full_text, first_page = result
    else:
        full_text = _try_pdfplumber(str(path)) or ""
        first_page = full_text[:3000]

    if not full_text or len(full_text.strip()) < 50:
        raise RuntimeError(
            "無法從 PDF 擷取文字。請確認已安裝 PyMuPDF：\n"
            "  pip install PyMuPDF"
        )

    return _clean_text(full_text), _clean_text(first_page)


# ---------------------------------------------------------------------------
# 標題抽取（依優先順序嘗試）
# ---------------------------------------------------------------------------

def extract_title(
    pdf_path: str,
    first_page_text: str = "",
    llm_client=None,
) -> str:
    """
    依優先順序嘗試抽取論文標題：
      1. Gemini LLM（若有 llm_client，最準確）
      2. PDF metadata（若未截斷）
      3. PyMuPDF 字體大小分析
      4. 文字啟發式規則（備援）

    Parameters
    ----------
    pdf_path        : PDF 檔案路徑
    first_page_text : 第一頁純文字（已清理）
    llm_client      : GeminiClient 實例（可為 None）
    """
    # 1. Gemini LLM（最優先，最準確）
    if llm_client and first_page_text:
        title = _title_from_llm(llm_client, first_page_text)
        if _is_valid_title(title):
            print(f"[標題] 來源：Gemini → {title[:60]}")
            return title

    # 2. PDF metadata + 字體分析交叉驗證
    meta_title = _title_from_metadata(pdf_path)
    font_title = _title_from_font_size(pdf_path)

    # 若 metadata 標題看起來完整（以完整詞結尾），直接使用
    if _is_valid_title(meta_title) and not _looks_truncated(meta_title):
        print(f"[標題] 來源：PDF metadata → {meta_title[:60]}")
        return meta_title

    # 若字體分析結果比 metadata 更長更完整，優先用字體分析
    if _is_valid_title(font_title):
        # 若 metadata 有值但疑似截斷，印出提示
        if meta_title and _looks_truncated(meta_title):
            print(f"  [提示] metadata 標題疑似截斷：{meta_title[:60]}")
        print(f"[標題] 來源：字體分析 → {font_title[:60]}")
        return font_title

    # 字體分析沒結果，回頭用 metadata（即使截斷也比沒有好）
    if _is_valid_title(meta_title):
        print(f"[標題] 來源：PDF metadata（疑似截斷）→ {meta_title[:60]}")
        return meta_title

    # 4. 啟發式備援
    title = _title_heuristic(first_page_text)
    if _is_valid_title(title):
        print(f"[標題] 來源：啟發式規則 → {title[:60]}")
        return title

    print("[標題] 無法自動抽取，請用 --title 手動指定")
    return ""


# ---------------------------------------------------------------------------
# 各方法實作
# ---------------------------------------------------------------------------

def _title_from_metadata(pdf_path: str) -> str:
    """從 PDF 內嵌 metadata 讀取標題。"""
    try:
        import fitz
        doc = fitz.open(pdf_path)
        title = (doc.metadata or {}).get("title", "").strip()
        doc.close()
        # 過濾掉明顯是檔案名稱或預設值的內容
        if title and title.lower() not in ("untitled", "unknown", pdf_path):
            return title
    except Exception:
        pass
    return ""


def _title_from_font_size(pdf_path: str) -> str:
    """
    用 PyMuPDF 分析第一頁各文字塊的字體大小。
    標題通常是最大字體，且出現在頁面上半部。
    """
    try:
        import fitz
        doc = fitz.open(pdf_path)
        page = doc[0]
        page_height = page.rect.height

        # 取得所有文字塊 (block) 的詳細資訊
        blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)["blocks"]
        doc.close()

        candidates = []
        for block in blocks:
            if block.get("type") != 0:  # 0=text
                continue
            # 只考慮頁面上半部 60% 的文字
            if block["bbox"][1] > page_height * 0.6:
                continue

            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = span.get("text", "").strip()
                    size = span.get("size", 0)
                    if text and size > 0:
                        candidates.append((size, text))

        if not candidates:
            return ""

        # 找最大字體
        max_size = max(s for s, _ in candidates)
        # 閾值：字體 >= 最大字體 * 0.85，視為標題層級
        title_spans = [
            t for s, t in candidates
            if s >= max_size * 0.85 and 10 <= len(t) <= 200
        ]

        if title_spans:
            # 合併相鄰的標題 spans（處理標題跨多行的情況）
            title = " ".join(title_spans).strip()
            # 去除重複空格
            title = re.sub(r"\s+", " ", title)
            return title

    except Exception as e:
        print(f"  [字體分析] {e}")
    return ""


def _title_from_llm(llm_client, first_page_text: str) -> str:
    """用 Gemini 從第一頁文字抽取標題。"""
    prompt = f"""以下是一篇學術論文的第一頁文字，請只回答論文的完整標題，不要有任何其他文字。

第一頁內容：
{first_page_text[:3000]}

請直接輸出標題文字，不要加引號或說明。"""

    try:
        raw = llm_client._call(prompt)
        if raw:
            title = raw.strip().strip('"').strip("'").strip()
            # 移除可能的前綴說明
            for prefix in ("標題：", "Title:", "title:", "Title："):
                if title.startswith(prefix):
                    title = title[len(prefix):].strip()
            return title
    except Exception as e:
        print(f"  [LLM 標題抽取] {e}")
    return ""


def _title_heuristic(text: str) -> str:
    """
    啟發式備援：
    - 優先抓 "Abstract" 之前的最後一個長句
    - 否則取前 10 行中第一個長度合理的行
    """
    if not text:
        return ""

    # 嘗試找 Abstract 之前的內容
    abstract_match = re.search(r"\bAbstract\b", text, re.IGNORECASE)
    search_area = text[:abstract_match.start()] if abstract_match else text[:1500]

    lines = [ln.strip() for ln in search_area.split("\n") if ln.strip()]

    # 找長度在 20-200 之間、不是 URL、不是純數字、不含過多特殊符號的行
    for line in reversed(lines):
        if (20 <= len(line) <= 200
                and not line.startswith("http")
                and not re.match(r"^[\d\s\W]+$", line)
                and line.count("@") == 0):
            return line

    # fallback：直接取前 10 行第一個候選
    for line in lines[:10]:
        if 20 <= len(line) <= 200:
            return line

    return ""


def _looks_truncated(title: str) -> bool:
    """判斷標題是否疑似被截斷（不以完整詞或正常標點結尾）。"""
    if not title:
        return False
    # 常見截斷特徵：以介係詞、連詞、定冠詞結尾，或字數很少
    last_word = title.rstrip().split()[-1].lower().rstrip(".,;:")
    truncation_words = {
        "the", "a", "an", "of", "in", "on", "at", "to", "for",
        "and", "or", "but", "with", "by", "from", "as", "its",
    }
    if last_word in truncation_words:
        return True
    # 長度超短也可能截斷
    if len(title) < 15:
        return True
    return False


def _is_valid_title(title: str) -> bool:
    """判斷一個字串是否像合理的論文標題。"""
    if not title or len(title) < 10 or len(title) > 300:
        return False
    # 排除看起來像 URL、email、頁首頁腳的內容
    if re.search(r"(http|www\.|@|\d{4}/\d{2}/\d{2})", title):
        return False
    # 至少要有幾個英文/中文字母
    if len(re.findall(r"[a-zA-Z\u4e00-\u9fff]", title)) < 5:
        return False
    return True


# ---------------------------------------------------------------------------
# 內部：全文擷取
# ---------------------------------------------------------------------------

def _try_pymupdf_full(path: str) -> Optional[Tuple[str, str]]:
    """回傳 (full_text, first_page_text)。"""
    try:
        import fitz
        doc = fitz.open(path)
        pages = [page.get_text() for page in doc]
        first_page = pages[0] if pages else ""
        doc.close()
        return "\n".join(pages), first_page
    except ImportError:
        return None
    except Exception as e:
        print(f"  [PyMuPDF Error] {e}")
        return None


def _try_pdfplumber(path: str) -> Optional[str]:
    try:
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
        return "\n".join(pages)
    except ImportError:
        return None
    except Exception as e:
        print(f"  [pdfplumber Error] {e}")
        return None


def _clean_text(text: str) -> str:
    text = re.sub(r"\x0c", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

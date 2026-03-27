"""
ScholarGraph CLI 入口

使用方式：
  # 基本爬圖（Embedding 相似度）
  python main.py --seed-id 204e3073870fae3d05bcbc2f6a8e263d9b72e776

  # 從 PDF 自動抽標題後搜尋
  python main.py --pdf paper.pdf

  # 自訂爬取深度與輸出路徑
  python main.py --pdf paper.pdf --depth 2 --output my_graph.html

  # 指定標題（覆蓋 PDF 自動抽取）
  python main.py --pdf paper.pdf --title "Attention is All You Need"

提示：動態前端請改用 python server.py（http://localhost:7860）
"""

import argparse
import os
import sys

from scholar_graph import LiteratureGraph, search_paper_by_title, save_json, print_graph, set_s2_api_key
from visualizer import build_html


def _search_with_fallback(title: str) -> list:
    """
    以多個查詢策略搜尋 Semantic Scholar，遇到空結果自動換查詢詞。
    策略：原始標題 → 冒號前主標題 → 前 6 個單字 → 前 4 個單字
    """
    import re

    queries = [title]

    if ":" in title:
        main = title.split(":")[0].strip()
        if len(main) >= 15:
            queries.append(main)

    words = title.split()
    for n in (6, 4):
        if len(words) > n:
            queries.append(" ".join(words[:n]))

    for query in dict.fromkeys(queries):
        print(f"[搜尋] Semantic Scholar：{query[:70]}")
        candidates = search_paper_by_title(query, limit=5)
        if candidates:
            return candidates
        print("  → 無結果，嘗試下一個查詢...")

    print("\n[警告] 自動搜尋失敗，請手動輸入論文標題或 Paper ID")
    try:
        user_input = input("輸入完整標題 或 Semantic Scholar Paper ID（留空退出）：").strip()
    except EOFError:
        user_input = ""

    if not user_input:
        print("[錯誤] 找不到對應論文，請用 --seed-id 或 --title 手動指定。")
        sys.exit(1)

    if re.match(r"^[0-9a-f]{40}$", user_input, re.IGNORECASE):
        return [{"paperId": user_input, "title": "(手動輸入 ID)", "year": None}]

    candidates = search_paper_by_title(user_input, limit=5)
    if not candidates:
        print("[錯誤] 仍然找不到，請直接用 --seed-id 指定。")
        sys.exit(1)
    return candidates


def resolve_seed_id(args, pdf_text: str, first_page: str) -> str:
    """取得 Semantic Scholar Paper ID。"""
    if args.seed_id:
        return args.seed_id

    if pdf_text:
        if args.title:
            title = args.title
            print(f"[標題] 來源：手動指定 → {title[:60]}")
        else:
            from pdf_parser import extract_title
            title = extract_title(args.pdf, first_page)

        if not title:
            print("[錯誤] 無法自動抽取標題，請用 --title 或 --seed-id 手動指定。")
            sys.exit(1)

        candidates = _search_with_fallback(title)

        print("\n找到以下候選論文：")
        for i, c in enumerate(candidates):
            print(f"  [{i}] {c.get('title', '?')}  ({c.get('year', '?')})")
        print()

        if len(candidates) == 1:
            choice = 0
        else:
            try:
                choice = int(input("請選擇論文編號（預設 0）：") or "0")
            except (ValueError, EOFError):
                choice = 0

        return candidates[choice]["paperId"]

    print("[錯誤] 請提供 --seed-id 或 --pdf。")
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="ScholarGraph — 論文文獻拓撲圖工具（CLI 版）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # 種子論文來源
    src = parser.add_argument_group("種子論文來源（二擇一）")
    src.add_argument("--pdf",    metavar="PATH", help="輸入論文 PDF 路徑")
    src.add_argument("--seed-id",metavar="ID",   help="Semantic Scholar Paper ID")
    src.add_argument("--title",  metavar="TITLE",default="",
                     help="手動指定論文標題（覆蓋 PDF 自動抽取）")

    # Embedding 設定
    emb = parser.add_argument_group(
        "Embedding 設定（摘要相似度）",
        "啟用後，--citations / --references 從「取前 N 篇」改為「取相似度最高的前 N 篇」",
    )
    emb.add_argument("--nv-api-key", metavar="KEY",
                     default=os.getenv("NV_API_KEY", ""),
                     help="NVIDIA API Key（用於 NV-Embed 雲端 API）；也可設定 NV_API_KEY")
    emb.add_argument("--embed-model", metavar="MODEL", default="",
                     help="Embedding 模型名稱（未設定時自動選擇）")
    emb.add_argument("--no-embed", action="store_true",
                     help="停用 Embedding（回到「取前 N 篇」）")

    # 爬取參數
    crawl = parser.add_argument_group("爬取參數")
    crawl.add_argument("--depth",        type=int,   default=2,   help="最大爬取深度（預設：2）")
    crawl.add_argument("--citations",    type=int,   default=5,   help="每節點保留幾篇 citations（預設：5）")
    crawl.add_argument("--references",   type=int,   default=5,   help="每節點保留幾篇 references（預設：5）")
    crawl.add_argument("--author-works", type=int,   default=3,   help="水平擴張每位作者論文上限（預設：3）")
    crawl.add_argument("--delay",        type=float, default=1.5, help="S2 API 請求間隔秒數（預設：1.5）")
    crawl.add_argument("--s2-api-key",   metavar="KEY",
                       default=os.getenv("S2_API_KEY", ""),
                       help="Semantic Scholar API Key；也可設定 S2_API_KEY")

    # 輸出
    out = parser.add_argument_group("輸出")
    out.add_argument("--output",        default="graph.html",  help="輸出 HTML 路徑（預設：graph.html）")
    out.add_argument("--json",          default="",            help="同時儲存圖結構 JSON（留空則跳過）")
    out.add_argument("--abstracts-json",default="abstracts.json", metavar="PATH",
                     help="儲存候選論文 abstract + 相似度 JSON（預設：abstracts.json）")

    args = parser.parse_args()

    if not args.pdf and not args.seed_id:
        parser.error("請至少提供 --pdf 或 --seed-id 其中之一")

    # ── 0. S2 API Key ─────────────────────────────────────────────────────
    if args.s2_api_key:
        set_s2_api_key(args.s2_api_key)
        print("[S2] 使用 API Key，rate limit 升至 100 req/s")

    # ── 1. Embedding Client ───────────────────────────────────────────────
    embedding_client = None
    if not args.no_embed:
        from similarity import EmbeddingClient
        embedding_client = EmbeddingClient(api_key=args.nv_api_key, model=args.embed_model)
        mode_desc = {
            "nvidia_api": "NVIDIA API",
            "local":      "sentence-transformers（本地）",
            "tfidf":      "TF-IDF（fallback）",
        }.get(embedding_client._mode, embedding_client._mode)
        print(f"[Embedding] 模式：{mode_desc}")

    # ── 2. 讀取 PDF ───────────────────────────────────────────────────────
    pdf_text = ""
    first_page = ""
    if args.pdf:
        from pdf_parser import extract_text_from_pdf
        print(f"[PDF] 擷取文字：{args.pdf}")
        pdf_text, first_page = extract_text_from_pdf(args.pdf)
        print(f"[PDF] 共 {len(pdf_text):,} 字元")

    # ── 3. 解析種子論文 ID ────────────────────────────────────────────────
    seed_id = resolve_seed_id(args, pdf_text, first_page)
    print(f"[種子] Paper ID: {seed_id}")

    # ── 4. 建立文獻圖 ─────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("開始建立文獻圖...")
    print("=" * 60)

    graph_builder = LiteratureGraph(
        max_depth=args.depth,
        citations_per_node=args.citations,
        references_per_node=args.references,
        author_works_limit=args.author_works,
        request_delay=args.delay,
        seed_text=pdf_text,
        embedding_client=embedding_client,
        abstracts_json=args.abstracts_json,
    )

    root = graph_builder.build_graph(seed_id)

    if not root:
        print("[錯誤] 無法取得種子論文資料，請確認 Paper ID 是否正確。")
        sys.exit(1)

    # ── 5. 輸出 ───────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("圖結構預覽")
    print("=" * 60)
    print_graph(root)

    build_html(root, args.output)
    print(f"[完成] 請用瀏覽器開啟：{args.output}")

    if args.json:
        save_json(root, args.json)


if __name__ == "__main__":
    main()

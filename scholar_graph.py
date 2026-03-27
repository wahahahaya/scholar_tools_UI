"""
ScholarGraph — 論文文獻拓撲圖核心模組
資料來源：Semantic Scholar API
LLM 整合：Gemini API（可選）

垂直軸：種子論文 ←→ Citations (上) / References (下)
水平軸：第一作者 & 通訊作者的近期其他論文
"""

import json
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from translator import translate_to_zh

BASE_URL = "https://api.semanticscholar.org/graph/v1"
_S2_API_KEY: str = ""   # 透過 set_s2_api_key() 或 --s2-api-key 設定


def set_s2_api_key(key: str) -> None:
    global _S2_API_KEY
    _S2_API_KEY = key.strip()

# 每次 API 請求獲取的欄位
# 包含 citations/references 的 abstract 以便做相關性判斷
PAPER_FIELDS = (
    "title,year,abstract,authors,citationCount,"
    "citations,citations.title,citations.year,citations.abstract,citations.authors,"
    "references,references.title,references.year,references.abstract,references.authors"
)


# ---------------------------------------------------------------------------
# 資料模型
# ---------------------------------------------------------------------------

@dataclass
class PaperNode:
    paper_id: str
    title: str
    year: Optional[int]
    depth: int              # 0=seed; +N=citation; -N=reference
    relation_type: str

    authors: List[Dict] = field(default_factory=list)
    abstract: Optional[str] = None
    citation_count: int = 0

    # 摘要翻譯
    abstract_zh: str = ""
    is_relevant: bool = True
    skip_reason: str = ""

    # 摘要相似度（由 similarity.apply_similarity_scores 填入）
    similarity_score: float = -1.0   # -1 = 尚未計算；0.0–1.0 = 相似度
    in_top_k: bool = True            # False = 不在 top-K 內，於圖中淡化顯示

    citations: List["PaperNode"] = field(default_factory=list)
    references: List["PaperNode"] = field(default_factory=list)
    horizontal_works: List["PaperNode"] = field(default_factory=list)

    def __repr__(self) -> str:
        year_str = str(self.year) if self.year else "????"
        rel_mark = "" if self.is_relevant else " [跳過]"
        return f"[depth={self.depth}] ({self.relation_type}) [{year_str}]{rel_mark} {self.title[:55]}"


# ---------------------------------------------------------------------------
# HTTP 工具
# ---------------------------------------------------------------------------

def _make_request(
    endpoint: str,
    params: Dict,
    retries: int = 3,
    retry_wait: float = 5.0,
) -> Optional[Dict]:
    """
    發送 GET 請求。
    - 若設定了 S2 API key，加入 x-api-key header（rate limit 100 req/s）
    - 遇到 429 等固定 retry_wait 秒再重試，最多 retries 次
    """
    import requests

    url = f"{BASE_URL}/{endpoint}"
    headers = {"x-api-key": _S2_API_KEY} if _S2_API_KEY else {}

    for attempt in range(retries):
        try:
            response = requests.get(url, params=params, headers=headers, timeout=30)
            if response.status_code == 200:
                return response.json()
            elif response.status_code == 429:
                print(f"  [S2 API] Rate limited，等待 {retry_wait:.0f}s... ({attempt+1}/{retries})")
                time.sleep(retry_wait)
            elif response.status_code == 404:
                print(f"  [S2 API 404] 找不到: {endpoint}")
                return None
            else:
                print(f"  [S2 API {response.status_code}] {endpoint}")
                if attempt < retries - 1:
                    time.sleep(retry_wait)
        except Exception as e:
            print(f"  [S2 連線錯誤] {e}")
            if attempt < retries - 1:
                time.sleep(retry_wait)
    return None


# ---------------------------------------------------------------------------
# 圖建構器
# ---------------------------------------------------------------------------

class LiteratureGraph:
    def __init__(
        self,
        max_depth: int = 2,
        citations_per_node: int = 5,
        references_per_node: int = 5,
        author_works_limit: int = 3,
        request_delay: float = 1.5,
        llm_client=None,
        seed_text: str = "",
        embedding_client=None,
        abstracts_json: str = "abstracts.json",  # 所有候選 abstract + 相似度 JSON
    ):
        self.max_depth = max_depth
        self.citations_per_node = citations_per_node
        self.references_per_node = references_per_node
        self.author_works_limit = author_works_limit
        self.request_delay = request_delay
        self.llm_client = llm_client
        self.seed_text = seed_text
        self.embedding_client = embedding_client
        self.abstracts_json = abstracts_json

        self._visited: Set[str] = set()
        self.seed_id: str = ""
        self.seed_abstract: str = ""
        self.seed_title: str = ""

        self._seed_emb = None
        self._pending_scores: Dict[str, float] = {}
        # 所有爬到的候選（含未入選），key = paper_id
        self._abstracts_store: Dict[str, Dict] = {}

    # ------------------------------------------------------------------
    # 水平擴張
    # ------------------------------------------------------------------

    def _get_author_recent_works(
        self, author_id: str, author_name: str
    ) -> List[PaperNode]:
        """取得指定作者最近發表的論文（水平擴張）。"""
        print(f"    [水平] 作者 '{author_name}' 的近期論文...")
        data = _make_request(
            f"author/{author_id}",
            params={"fields": "papers.title,papers.year,papers.authors,papers.abstract"},
        )
        nodes: List[PaperNode] = []
        if not data or "papers" not in data:
            return nodes

        papers = [p for p in data["papers"] if p.get("year") is not None]
        papers.sort(key=lambda x: x["year"], reverse=True)

        for p in papers[: self.author_works_limit]:
            pid = p.get("paperId")
            if not pid or pid in self._visited:
                continue
            self._visited.add(pid)

            node = PaperNode(
                paper_id=pid,
                title=p.get("title", "Unknown"),
                year=p.get("year"),
                depth=0,
                relation_type=f"Author Work ({author_name})",
                authors=p.get("authors", []),
                abstract=p.get("abstract"),
            )

            # 翻譯水平論文摘要
            if node.abstract:
                print(f"      [翻譯] {node.title[:40]}...")
                node.abstract_zh = translate_to_zh(node.abstract)

            nodes.append(node)
            time.sleep(self.request_delay)

        return nodes

    def _expand_horizontal(self, node: PaperNode, paper_data: Dict) -> None:
        """針對種子節點做水平擴張（第一作者 + 通訊作者）。"""
        authors = paper_data.get("authors", [])
        if not authors:
            return

        targets: List[Dict] = []
        if authors[0].get("authorId"):
            targets.append(authors[0])
        if (
            len(authors) > 1
            and authors[-1].get("authorId") != authors[0].get("authorId")
        ):
            targets.append(authors[-1])

        for author in targets:
            works = self._get_author_recent_works(
                author["authorId"], author.get("name", "Unknown")
            )
            node.horizontal_works.extend(works)

    # ------------------------------------------------------------------
    # Abstract Store — Phase 1 持久化
    # ------------------------------------------------------------------

    def _store_candidate(self, inline: Dict, relation: str, parent_id: str) -> None:
        """將 inline candidate 存入 abstract store（若尚未存在）。"""
        pid = inline.get("paperId")
        if not pid or pid in self._abstracts_store:
            return
        self._abstracts_store[pid] = {
            "paper_id": pid,
            "title": inline.get("title", ""),
            "abstract": inline.get("abstract") or "",
            "year": inline.get("year"),
            "authors": [
                a.get("name", "") if isinstance(a, dict) else str(a)
                for a in (inline.get("authors") or [])
            ],
            "relation": relation,
            "parent_id": parent_id,
            "similarity_score": -1.0,
            "selected": False,
        }

    def _store_paper(self, node: "PaperNode", selected: bool) -> None:
        """以完整 API 資料更新（或新增）已展開論文的 store entry。"""
        entry = self._abstracts_store.get(node.paper_id, {})
        entry.update({
            "paper_id": node.paper_id,
            "title": node.title,
            "abstract": node.abstract or "",
            "year": node.year,
            "authors": [
                a.get("name", "") if isinstance(a, dict) else str(a)
                for a in node.authors
            ],
            "similarity_score": node.similarity_score,
            "selected": selected,
        })
        self._abstracts_store[node.paper_id] = entry

    def _flush_scores_to_store(self, candidates: List[Dict]) -> None:
        """把 _pending_scores 的分數回寫 abstract store（ALL candidates）。"""
        for c in candidates:
            pid = c.get("paperId")
            if pid and pid in self._abstracts_store and pid in self._pending_scores:
                self._abstracts_store[pid]["similarity_score"] = self._pending_scores[pid]

    def _write_abstracts_json(self) -> None:
        """將 abstract store 依相似度排序後寫入 JSON。"""
        if not self.abstracts_json:
            return
        papers = sorted(
            self._abstracts_store.values(),
            key=lambda x: x.get("similarity_score", -1.0),
            reverse=True,
        )
        output = {
            "seed_id":        self.seed_id,
            "seed_title":     self.seed_title,
            "total_candidates": len(papers),
            "selected_count": sum(1 for p in papers if p.get("selected")),
            "papers": papers,
        }
        with open(self.abstracts_json, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        print(
            f"[儲存] abstracts JSON → {self.abstracts_json}"
            f"  （{output['selected_count']} 選中 / {output['total_candidates']} 候選）"
        )

    # ------------------------------------------------------------------
    # Embedding 相似度選篇
    # ------------------------------------------------------------------

    def _select_by_similarity(
        self,
        raw_candidates: List[Dict],
        top_k: int,
        label: str = "",
    ) -> List[Dict]:
        """
        從原始候選論文清單中，以 embedding cosine similarity 選出 top-K 篇。

        若未設定 embedding_client 或種子 embedding 尚未就緒，
        則回退到「取前 top_k 篇」的舊行為。

        同時把每篇候選的相似度存入 self._pending_scores，
        讓 build_graph() 在建立子節點時直接讀取。
        """
        if not self.embedding_client or self._seed_emb is None:
            return raw_candidates[:top_k]

        # 有摘要 / 無摘要分開處理
        has_abstract = [c for c in raw_candidates if (c.get("abstract") or "").strip()]
        no_abstract  = [c for c in raw_candidates if not (c.get("abstract") or "").strip()]

        if not has_abstract:
            return raw_candidates[:top_k]

        # 收集摘要
        abstract_map: Dict[str, str] = {
            c["paperId"]: (c.get("abstract") or "").strip()
            for c in has_abstract
            if c.get("paperId")
        }
        seed_text = self.seed_abstract[:4000]   # 截斷避免 token 過長

        print(f"  [Embedding] {label} 對 {len(abstract_map)} 篇候選計算相似度...")
        # 取 ALL scores（top_k = 全部），供 abstract store 回寫用
        all_ranked, updated_seed_emb = self.embedding_client.rank_candidates(
            seed_text=seed_text,
            candidates=abstract_map,
            top_k=len(abstract_map),
            seed_emb=self._seed_emb,
        )
        if updated_seed_emb is not None:
            self._seed_emb = updated_seed_emb

        # ALL 分數存入 _pending_scores（子節點建立 & store 回寫都用到）
        for pid, score in all_ranked:
            self._pending_scores[pid] = score

        # 只取 top_k 用於展開
        ranked = all_ranked[:top_k]

        id_to_cand = {c["paperId"]: c for c in has_abstract if c.get("paperId")}
        for pid, score in ranked[:5]:
            title = id_to_cand.get(pid, {}).get("title", pid)
            print(f"    ✓ {score:.3f}  {title[:60]}")
        skipped = len(abstract_map) - len(ranked)
        if skipped > 0:
            print(f"    … 略去 {skipped} 篇相似度較低的論文")

        selected_ids = {pid for pid, _ in ranked}
        selected = [id_to_cand[pid] for pid in selected_ids if pid in id_to_cand]

        # 若還有名額，補上無摘要的論文
        remaining = top_k - len(selected)
        if remaining > 0:
            selected += no_abstract[:remaining]

        return selected

    # ------------------------------------------------------------------
    # 相關性檢查
    # ------------------------------------------------------------------

    def _is_candidate_relevant(
        self, candidate_title: str, candidate_abstract: str
    ) -> tuple:
        """
        檢查候選論文是否與種子論文相關。
        回傳 (is_relevant: bool, reason: str)
        若未設定 LLM，預設全部相關。
        """
        if not self.llm_client or not self.seed_abstract:
            return True, ""
        if not candidate_title and not candidate_abstract:
            return True, "無足夠資訊判斷，預設相關"

        return self.llm_client.check_relevance(
            self.seed_title,
            self.seed_abstract,
            candidate_title,
            candidate_abstract or "",
        )

    # ------------------------------------------------------------------
    # 垂直擴張（遞迴）
    # ------------------------------------------------------------------

    def build_graph(
        self,
        paper_id: str,
        current_depth: int = 0,
    ) -> Optional[PaperNode]:
        """
        遞迴建立文獻圖。
        depth=0  → 種子; depth>0 → citations; depth<0 → references
        """
        if abs(current_depth) > self.max_depth:
            return None
        if paper_id in self._visited:
            return None

        self._visited.add(paper_id)

        indent = "  " * abs(current_depth)
        print(f"{indent}[depth={current_depth:+d}] 抓取 {paper_id}...")

        time.sleep(self.request_delay)
        data = _make_request(f"paper/{paper_id}", params={"fields": PAPER_FIELDS})
        if not data:
            return None

        # 決定 relation_type
        if current_depth == 0:
            rel = "Seed Paper"
        elif current_depth > 0:
            rel = f"Citation (hop +{current_depth})"
        else:
            rel = f"Reference (hop {current_depth})"

        node = PaperNode(
            paper_id=paper_id,
            title=data.get("title", "Unknown"),
            year=data.get("year"),
            depth=current_depth,
            relation_type=rel,
            authors=data.get("authors", []),
            abstract=data.get("abstract"),
            citation_count=data.get("citationCount", 0),
        )

        # ── 記錄種子論文資訊（用於相關性判斷 & Embedding）────────────
        if current_depth == 0:
            self.seed_id = paper_id
            self.seed_title = node.title
            self.seed_abstract = self.seed_text if self.seed_text else (node.abstract or "")

            if self.embedding_client and self.seed_abstract:
                print(f"[Embedding] 計算種子論文 embedding...")
                embs = self.embedding_client.encode([self.seed_abstract[:4000]])
                self._seed_emb = embs[0]

        # ── 將預計算的相似度寫入節點 ─────────────────────────────────
        if paper_id in self._pending_scores:
            node.similarity_score = self._pending_scores[paper_id]
        elif current_depth == 0:
            node.similarity_score = 1.0

        # ── 存入 abstract store（已展開的論文）───────────────────────
        self._store_paper(node, selected=True)

        # ── 翻譯摘要 ────────────────────────────────────────────────────
        if node.abstract:
            print(f"{indent}  [翻譯] {node.title[:45]}...")
            node.abstract_zh = translate_to_zh(node.abstract)

        # ── 水平擴張（只針對種子節點）─────────────────────────────────
        if current_depth == 0:
            self._expand_horizontal(node, data)

        # ── 向上爬取 Citations ──────────────────────────────────────────
        if current_depth >= 0 and current_depth < self.max_depth:
            all_cits = [
                c for c in (data.get("citations") or [])
                if c.get("paperId") and c["paperId"] not in self._visited
            ]
            # Phase 1：所有候選存入 abstract store
            for c in all_cits:
                self._store_candidate(c, relation="citation", parent_id=paper_id)

            # Phase 2+3：計算相似度（ALL scores）→ 選出 top-N
            selected_cits = self._select_by_similarity(
                all_cits, self.citations_per_node,
                label=f"Citations@depth{current_depth}",
            )
            # 把 ALL 分數回寫 store
            self._flush_scores_to_store(all_cits)

            for cit in selected_cits:
                cid = cit.get("paperId")
                if not cid or cid in self._visited:
                    continue

                # LLM 相關性過濾（可與 Embedding 並用）
                is_rel, reason = self._is_candidate_relevant(
                    cit.get("title", ""),
                    cit.get("abstract", "") or "",
                )
                if not is_rel:
                    print(f"{indent}  [跳過 Citation] {cit.get('title', '')[:50]} — {reason}")
                    skip_node = PaperNode(
                        paper_id=cid,
                        title=cit.get("title", "Unknown"),
                        year=cit.get("year"),
                        depth=current_depth + 1,
                        relation_type=f"Citation (hop +{current_depth + 1})",
                        authors=cit.get("authors", []),
                        abstract=cit.get("abstract"),
                        is_relevant=False,
                        skip_reason=reason,
                    )
                    self._visited.add(cid)
                    node.citations.append(skip_node)
                    continue

                child = self.build_graph(cid, current_depth + 1)
                if child:
                    node.citations.append(child)
                else:
                    print(f"{indent}  [API 失敗] 保留 stub 節點：{cit.get('title', '')[:50]}")
                    stub = PaperNode(
                        paper_id=cid,
                        title=cit.get("title", "Unknown"),
                        year=cit.get("year"),
                        depth=current_depth + 1,
                        relation_type=f"Citation (hop +{current_depth + 1})",
                        authors=cit.get("authors", []),
                        abstract=cit.get("abstract"),
                        is_relevant=True,
                        skip_reason="API fetch failed",
                    )
                    node.citations.append(stub)

        # ── 向下爬取 References ─────────────────────────────────────────
        if current_depth <= 0 and abs(current_depth) < self.max_depth:
            all_refs = [
                r for r in (data.get("references") or [])
                if r.get("paperId") and r["paperId"] not in self._visited
            ]
            for r in all_refs:
                self._store_candidate(r, relation="reference", parent_id=paper_id)

            selected_refs = self._select_by_similarity(
                all_refs, self.references_per_node,
                label=f"References@depth{current_depth}",
            )
            self._flush_scores_to_store(all_refs)

            for ref in selected_refs:
                rid = ref.get("paperId")
                if not rid or rid in self._visited:
                    continue

                is_rel, reason = self._is_candidate_relevant(
                    ref.get("title", ""),
                    ref.get("abstract", "") or "",
                )
                if not is_rel:
                    print(f"{indent}  [跳過 Reference] {ref.get('title', '')[:50]} — {reason}")
                    skip_node = PaperNode(
                        paper_id=rid,
                        title=ref.get("title", "Unknown"),
                        year=ref.get("year"),
                        depth=current_depth - 1,
                        relation_type=f"Reference (hop {current_depth - 1})",
                        authors=ref.get("authors", []),
                        abstract=ref.get("abstract"),
                        is_relevant=False,
                        skip_reason=reason,
                    )
                    self._visited.add(rid)
                    node.references.append(skip_node)
                    continue

                parent = self.build_graph(rid, current_depth - 1)
                if parent:
                    node.references.append(parent)
                else:
                    print(f"{indent}  [API 失敗] 保留 stub 節點：{ref.get('title', '')[:50]}")
                    stub = PaperNode(
                        paper_id=rid,
                        title=ref.get("title", "Unknown"),
                        year=ref.get("year"),
                        depth=current_depth - 1,
                        relation_type=f"Reference (hop {current_depth - 1})",
                        authors=ref.get("authors", []),
                        abstract=ref.get("abstract"),
                        is_relevant=True,
                        skip_reason="API fetch failed",
                    )
                    node.references.append(stub)

        # ── 所有遞迴完成後（depth=0），寫出 abstract JSON ─────────────
        if current_depth == 0:
            self._write_abstracts_json()

        return node

    def reset(self) -> None:
        """清除已訪問記錄，以便重新建圖。"""
        self._visited.clear()
        self.seed_id = ""
        self.seed_abstract = ""
        self.seed_title = ""
        self._seed_emb = None
        self._pending_scores.clear()
        self._abstracts_store.clear()


# ---------------------------------------------------------------------------
# 搜尋論文 ID
# ---------------------------------------------------------------------------

def search_paper_by_title(query: str, limit: int = 5) -> List[Dict]:
    """
    以標題搜尋 Semantic Scholar，回傳候選論文列表。
    每個元素包含 paperId, title, year, authors。
    """
    data = _make_request(
        "paper/search",
        params={"query": query, "fields": "title,year,authors", "limit": limit},
    )
    if data and "data" in data:
        return data["data"]
    return []


# ---------------------------------------------------------------------------
# 輸出工具
# ---------------------------------------------------------------------------

def print_graph(node: PaperNode, indent: str = "") -> None:
    """以縮排樹狀格式列印整個圖。"""
    if not node:
        return
    print(f"{indent}{node}")

    if node.horizontal_works:
        print(f"{indent}  ── [水平擴張] ──")
        for w in node.horizontal_works:
            print(f"{indent}    => {w}")

    for ref in node.references:
        print_graph(ref, indent + "  ")
    for cit in node.citations:
        print_graph(cit, indent + "  ")


def to_dict(node: PaperNode) -> Dict:
    """將圖序列化為可 JSON dump 的巢狀 dict。"""
    return {
        "paper_id": node.paper_id,
        "title": node.title,
        "year": node.year,
        "depth": node.depth,
        "relation_type": node.relation_type,
        "citation_count": node.citation_count,
        "authors": [
            a.get("name", "") if isinstance(a, dict) else str(a)
            for a in node.authors
        ],
        "abstract": node.abstract,
        "abstract_zh": node.abstract_zh,
        "is_relevant": node.is_relevant,
        "skip_reason": node.skip_reason,
        "similarity_score": node.similarity_score,
        "in_top_k": node.in_top_k,
        "citations": [to_dict(c) for c in node.citations],
        "references": [to_dict(r) for r in node.references],
        "horizontal_works": [to_dict(w) for w in node.horizontal_works],
    }


def save_json(node: PaperNode, path: str) -> None:
    """將圖存成 JSON 檔案。"""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_dict(node), f, ensure_ascii=False, indent=2)
    print(f"[儲存] JSON → {path}")


# ---------------------------------------------------------------------------
# 預設入口（直接執行測試用）
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    SEED_PAPER_ID = "204e3073870fae3d05bcbc2f6a8e263d9b72e776"  # Attention is All You Need

    graph_builder = LiteratureGraph(
        max_depth=1,
        citations_per_node=3,
        references_per_node=3,
        author_works_limit=2,
    )

    root = graph_builder.build_graph(SEED_PAPER_ID)
    if root:
        print("\n" + "=" * 60)
        print_graph(root)
        save_json(root, "graph_output.json")

"""
Embedding-based cosine similarity — NV-Embed-v2 (local) / NVIDIA API / TF-IDF fallback

後端優先順序：
  1. NVIDIA API   (--nv-api-key 或 NV_API_KEY 環境變數)
  2. 本地 transformers  (預設 nvidia/NV-Embed-v2，cpu float32)
  3. TF-IDF fallback   (scikit-learn，無需 GPU)
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional, Tuple


class EmbeddingClient:

    def __init__(self, api_key: str = "", model: str = "", batch_size: int = 8):
        self.api_key = api_key.strip()
        self.batch_size = batch_size
        self._model = None
        self._mode, self.model_name = self._detect_backend(model)
        print(f"[Embedding] 後端：{self._mode}  模型：{self.model_name}")

    # ------------------------------------------------------------------
    # 後端偵測
    # ------------------------------------------------------------------

    def _detect_backend(self, model: str) -> Tuple[str, str]:
        if self.api_key:
            return "nvidia_api", model or "nvidia/nv-embed-v1"
        try:
            import transformers  # noqa: F401
            return "local", model or "nvidia/NV-Embed-v2"
        except ImportError:
            pass
        try:
            import sklearn  # noqa: F401
            print(
                "[Embedding 警告] 使用 TF-IDF fallback：每次呼叫獨立 fit，"
                "不同批次的相似度分數無法跨批次比較（abstracts.json 排序僅供參考）。"
            )
            return "tfidf", "TF-IDF (scikit-learn fallback)"
        except ImportError:
            pass
        raise RuntimeError(
            "No embedding backend available. "
            "Please install: pip install transformers torch"
        )

    # ------------------------------------------------------------------
    # Encode — 回傳 L2-normalized float32 array (N, D)
    # ------------------------------------------------------------------

    def encode(self, texts: List[str]) -> np.ndarray:
        if self._mode == "nvidia_api":
            return self._nvidia_encode(texts)
        if self._mode == "local":
            return self._local_encode(texts)
        return self._tfidf_encode(texts)

    def _local_encode(self, texts: List[str]) -> np.ndarray:
        """
        直接呼叫 NVEmbedModel.encode()，模型內建 tokenize + pool。
        Abstract 完整輸入，不做任何詞彙過濾。
        """
        import torch
        import torch.nn.functional as F
        import transformers
        from transformers import AutoModel

        # Monkey patch：修正 transformers 4.43+ 移除 get_usable_length 的問題
        _dc = getattr(getattr(transformers, "cache_utils", None), "DynamicCache", None)
        if _dc is not None and not hasattr(_dc, "get_usable_length"):
            _dc.get_usable_length = lambda self, seq_length, *a, **kw: self.get_seq_length()

        if self._model is None:
            print(f"[Embedding] 載入模型 {self.model_name}...")
            self._model = AutoModel.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                torch_dtype=torch.float32,
            ).cpu().eval()
            print("[Embedding] 模型載入完成")

        all_embs: List[np.ndarray] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            with torch.no_grad():
                emb = self._model.encode(batch)
            emb = F.normalize(emb.float(), p=2, dim=-1)
            all_embs.append(emb.cpu().numpy())

        return np.concatenate(all_embs, axis=0).astype(np.float32)

    def _nvidia_encode(self, texts: List[str]) -> np.ndarray:
        """NVIDIA API embedding endpoint。"""
        import requests
        all_embs: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            resp = requests.post(
                "https://integrate.api.nvidia.com/v1/embeddings",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "input": batch,
                    "model": self.model_name,
                    "encoding_format": "float",
                    "input_type": "passage",
                },
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            sorted_items = sorted(data["data"], key=lambda x: x["index"])
            all_embs.extend(item["embedding"] for item in sorted_items)
        return self._l2norm(np.array(all_embs, dtype=np.float32))

    def _tfidf_encode(self, texts: List[str]) -> np.ndarray:
        """TF-IDF fallback，無詞彙過濾，完整文字輸入。"""
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
        mat = vec.fit_transform(texts).toarray().astype(np.float32)
        return self._l2norm(mat)

    @staticmethod
    def _l2norm(mat: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return mat / (norms + 1e-10)

    # ------------------------------------------------------------------
    # 相似度排序（供 scholar_graph._select_by_similarity 呼叫）
    # ------------------------------------------------------------------

    def rank_candidates(
        self,
        seed_text: str,
        candidates: Dict[str, str],   # paper_id -> abstract（完整文字）
        top_k: int,
        seed_emb: Optional[np.ndarray] = None,
    ) -> Tuple[List[Tuple[str, float]], np.ndarray]:
        """
        對候選論文按與種子論文的 cosine similarity 排序，回傳 top-K。

        Returns
        -------
        ranked   : [(paper_id, score), ...]，降冪，長度 <= top_k
        seed_emb : 種子 embedding（可快取，避免重複計算）
        """
        if not candidates:
            empty = seed_emb if seed_emb is not None else np.zeros(1, dtype=np.float32)
            return [], empty

        paper_ids = list(candidates.keys())
        cand_texts = [candidates[pid] for pid in paper_ids]

        # TF-IDF 需要 seed + candidates 同時 fit；neural 可用快取 seed_emb
        if self._mode == "tfidf" or seed_emb is None:
            all_embs = self.encode([seed_text] + cand_texts)
            seed_emb = all_embs[0]
            cand_embs = all_embs[1:]
        else:
            cand_embs = self.encode(cand_texts)

        scores: np.ndarray = cand_embs @ seed_emb
        ranked = sorted(
            zip(paper_ids, scores.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:top_k], seed_emb

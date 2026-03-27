"""
論文摘要翻譯工具
使用 deep-translator（Google Translate 後端），完全免費，無需 API Key。
"""

import time


def translate_to_zh(text: str, delay: float = 0.3) -> str:
    """
    將英文摘要翻譯為繁體中文。失敗時回傳原文。

    Parameters
    ----------
    text  : 欲翻譯的文字（建議 < 4500 字元，Google 限制 5000）
    delay : 翻譯後延遲秒數，避免觸發 rate limit
    """
    if not text or not text.strip():
        return text or ""

    text = text.strip()[:4500]

    try:
        from deep_translator import GoogleTranslator
        result = GoogleTranslator(source="auto", target="zh-TW").translate(text)
        if delay > 0:
            time.sleep(delay)
        return result or text
    except ImportError:
        print("  [翻譯] 請先安裝：pip install deep-translator")
        return text
    except Exception as e:
        print(f"  [翻譯失敗，使用原文] {e}")
        return text

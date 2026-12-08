"""各基线、轨迹与评测共享的答案文本判定。"""

import re


def is_unanswerable_text(text: str) -> bool:
    """忽略引用与前导空白，识别带原因说明的拒答，同时避免误认更长的单词。"""
    text = re.sub(r"\[(?:doc|sql|controlled):[^\]]+\]", "", text).lstrip()
    return bool(re.match(r"^UNANSWERABLE(?:\b|$)", text, re.I))

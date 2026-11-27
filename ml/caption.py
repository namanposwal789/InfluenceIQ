"""
InfluenceIQ - Caption analyzer
Derives the model's caption features from raw caption text.
"""
import re

_CTA = re.compile(
    r"link in (?:my |the )?bio|shop now|buy now|order now|use (?:my |the )?code|tap (?:the )?link|"
    r"click (?:the )?link|swipe up|sign up|get yours|grab yours|check (?:it )?out|limited time|"
    r"dm (?:me|us)|comment below|save this|follow for",
    re.IGNORECASE,
)
_DISCOUNT = re.compile(
    r"use (?:my |the )?code|promo ?code|discount ?code|coupon|\bcode\s*[:\-]?\s*[A-Z0-9]{3,}\b|"
    r"\b\d{1,2}\s?% ?off\b|\bsave \d{1,2}\s?%",
    re.IGNORECASE,
)
_HASHTAG = re.compile(r"#\w+")


def analyze_caption(text: str) -> dict:
    text = text or ""
    return {
        "caption_length": min(len(text), 2200),
        "hashtag_count": min(len(_HASHTAG.findall(text)), 30),
        "has_call_to_action": int(bool(_CTA.search(text))),
        "has_discount_code": int(bool(_DISCOUNT.search(text))),
    }

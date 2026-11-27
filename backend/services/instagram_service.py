"""
InfluenceIQ - Instagram Graph API integration (Business Discovery)

The Instagram Basic Display API is shut down; public metrics for another Business/Creator
account come from the Graph API Business Discovery field, queried through *your own*
IG Business account:
    GET /{IG_BUSINESS_ACCOUNT_ID}?fields=business_discovery.username(X){followers_count,media_count,
        media.limit(N){like_count,comments_count,caption,media_type,timestamp}}

Credentials come from .env (META_GRAPH_ACCESS_TOKEN, IG_BUSINESS_ACCOUNT_ID); the API version from
config.GRAPH_API_VERSION. With no credentials, or when the call fails, a deterministic SANDBOX_MOCK
profile is returned instead. Every result carries source "Live" or "Mock". The token is never logged
or returned: error messages are redacted before they leave this module.
"""
import os
import re
import zlib
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, Optional, List

import pandas as pd
import requests

from config import GRAPH_API_VERSION
from ml.feature_engineering import typical_fee_inr, FAIR_CPM_INR
from utils.currency import format_inr

MEDIA_LIMIT = 25
MEDIA_TYPE_TO_FORMAT = {  # Graph API media_type -> predictor content_format
    "VIDEO": "Instagram Reel",  # reels are reported as VIDEO
    "CAROUSEL_ALBUM": "Carousel Post",
    "IMAGE": "Static Image Post",
}
_HASHTAG = re.compile(r"#\w+")


def summarize_media(username: str, followers: int, media_count: int, media: List[Dict[str, Any]],
                    source: str, error: Optional[str] = None) -> Dict[str, Any]:
    """Turns raw Business Discovery fields into the predictor's input schema."""
    posts = media[:MEDIA_LIMIT]
    n = len(posts)
    likes = [int(m.get("like_count") or 0) for m in posts]  # like_count is omitted when the creator hides likes
    comments = [int(m.get("comments_count") or 0) for m in posts]
    captions = [m.get("caption") or "" for m in posts]
    types = Counter(m.get("media_type", "IMAGE") for m in posts)
    hours = Counter(datetime.strptime(m["timestamp"], "%Y-%m-%dT%H:%M:%S%z").hour for m in posts if m.get("timestamp"))

    avg_likes = sum(likes) / n if n else 0.0
    avg_comments = sum(comments) / n if n else 0.0
    dominant = types.most_common(1)[0][0] if types else "IMAGE"
    out = {
        "source": source,
        "status": "LIVE" if source == "Live" else "SANDBOX_MOCK",
        "username": username.lower(),
        "followers_count": int(followers),
        "media_count": int(media_count),
        "posts_analyzed": n,
        "historical_avg_likes": round(avg_likes),
        "historical_avg_comments": round(avg_comments),
        "historical_engagement_rate": round((avg_likes + avg_comments) / max(1, followers) * 100.0, 2),
        "avg_hashtag_count": round(sum(len(_HASHTAG.findall(c)) for c in captions) / n) if n else 0,
        "avg_caption_length": round(sum(len(c) for c in captions) / n) if n else 0,
        "dominant_media_type": dominant,
        "content_format": MEDIA_TYPE_TO_FORMAT.get(dominant, "Static Image Post"),
        "posting_hour": hours.most_common(1)[0][0] if hours else 19,  # UTC, as Graph API timestamps are
    }
    if error:
        out["error"] = error
    return out


class InstagramGraphAPIClient:
    """Client for Meta's official Instagram Graph API. Docs: https://developers.facebook.com/docs/instagram-platform/"""

    GRAPH_API_VERSION = GRAPH_API_VERSION
    BASE_URL = f"https://graph.facebook.com/{GRAPH_API_VERSION}"

    def __init__(self, access_token: Optional[str] = None, ig_business_account_id: Optional[str] = None):
        self.access_token = access_token or os.getenv("META_GRAPH_ACCESS_TOKEN") or None
        self.ig_user_id = ig_business_account_id or os.getenv("IG_BUSINESS_ACCOUNT_ID") or None
        self.is_connected = bool(self.access_token and self.ig_user_id)

    def _redact(self, text: str) -> str:
        return text.replace(self.access_token, "***") if self.access_token else text

    def verify_token(self) -> Dict[str, Any]:
        """Validates the token against Meta's debug_token endpoint."""
        if not self.access_token:
            return {"valid": False, "status": "UNCONFIGURED",
                    "message": "No META_GRAPH_ACCESS_TOKEN in .env. Running in Sandbox / Manual Entry mode."}
        try:
            resp = requests.get(f"{self.BASE_URL}/debug_token",
                                params={"input_token": self.access_token, "access_token": self.access_token}, timeout=5)
            if resp.status_code == 200:
                data = resp.json().get("data", {})
                return {"valid": data.get("is_valid", False), "status": "ACTIVE", "app_id": data.get("app_id"),
                        "scopes": data.get("scopes", []), "expires_at": data.get("expires_at")}
            return {"valid": False, "status": "INVALID", "message": self._redact(f"Token verification failed: {resp.text[:300]}")}
        except Exception as e:
            return {"valid": False, "status": "ERROR", "message": self._redact(str(e))}

    def fetch_public_business_profile(self, ig_username: str) -> Dict[str, Any]:
        """Business Discovery lookup; falls back to the mock profile when unconfigured or on any failure."""
        username = ig_username.strip().lstrip("@")
        if not re.fullmatch(r"[A-Za-z0-9._]{1,30}", username):
            return self._mock_profile_response(username or "unknown", error="Invalid Instagram username")
        if not self.is_connected:
            return self._mock_profile_response(username, error="No META_GRAPH_ACCESS_TOKEN / IG_BUSINESS_ACCOUNT_ID configured")

        fields = (f"business_discovery.username({username}){{followers_count,media_count,"
                  f"media.limit({MEDIA_LIMIT}){{like_count,comments_count,caption,media_type,timestamp}}}}")
        try:
            resp = requests.get(f"{self.BASE_URL}/{self.ig_user_id}",
                                params={"fields": fields, "access_token": self.access_token}, timeout=10)
            body = resp.json()
            if resp.status_code != 200 or "business_discovery" not in body:
                msg = body.get("error", {}).get("message", f"HTTP {resp.status_code}")
                return self._mock_profile_response(username, error=self._redact(f"Graph API error: {msg}"))
            bd = body["business_discovery"]
            return summarize_media(username, bd.get("followers_count", 0), bd.get("media_count", 0),
                                   bd.get("media", {}).get("data", []), source="Live")
        except Exception as e:  # network error, bad JSON, unexpected shape
            return self._mock_profile_response(username, error=self._redact(f"Graph API call failed: {type(e).__name__}: {e}"))

    def _mock_profile_response(self, username: str, error: Optional[str] = None) -> Dict[str, Any]:
        """Deterministic per-username sandbox data in the Business Discovery shape, run through the same summarizer."""
        seed = zlib.crc32(username.lower().encode())
        followers = 20_000 + seed % 180_000
        base_er = 0.02 + (seed % 40) / 1000.0
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        types = ["VIDEO", "VIDEO", "CAROUSEL_ALBUM", "IMAGE"]
        media = []
        for i in range(MEDIA_LIMIT):
            likes = int(followers * base_er * (0.7 + ((seed >> (i % 16)) % 60) / 100.0))
            media.append({
                "like_count": likes,
                "comments_count": max(1, likes // 25),
                "caption": "Weekend drop is live, link in bio " + " ".join(f"#tag{j}" for j in range(4 + seed % 8)),
                "media_type": types[(seed + i) % len(types)],
                "timestamp": (start + timedelta(days=3 * i, hours=17 + seed % 4)).strftime("%Y-%m-%dT%H:%M:%S+0000"),
            })
        return summarize_media(username, followers, 300 + seed % 700, media, source="Mock", error=error)


def parse_influencer_csv(file_content_or_path) -> List[Dict[str, Any]]:
    """Parses and validates uploaded CSV files containing creator profiles."""
    if isinstance(file_content_or_path, str) or hasattr(file_content_or_path, "read"):
        df = pd.read_csv(file_content_or_path)
    else:
        df = file_content_or_path

    records = []
    # Normalize column names
    col_map = {col.lower().replace(" ", "_"): col for col in df.columns}

    for _, row in df.iterrows():
        username = str(row.get(col_map.get("username", col_map.get("influencer_username", "username")), "unknown")).strip()
        followers = int(row.get(col_map.get("follower_count", col_map.get("followers", "follower_count")), 10000))
        likes = int(row.get(col_map.get("avg_likes", col_map.get("historical_avg_likes", "avg_likes")), max(10, int(followers * 0.035))))
        comments = int(row.get(col_map.get("avg_comments", col_map.get("historical_avg_comments", "avg_comments")), max(2, int(likes * 0.04))))

        er = row.get(col_map.get("engagement_rate", "engagement_rate"))
        if pd.isna(er) or float(er) <= 0:
            er = round(((likes + comments) / max(1, followers)) * 100.0, 2)
        else:
            er = round(float(er), 2)

        cost = row.get(col_map.get("est_cost_per_post", col_map.get("est_collaboration_cost", "est_cost_per_post")))
        if pd.isna(cost) or float(cost) <= 0:
            cost = round(typical_fee_inr(followers), -2)  # INR market rate
        else:
            cost = round(float(cost), 2)

        niche = str(row.get(col_map.get("influencer_niche", col_map.get("niche", "niche")), "Fashion & Style"))

        records.append({
            "username": username,
            "full_name": username.replace("_", " ").title(),
            "follower_count": followers,
            "avg_likes": likes,
            "avg_comments": comments,
            "engagement_rate": er,
            "est_cost_per_post": cost,
            "niche": niche
        })

    return records


def analyze_influencer_swot(
    followers: int,
    engagement_rate: float,
    avg_likes: int,
    avg_comments: int,
    cost: float,
    niche: str
) -> Dict[str, Any]:
    """Generates automated performance diagnostics and SWOT breakdown."""
    # Benchmarking engagement quality
    if followers < 10_000:
        tier = "Nano"
        er_target = 4.5
    elif followers < 100_000:
        tier = "Micro"
        er_target = 3.5
    elif followers < 500_000:
        tier = "Mid-Tier"
        er_target = 2.5
    elif followers < 1_000_000:
        tier = "Macro"
        er_target = 2.0
    else:
        tier = "Mega / Celebrity"
        er_target = 1.5

    # Engagement Quality Tier
    if engagement_rate >= er_target * 1.3:
        quality = "High Performance"
        quality_color = "#10B981"  # Emerald
    elif engagement_rate >= er_target:
        quality = "Healthy Standard"
        quality_color = "#3B82F6"  # Blue
    elif engagement_rate >= er_target * 0.7:
        quality = "Average"
        quality_color = "#F59E0B"  # Amber
    else:
        quality = "Low / At-Risk"
        quality_color = "#EF4444"  # Red

    # Performance Score (0 to 100)
    score = min(98.0, max(45.0, (
        (min(2.0, engagement_rate / er_target) * 45.0) +
        (min(1.0, (avg_comments / max(1, avg_likes)) / 0.04) * 25.0) +
        (min(1.0, (FAIR_CPM_INR + 100.0) / max(400.0, (cost / max(1, followers)) * 1000.0)) * 25.0) + 5.0
    )))

    # SWOT Analysis Generation
    strengths = []
    weaknesses = []
    opportunities = []
    threats = []

    if engagement_rate >= er_target:
        strengths.append(f"Strong engagement rate of {engagement_rate:.2f}% (exceeds {tier} benchmark of {er_target}%).")
    else:
        weaknesses.append(f"Engagement rate ({engagement_rate:.2f}%) trails category average ({er_target}%).")

    comment_ratio = (avg_comments / max(1, avg_likes)) * 100.0
    if comment_ratio >= 3.0:
        strengths.append(f"High conversational depth ({comment_ratio:.1f}% comment-to-like ratio indicating authentic discussion).")
    else:
        weaknesses.append(f"Low comment ratio ({comment_ratio:.1f}%), suggesting passive impressions rather than engaged fans.")

    cpm = (cost / max(1, followers)) * 1000.0
    if cpm <= FAIR_CPM_INR:
        strengths.append(f"Favorable pricing at {format_inr(cpm)} per 1K followers.")
    else:
        weaknesses.append(f"Elevated pricing ({format_inr(cpm)} per 1K followers), requiring high-ticket product alignment.")

    opportunities.append(f"Multi-slide carousel or high-retention reel formats can amplify conversion yield in {niche}.")
    opportunities.append("Affiliate or commission-based hybrid deal structures to de-risk upfront budget.")

    threats.append("Instagram algorithm reach fluctuations on purely static image posts.")
    threats.append("Audience ad fatigue if creator maintains high sponsored post frequency.")

    return {
        "follower_tier": tier,
        "performance_score": round(score, 1),
        "engagement_quality": quality,
        "engagement_quality_color": quality_color,
        "cpm_equivalent": round(cpm, 2),
        "estimated_reach_low": int(followers * 0.18),
        "estimated_reach_high": int(followers * 0.42),
        "swot": {
            "strengths": strengths,
            "weaknesses": weaknesses,
            "opportunities": opportunities,
            "threats": threats
        }
    }


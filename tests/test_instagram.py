"""Instagram Business Discovery client. requests.get is always mocked (conftest blocks real network)."""
from unittest import mock
import pytest
import requests

from backend.services import instagram_service
from backend.services.instagram_service import InstagramGraphAPIClient

TOKEN = "EAAtestSECRETtoken123"
LIVE_BODY = {"business_discovery": {"followers_count": 10000, "media_count": 120, "media": {"data": [
    {"like_count": 300, "comments_count": 20, "caption": "New reel! #fit #gym", "media_type": "VIDEO", "timestamp": "2026-03-01T18:05:00+0000"},
    {"like_count": 500, "comments_count": 40, "caption": "Carousel #fit", "media_type": "CAROUSEL_ALBUM", "timestamp": "2026-03-03T18:40:00+0000"},
    {"comments_count": 0, "caption": None, "media_type": "VIDEO", "timestamp": "2026-03-05T09:00:00+0000"},  # hidden likes
]}}}


def _resp(status, body):
    r = mock.Mock(status_code=status)
    r.json.return_value = body
    return r


@pytest.fixture
def live_client():
    return InstagramGraphAPIClient(access_token=TOKEN, ig_business_account_id="17841400000000000")


def test_live_response_parsed_into_predictor_schema(live_client):
    with mock.patch.object(instagram_service.requests, "get", return_value=_resp(200, LIVE_BODY)) as get:
        p = live_client.fetch_public_business_profile("@Fit_Coach")
    fields = get.call_args.kwargs["params"]["fields"]
    assert "business_discovery.username(Fit_Coach)" in fields and "media.limit(25)" in fields
    assert p["source"] == "Live" and p["status"] == "LIVE" and "error" not in p
    assert p["followers_count"] == 10000 and p["posts_analyzed"] == 3
    assert p["historical_avg_likes"] == 267 and p["historical_avg_comments"] == 20
    assert p["historical_engagement_rate"] == round((800 / 3 + 60 / 3) / 10000 * 100, 2)
    assert p["avg_hashtag_count"] == 1 and p["avg_caption_length"] == round((19 + 13) / 3)
    assert p["dominant_media_type"] == "VIDEO" and p["content_format"] == "Instagram Reel" and p["posting_hour"] == 18


def test_api_error_falls_back_to_mock(live_client):
    err = {"error": {"message": "Invalid user id", "code": 110}}
    with mock.patch.object(instagram_service.requests, "get", return_value=_resp(400, err)):
        p = live_client.fetch_public_business_profile("fit_coach")
    assert p["source"] == "Mock" and "Invalid user id" in p["error"]


def test_network_failure_falls_back_and_redacts_token(live_client):
    boom = requests.ConnectionError(f"Max retries exceeded with url: /v23.0/1?access_token={TOKEN}")
    with mock.patch.object(instagram_service.requests, "get", side_effect=boom):
        p = live_client.fetch_public_business_profile("fit_coach")
        status = live_client.verify_token()
    assert p["source"] == "Mock" and "***" in p["error"]
    assert TOKEN not in str(p) and TOKEN not in str(status)


def test_no_token_falls_back_to_mock_without_network():
    client = InstagramGraphAPIClient()  # conftest blanks the env credentials
    assert not client.is_connected
    with mock.patch.object(instagram_service.requests, "get") as get:
        a = client.fetch_public_business_profile("alex_techlab")
        b = client.fetch_public_business_profile("alex_techlab")
    assert not get.called
    assert a == b and a["source"] == "Mock" and a["status"] == "SANDBOX_MOCK"
    assert a["posts_analyzed"] == 25 and a["historical_engagement_rate"] > 0
    assert client.verify_token()["status"] == "UNCONFIGURED"


def test_invalid_username_rejected():
    assert InstagramGraphAPIClient().fetch_public_business_profile("bad name!")["error"] == "Invalid Instagram username"

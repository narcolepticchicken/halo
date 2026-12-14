"""Tests for Firecrawl `/v1` -> `/v2` API migration in `scripts/firecrawl_ingest.py`."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.budget import BudgetGuard
import scripts.firecrawl_ingest as fc_ingest
from scripts.firecrawl_ingest import (
    FIRECRAWL_API_BASE,
    _extract_fc_link_url,
    crawl_domain_with_firecrawl,
)


def test_extract_fc_link_url_handles_v2_dicts_and_legacy_strings() -> None:
    assert FIRECRAWL_API_BASE == "https://api.firecrawl.dev/v2"

    # /v2/map dict items
    assert (
        _extract_fc_link_url(
            {
                "url": "https://acme-ai.example/terms",
                "title": "Terms of Service",
                "description": "Governing terms",
            }
        )
        == "https://acme-ai.example/terms"
    )
    assert _extract_fc_link_url({"url": "  https://acme-ai.example/dpa  "}) == "https://acme-ai.example/dpa"
    assert _extract_fc_link_url({"title": "Missing URL"}) == ""
    assert _extract_fc_link_url({"url": None}) == ""

    # Legacy string items
    assert _extract_fc_link_url("https://acme-ai.example/privacy") == "https://acme-ai.example/privacy"
    assert _extract_fc_link_url("  https://acme-ai.example/security  ") == "https://acme-ai.example/security"
    assert _extract_fc_link_url("") == ""
    assert _extract_fc_link_url(None) == ""


@pytest.mark.parametrize("link_mode", ["v2_dicts", "legacy_strings"])
def test_crawl_domain_with_firecrawl_v2_map_and_scrape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    link_mode: str,
) -> None:
    guard = BudgetGuard(ledger_path=tmp_path / f"fc_v2_ledger_{link_mode}.json")
    seen_urls: list[str] = []

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

    def _make_links(urls: list[str]) -> list[object]:
        if link_mode == "v2_dicts":
            return [{"url": u, "title": "Policy", "description": "Doc"} for u in urls]
        return urls

    def _mock_urlopen(req, timeout=45.0):
        seen_urls.append(req.full_url)
        assert req.full_url.startswith(FIRECRAWL_API_BASE + "/")
        assert "/v1/" not in req.full_url
        body = json.loads(req.data.decode("utf-8"))

        if req.full_url == f"{FIRECRAWL_API_BASE}/map":
            if "/legal" in body["url"]:
                return _FakeResp({"success": True, "links": _make_links(["https://acme-ai.example/legal/dpa"])})
            if "docs." in body["url"]:
                return _FakeResp({"success": True, "links": _make_links(["https://docs.acme-ai.example/security"])})
            return _FakeResp(
                {
                    "success": True,
                    "links": _make_links(
                        [
                            "https://acme-ai.example/",
                            "https://acme-ai.example/terms",
                            "https://acme-ai.example/privacy",
                        ]
                    ),
                }
            )

        assert req.full_url == f"{FIRECRAWL_API_BASE}/scrape"
        assert body["formats"] == ["markdown"]
        target = body["url"]
        if target.endswith("/terms"):
            return _FakeResp(
                {
                    "success": True,
                    "data": {
                        "markdown": "# Terms of Service\nZero data retention for enterprise API.",
                        "metadata": {"statusCode": 200, "sourceURL": target},
                    },
                }
            )
        return _FakeResp(
            {
                "success": True,
                "data": {
                    "markdown": f"# Policy Document\nContent for {target}",
                    "metadata": {"statusCode": 200, "sourceURL": target},
                },
            }
        )

    monkeypatch.setattr(fc_ingest.urllib.request, "urlopen", _mock_urlopen)

    out = crawl_domain_with_firecrawl(
        "acme-ai.example",
        api_key="test_fc_dummy",
        max_pages=4,
        max_hops=1,
        guard=guard,
    )

    assert out["status_hint"] == "READY"
    assert len(out["bundle"]) >= 2
    assert any(u == f"{FIRECRAWL_API_BASE}/map" for u in seen_urls)
    assert any(u == f"{FIRECRAWL_API_BASE}/scrape" for u in seen_urls)
    assert all("/v1/" not in u for u in seen_urls)
    assert int(guard.current_spend("firecrawl")) == len(seen_urls)

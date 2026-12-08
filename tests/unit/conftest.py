import pytest


@pytest.fixture(autouse=True)
def no_enrichment_queries(monkeypatch):
    """Unit tests never reach the database. By default nothing can be judged about whether an error is new
    (None), so the fallback behaves as it did before Fix 9b. A test that needs a verdict patches it itself."""
    from app.investigator import enrichment
    monkeypatch.setattr(enrichment, "claim_enrichment", lambda *a, **k: None)

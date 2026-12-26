import pytest

from researchcrew.tools import FallbackSearch, SearchResult

HIT = [SearchResult("t", "https://example.com", "s")]


class Engine:
    def __init__(self, *outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    def __call__(self, query, k=5):
        out = self.outcomes[min(self.calls, len(self.outcomes) - 1)]
        self.calls += 1
        if isinstance(out, Exception):
            raise out
        return out


def make(*engines, **kw):
    waits = []
    return FallbackSearch(list(engines), sleep=waits.append, **kw), waits


def test_first_engine_with_results_wins():
    a, b = Engine(HIT), Engine(HIT)
    search, waits = make(a, b)
    assert search("q") == HIT and (a.calls, b.calls, waits) == (1, 0, [])


def test_empty_result_is_retried_with_backoff_then_falls_back():
    a, b = Engine([]), Engine(HIT)
    search, waits = make(a, b, attempts=3)
    assert search("q") == HIT and a.calls == 3 and waits == [1.0, 2.0]


def test_retry_recovers_from_a_transient_error():
    a = Engine(TimeoutError("slow"), HIT)
    search, _ = make(a)
    assert search("q") == HIT and a.calls == 2


def test_nothing_found_differs_from_search_being_down():
    search, _ = make(Engine(OSError("blocked")), Engine([]))
    assert search("q") == []
    search, _ = make(Engine(OSError("blocked")), Engine(OSError("offline")))
    with pytest.raises(RuntimeError, match="every search engine failed.*blocked.*offline"):
        search("q")

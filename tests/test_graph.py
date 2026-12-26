from types import SimpleNamespace

from conftest import FakeSearch, ScriptedLLM

from researchcrew.graph import NO_SOURCES, merge_sources, run
from researchcrew.report import to_markdown, uncited_figures


def test_plan_fans_out_one_researcher_per_sub_question(search, fetch):
    llm = ScriptedLLM()
    out = run(llm, "Explain RAG", search, fetch)
    assert out["sub_questions"] == ["What is RAG?", "How is RAG evaluated?"]
    assert sorted(search.queries) == ["How is RAG evaluated?", "What is RAG?"]
    assert sorted(out["researched"]) == sorted(out["sub_questions"])
    assert sum(t["step"] == "research" for t in out["trace"]) == 2


def test_sources_are_deduplicated_across_researchers(search, fetch):
    out = run(ScriptedLLM(), "Explain RAG", search, fetch)
    urls = [s["url"] for s in out["sources"]]
    assert len(urls) == len(set(urls))
    assert [s["id"] for s in out["sources"]] == list(range(1, len(urls) + 1))
    rag = next(s for s in out["sources"] if s["url"] == "https://a.example/rag")
    assert rag["facts"] == ["RAG retrieves documents at query time.", "RAG grounds answers in sources."]


def test_same_url_is_fetched_once_per_researcher(search, fetch):
    run(ScriptedLLM(subs=["What is RAG?"]), "Explain RAG", search, fetch)
    assert fetch.fetched.count("https://a.example/rag") == 1


def test_unreadable_page_falls_back_to_search_snippet(search, fetch):
    out = run(ScriptedLLM(subs=["What is RAG?"]), "Explain RAG", search, fetch)
    broken = next(s for s in out["sources"] if s["url"] == "https://broken.example/x")
    assert broken["facts"] == ["RAG retrieves documents at query time."]


def test_failed_search_does_not_crash_the_run(fetch):
    search = FakeSearch(fail_on={"How is RAG evaluated?"})
    out = run(ScriptedLLM(), "Explain RAG", search, fetch)
    assert any("search failed" in t["detail"] for t in out["trace"])
    assert out["sources"]  # the other researcher still contributed


def test_no_sources_gives_honest_answer_without_writer(search, fetch):
    llm = ScriptedLLM(subs=["Something nobody wrote about"])
    out = run(llm, "Unknowable?", search, fetch)
    assert out["draft"] == NO_SOURCES
    assert llm.count("You are the writer") == 0


def test_critic_follow_ups_trigger_more_research_then_rewrite(search, fetch):
    llm = ScriptedLLM(critiques=[
        {"ok": False, "issues": ["cost not covered"], "follow_ups": ["What does RAG cost?"]},
        {"ok": True, "issues": [], "follow_ups": []},
    ])
    out = run(llm, "Explain RAG", search, fetch)
    assert "What does RAG cost?" in search.queries
    assert any(s["url"] == "https://c.example/cost" for s in out["sources"])
    assert llm.count("You are the writer") == 2
    assert out["draft"].endswith("Revised.")
    assert out["critique"]["ok"] is True
    assert [t["step"] for t in out["trace"]][-2:] == ["write", "critique"]


def test_critic_without_follow_ups_sends_draft_back_to_writer(search, fetch):
    llm = ScriptedLLM(critiques=[
        {"ok": False, "issues": ["claim [1] unsupported"], "follow_ups": []},
        {"ok": True, "issues": [], "follow_ups": []},
    ])
    run(llm, "Explain RAG", search, fetch)
    assert len(search.queries) == 2  # no new research
    assert llm.count("You are the writer") == 2
    assert "claim [1] unsupported" in [c for c in llm.calls if c.startswith("You are the writer")][1]


def test_revision_loop_is_bounded(search, fetch):
    llm = ScriptedLLM(critiques=[{"ok": False, "issues": ["never happy"], "follow_ups": []}])
    out = run(llm, "Explain RAG", search, fetch, max_revisions=1)
    assert llm.count("You are the writer") == 2
    assert out["critique"]["ok"] is False


def test_already_researched_follow_ups_are_ignored(search, fetch):
    llm = ScriptedLLM(critiques=[
        {"ok": False, "issues": ["thin"], "follow_ups": ["What is RAG?"]},
        {"ok": True, "issues": [], "follow_ups": []},
    ])
    run(llm, "Explain RAG", search, fetch)
    assert search.queries.count("What is RAG?") == 1


def test_unparseable_plan_falls_back_to_original_question(search, fetch):
    class BadPlanner(ScriptedLLM):
        def invoke(self, prompt):
            if prompt.startswith("You lead"):
                return SimpleNamespace(content="sure! here are some ideas")
            return super().invoke(prompt)

    out = run(BadPlanner(), "What is RAG?", search, fetch)
    assert out["sub_questions"] == ["What is RAG?"]
    assert "no usable plan" in out["trace"][0]["detail"]


class BrokenCritic(ScriptedLLM):
    """The critic answers in prose for the first `bad` calls."""

    def __init__(self, bad, **kw):
        super().__init__(**kw)
        self.bad = bad

    def invoke(self, prompt):
        reply = super().invoke(prompt)
        if prompt.startswith("You are the critic") and self.count("You are the critic") <= self.bad:
            return SimpleNamespace(content="Looks fine to me!")
        return reply


def test_unreadable_critic_is_reported_as_unchecked_not_approved(search, fetch):
    out = run(BrokenCritic(bad=99), "Explain RAG", search, fetch)
    assert out["critique"]["ok"] is False and out["critique"]["checked"] is False
    assert "approved" not in out["trace"][-1]["detail"]
    assert "Not reviewed" in to_markdown(out)


def test_critic_gets_one_retry(search, fetch):
    out = run(BrokenCritic(bad=1), "Explain RAG", search, fetch)
    assert out["critique"]["ok"] is True


def test_the_string_false_is_not_an_approval(search, fetch):
    llm = ScriptedLLM(critiques=[{"ok": "false", "issues": ["claim [1] unsupported"], "follow_ups": []}])
    assert run(llm, "Explain RAG", search, fetch)["critique"]["ok"] is False


def test_uncited_figure_goes_back_to_the_writer_even_if_the_critic_approves(search, fetch):
    llm = ScriptedLLM(draft="RAG retrieves documents [1].\n- **Scale**: 97 million downloads per month.")
    out = run(llm, "Explain RAG", search, fetch)
    writer_calls = [c for c in llm.calls if c.startswith("You are the writer")]
    assert len(writer_calls) == 2 and "97 million downloads" in writer_calls[1]
    assert out["critique"]["ok"] is False
    assert "97 million downloads" in to_markdown(out)


def test_uncited_figures_ignores_headings_list_numbers_names_and_cited_lines():
    draft = ("# 2. How it works\n1. It uses GPT-4 and v2 of the API.\nReleased in 2024 [1].\n"
             "Grew 40% [2]. Then 3x more in 2026.")
    assert uncited_figures(draft) == ["Then 3x more in 2026"]


def test_merge_sources_skips_empty_notes():
    notes = [{"url": "u1", "title": "t", "facts": []}, {"url": "u2", "title": "t2", "facts": ["f", "f"]}]
    assert merge_sources(notes) == [{"id": 1, "url": "u2", "title": "t2", "facts": ["f"]}]


def test_parse_json_adds_a_closing_bracket_the_model_left_out():
    # gpt-oss-20b ends lists like this often; the plan is fine and used to be thrown away
    from researchcrew.llm import parse_json

    reply = '{"sub_questions": ["What is MCP?", "Why use \\"it\\" [now]?"}'
    assert parse_json(reply, None) == {"sub_questions": ["What is MCP?", 'Why use "it" [now]?']}
    assert parse_json('{"a": {"b": [1, 2}}', None) == {"a": {"b": [1, 2]}}
    assert parse_json('[{"a": 1}, {"a": 2}]', None) == [{"a": 1}, {"a": 2}]
    assert parse_json("no json here", "default") == "default"
    assert parse_json('{"a": tru}', "default") == "default"


def test_citations_in_gpt_oss_brackets_are_rewritten():
    from researchcrew.llm import plain_citations

    assert plain_citations("It carries **600 kg**\u202f【1】.") == "It carries **600 kg** [1]."
    assert plain_citations("Two sources【2†L3-L5】【3】 and [4].") == "Two sources [2] [3] and [4]."

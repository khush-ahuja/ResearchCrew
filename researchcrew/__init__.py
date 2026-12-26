"""ResearchCrew: a multi-agent research assistant built with LangGraph."""
from researchcrew.config import Settings


def research(question: str, settings: Settings | None = None, **kw) -> dict:
    """Runs the full crew with real web search. See tools.default_search for the engines used."""
    from researchcrew.graph import run
    from researchcrew.llm import get_llm
    from researchcrew.tools import HttpFetch, default_search

    return run(get_llm(settings or Settings()), question, default_search(), HttpFetch(), **kw)

# ResearchCrew

[![tests](https://github.com/khush-ahuja/ResearchCrew/actions/workflows/tests.yml/badge.svg)](https://github.com/khush-ahuja/ResearchCrew/actions/workflows/tests.yml) [![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://researchcrew-khush.streamlit.app)

**Try it live: [researchcrew-khush.streamlit.app](https://researchcrew-khush.streamlit.app)** (pick a sample question and watch each agent step as it runs)

A multi-agent research assistant built with **LangGraph**. Ask a question and a small team of agents answers it with a cited report:

- a **planner** splits the question into focused sub-questions
- **researchers** run in parallel, one per sub-question: they search the web, read the top pages and extract facts with their source URL
- a **writer** merges the notes, de-duplicates sources and writes a brief where every claim carries a `[n]` citation
- a **critic** checks the brief against the sources and either approves it, asks the writer to fix unsupported claims, or sends new sub-questions back to the researchers

Every step is traced (what it did and how long it took), so you can see how the answer was built.

```mermaid
flowchart LR
    Q([Question]) --> P[Planner]
    P -- "Send × N" --> R1[Researcher 1]
    P -- "Send × N" --> R2[Researcher 2]
    P -- "Send × N" --> R3[Researcher N]
    R1 & R2 & R3 --> W[Writer]
    W --> C{Critic}
    C -- approved --> E([Cited report])
    C -- "unsupported claims" --> W
    C -- "missing info: Send × follow-ups" --> R1
```

## Why it is built this way

| Design choice | Reason |
|---|---|
| Parallel researchers via LangGraph `Send` (map-reduce) | Sub-questions are independent, so they run at the same time; notes are combined with a list reducer |
| Facts are extracted per page, with the URL attached | The writer only sees facts that came from a real page, which makes citations checkable |
| Sources are de-duplicated and renumbered by first citation | Clean `[1] [2] [3]` order in the final report; citations to sources that don't exist are removed and flagged |
| Critic loop with a revision limit | Catches unsupported claims and gaps without risking an endless loop |
| Uncited figures are found by code | A sentence that states a number after its last citation goes back to the writer even if the critic approves it. The critic is an LLM and let figures like "97 million downloads per month" through uncited |
| An unreadable critic reply is not an approval | It gets one corrective retry, then the report says the draft was not reviewed. Earlier versions counted it as approved |
| No sources found → says so | It does not ask the model to answer from memory |
| Search has retries and fallbacks | Tavily (if a key is set), then DuckDuckGo, then Wikipedia, each retried with backoff. An empty result counts as a miss, because a blocked DuckDuckGo request returns no rows rather than an error |
| Search and fetch are plain interfaces | Offline fakes in tests |
| Failures are contained | A failed search or unreadable page is logged in the trace and the rest of the crew carries on (falls back to the search snippet) |

## Quick start

```bash
git clone https://github.com/khush-ahuja/ResearchCrew && cd ResearchCrew
pip install -r requirements.txt
cp .env.example .env          # add your Groq key, or set LLM_PROVIDER=ollama to run locally

python cli.py "How do vector databases differ from traditional databases?"
python cli.py "What is LoRA fine-tuning and when should I use it?" --out lora.md
streamlit run app.py          # watch each agent's step live
```

Use it from Python:

```python
from researchcrew import research
from researchcrew.report import to_markdown

print(to_markdown(research("What are the main approaches to evaluating RAG systems?")))
```

## Output

The report contains the brief with renumbered citations, a **Sources** list with only the sources actually cited, a warning if the critic still had concerns after the last revision, and a collapsible **Agent trace** in this format (illustrative timings):

```
- plan (0.6s): 3 sub-questions: ...
- research (4.1s): 'What is ...': read 3 pages, 11 facts
- research (3.8s): ...
- write (2.2s): 7 sources
- critique (1.1s): 1 issues, 1 follow-ups
- research (3.0s): ...
- write (2.4s): 9 sources, revised
- critique (0.9s): approved
```

## Real-web run

[`eval/run_eval.py`](eval/run_eval.py) runs ResearchCrew on 5 research questions against the live web (DuckDuckGo search, answer model `openai/gpt-oss-20b` on Groq), then has a separate model (`openai/gpt-oss-120b`) check every cited sentence against the facts the researcher extracted from the page it cites. That measures whether the writer stayed faithful to its notes. It does not re-check the notes against the page, so an extraction mistake would go unnoticed. Run it with [`eval_colab.ipynb`](eval_colab.ipynb). Results from 26 Nov 2026 ([raw](eval/results.json)):

| Question | Sources cited | Cited sentences | Supported by their source | Critic rewrites | Time |
|---|---|---|---|---|---|
| HNSW vs IVF vector indexes | 2 | 8 | 100% | 0 | 5 s |
| Approaches to evaluating LLM agents | 3 | 10 | 70% | 0 | 47 s |
| How mixture-of-experts models work | 6 | 9 | 78% | 1 | 167 s |
| What RAG is and how it fails | 0 | 0 | n/a | 0 | 3 s |
| How LoRA reduces fine-tuning cost | 0 | 0 | n/a | 0 | 2 s |

- **81.5% of cited sentences (22 of 27) were supported** by the facts extracted from their source (95% CI 63–92%, Wilson, and only 3 reports, so treat it as indicative); no citation pointed to a source that doesn't exist.
- **2 of 5 questions got no search results.** Keyless DuckDuckGo search often returns nothing to cloud IPs such as Colab's. ResearchCrew answered "no reliable sources found" instead of falling back to the model's memory, which is the intended behaviour, but it means search is the weakest link.
- The critic sent one report back for more research and a rewrite (the mixture-of-experts question), which is also why it took longest.

- **Planning mostly did not happen in this run.** In 4 of the 5 questions the crew worked from a single sub-question ([raw](eval/results.json), `sub_questions`). The likely cause, found a month later by printing the model's raw reply in the live demo's trace: `gpt-oss-20b` left out the `]` at the end of the list, so a valid plan failed to parse and the code quietly fell back to the original question. (The replies from this run were not saved, so it can't be confirmed for these exact questions.) The parser now adds missing brackets, and a reply that still can't be read gets one corrective retry and shows up in the trace.

**Changed since this run:** search now retries with backoff and falls back to other engines (`FallbackSearch` in [`tools.py`](researchcrew/tools.py)), uncited figures are sent back to the writer, and an unreadable critic reply no longer counts as approval. The numbers above are from before these changes and have not been rerun yet.

## Tests

```bash
pytest
```

30 offline tests use a scripted LLM, a fake search engine and a fake web, so they run in under a second with no API keys. They cover:

- one parallel researcher per sub-question
- URL de-duplication within and across researchers
- fallback to the search snippet when a page can't be read
- a failed search not crashing the run
- search retry, backoff and fallback order, and telling "nothing found" from "search is down"
- an honest "no sources" answer
- critic follow-ups triggering new research and a rewrite
- critic feedback reaching the writer
- JSON with a closing bracket missing, as the model really writes it
- an unreadable critic reply reported as "not reviewed", and the string `"false"` not counted as a yes
- uncited figures sent back to the writer over the critic's approval
- the revision loop staying bounded
- citation renumbering and removal of invented citations
- HTML cleaning
- the eval's pairing of each cited sentence with its sources

CI runs ruff and the tests on Python 3.10–3.12.

## Project layout

```
researchcrew/
  graph.py     LangGraph workflow: planner, parallel researchers, writer, critic
  prompts.py   one prompt per agent
  tools.py     web search (Tavily, DuckDuckGo, Wikipedia, with fallback) and page fetching
  report.py    citation renumbering, uncited-figure check and Markdown report
  llm.py       Groq / OpenAI / Ollama chat model + JSON parsing that repairs missing brackets
cli.py         command line
app.py         Streamlit UI with live agent steps
tests/         offline tests
```

## Tech

Python · LangGraph · LangChain · Groq / OpenAI / Ollama · Tavily / DuckDuckGo / Wikipedia search · httpx · BeautifulSoup · Streamlit · pytest · GitHub Actions

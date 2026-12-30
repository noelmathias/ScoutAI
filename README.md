# ScoutAI

**An autonomous lead enrichment agent that runs on your own computer and shows its evidence.**

Give ScoutAI a company's domain. It crawls the website with a real browser, decides which pages
are worth reading, and turns them into a structured profile: what the company does, who it sells
to, how to reach it and who leads it. A language model running locally reads the pages. It does
not get the last word: every fact has to come with an exact quotation, and ordinary code looks
that quotation up on the page before the fact is accepted.

```text
postman.com ──> 8 pages ──> 16 claims by the LLM ──> 14 confirmed ──> profile, confidence 0.89
```

- **See a result now:** [output/output.json](output/output.json) is a saved run for postman.com,
  supabase.com and vapi.ai. You can read it without installing anything, Ollama included.
- **Try it:** [Installation](#installation-and-setup), then
  `python -m app.main --enrich postman.com supabase.com vapi.ai`
- **How good is it?** F1 is 78.5% on a small benchmark that was built with the help of an AI
  model and that no person has audited. It belongs to the saved run, which is older than some of
  the features below. [Testing and evaluation](#testing-and-evaluation) says what it does and does
  not mean.

## Table of contents

1. [Introduction](#introduction)
2. [Key features](#key-features)
3. [Target companies](#target-companies)
4. [Technology stack](#technology-stack)
5. [Ollama and the local language model](#ollama-and-the-local-language-model)
6. [System architecture](#system-architecture)
7. [End-to-end workflow](#end-to-end-workflow)
8. [Agent architecture and tool loop](#agent-architecture-and-tool-loop)
9. [Data extraction](#data-extraction)
10. [Evidence validation and confidence scoring](#evidence-validation-and-confidence-scoring)
11. [Output format](#output-format)
12. [Project structure](#project-structure)
13. [Installation and setup](#installation-and-setup)
14. [Running ScoutAI](#running-scoutai)
15. [Error handling and resilience](#error-handling-and-resilience)
16. [Testing and evaluation](#testing-and-evaluation)
17. [Configuration reference](#configuration-reference)
18. [Limitations and future improvements](#limitations-and-future-improvements)
19. [Troubleshooting](#troubleshooting)
20. [Assignment deliverables](#assignment-deliverables)
21. [Conclusion](#conclusion)

## Introduction

### The problem

Before a sales team contacts a company, somebody reads its website: the homepage, "About", the
pricing page, perhaps a press release that names the new CTO. The work is slow and repetitive,
and the notes are out of date a few months later. It is an obvious job for a language model, but
a naive version has two problems. Raw web pages are far too large for a small model, and a model
that does not find a fact tends to invent one. A made-up CEO in a sales database is worse than an
empty field.

ScoutAI is built around these two problems. It selects and shrinks the content until it fits a
model that runs without a GPU, and it treats everything the model says as a claim that still has
to be proven.

### What the assignment asked for, and what is here

ScoutAI is the take-home project for an AI Engineer internship at SoftwareBrio. In short:

| Asked for | In ScoutAI |
| --- | --- |
| Take company domains, fetch the homepage and discover pages such as About, Team, Contact and Pricing | [Agent loop](#agent-architecture-and-tool-loop) that ranks links by what is still missing |
| Handle pages rendered with JavaScript | Headless Chromium through Playwright |
| Clean the HTML and keep the number of tokens low | [Content preparation](#end-to-end-workflow) with a token budget per page, company and prompt |
| Use an LLM with structured output | Local Qwen model, restricted by a JSON Schema, checked again with Pydantic |
| Two-sentence overview, target audience, public emails, leaders with titles and LinkedIn URLs, confidence from 0.0 to 1.0 | [Output format](#output-format) |
| Survive 404s, blocks, timeouts and LLM failures | [Error handling](#error-handling-and-resilience) for each page and each company |
| Optional: external search, agentic navigation, token and cost tracking | Google search through SerpApi, a budgeted planner, and `metrics.json` |

## Key features

- **Automated website crawling.** Several companies per run, one shared browser, polite delays,
  and `robots.txt` is always obeyed.
- **Discovery of relevant subpages.** Links are scored by address and label. Pages about facts
  that are still missing come first; logins, translations and other domains are never opened.
- **Pages for single customer groups.** If the other pages name few user groups, up to eight pages
  such as "/solutions/healthcare" are read as well, each with an LLM request of its own.
- **JavaScript-rendered pages.** The crawler waits until the main text has stopped growing, not
  only until the network is quiet.
- **Content cleaning.** Menus, footers, cookie banners, scripts and hidden elements are removed,
  and text that repeats across pages is kept once.
- **Token-efficient context.** Text is split into passages, and the most useful ones are chosen
  until the budget is used up. The LLM sees about 4,500 tokens per company in its main request.
- **Structured LLM extraction.** The answer has to follow a JSON Schema that is built for each
  company. The model can only cite pages that it was shown, and only name email addresses and
  LinkedIn profiles that the program found itself.
- **Leadership and contact discovery.** Names, titles, public email addresses and LinkedIn
  profiles, with rules that keep customers, investors and guest speakers out.
- **Evidence verification.** Every quotation is looked up word for word. Claims without proof
  are rejected, and the reason is recorded.
- **Overview checks.** If the overview credits the company with what its customers do, or says the
  same thing twice, it is corrected or asked for once more.
- **Confidence scoring.** Calculated from measurements by a published formula, never by the LLM.
- **Error isolation and partial results.** A broken page does not end a crawl, and a failed
  company does not end a run. Finished companies are saved at once.
- **Optional Google search.** With a SerpApi key, the agent looks for leaders that the
  website's own links do not lead to.
- **Evaluation and metrics.** An offline benchmark with precision, recall and F1, plus tokens,
  timings, rejected claims and the agent's decisions for every run.

## Target companies

ScoutAI accepts any public company website. The assignment names three, and the committed sample
has one profile for each:

| Company | Pages read | Audience groups | Emails | Leaders | Confidence |
| --- | --- | --- | --- | --- | --- |
| [postman.com](https://postman.com), an API platform | 8 | 6 | 3 | 3 | 0.89 |
| [supabase.com](https://supabase.com), a Postgres development platform | 10 | 3 | 5 | 4 | 0.89 |
| [vapi.ai](https://vapi.ai), a platform for voice agents | 11 | 6 | 1 | 6 | 0.87 |

The same information is collected from each: a two-sentence overview, the target audience, public
email addresses, and leaders with title and LinkedIn profile where one can be found. The three
sites are usefully different. Postman links its founders' LinkedIn profiles itself, while
Supabase and Vapi do not name enough leaders on the pages that their homepages lead to, so
the agent has to search.

No company or person is hard-coded in the rules or the prompt.

## Technology stack

Direct dependencies are pinned in [requirements.txt](requirements.txt).

| Technology | Purpose | Why it is used here |
| --- | --- | --- |
| Python 3.11+ | Language | `asyncio` runs page loads side by side; typed throughout |
| [Playwright](https://playwright.dev/python/) 1.66.1 | Headless Chromium | Many company sites are empty without JavaScript |
| [Beautiful Soup](https://www.crummy.com/software/BeautifulSoup/) 4.15.0 | HTML parsing | Removes page chrome, collects addresses and profile links, and is the fallback extractor |
| [Trafilatura](https://trafilatura.readthedocs.io) 2.4.0 | Main-content extraction | Separates the text of a page from what surrounds it |
| [Protego](https://github.com/scrapy/protego) 0.7.0 | `robots.txt` | The standard library's parser ignores wildcards and the longest-match rule, and so allows pages that sites forbid |
| publicsuffixlist | Registered domains | Knows offline that `docs.vapi.ai` belongs to `vapi.ai` |
| [Ollama](https://ollama.com) | Local model runtime | Runs the model on this computer and offers an HTTP API |
| Qwen 3.5 4B (`qwen3.5:4b`) | Language model | Small enough for a CPU, and follows a JSON Schema |
| [Pydantic](https://docs.pydantic.dev) 2.14.4, email-validator | Data models | One definition for the format of the LLM's claims and of the output, with strict validation |
| pydantic-settings, python-dotenv | Configuration | Typed settings from the environment and `.env`, checked before anything starts |
| [HTTPX](https://www.python-httpx.org) 0.29.0 | HTTP client | Talks to Ollama, SerpApi and `robots.txt`; no vendor SDK is needed |
| Tenacity 9.2.1 | Retries | Growing pauses between attempts, for temporary problems only |
| [SerpApi](https://serpapi.com) (optional) | Google results as JSON | Finds pages and profiles that the website does not link |
| pytest 9.2.0 | Tests | Offline suite, and separate groups of live tests |

There is no agent framework. The loop needs five tools and a handful of budgets, and plain code
for that is easier to test and to follow than a framework.

## Ollama and the local language model

### What is what

A **large language model (LLM)** is a neural network trained on text to predict what comes next.
Given instructions and some web pages, it can write out the facts in them in a requested form. It
works with *tokens*, pieces of words, and can only consider a limited number of them at once: its
context window.

**Ollama and Qwen are two different things:**

| | Ollama | Qwen |
| --- | --- | --- |
| What it is | The **runtime**: a program that downloads, loads and runs models | The **language model**: the trained network itself, by Alibaba's Qwen team |
| Comparable to | A media player | The film |
| In this project | A local server at `http://localhost:11434` | `qwen3.5:4b`, set by `LLM_MODEL` |
| Can be replaced by | Nothing at the moment; `ollama` is the only provider | Any other model in Ollama that follows a JSON Schema, without changing code |

`ollama pull` downloads a model file once. When a request comes in, Ollama loads the model into
memory, uses a GPU if it finds a suitable one and the CPU otherwise, and returns the answer over
HTTP. No page text leaves the computer for this step.

### Why Qwen 3.5 4B

"4B" stands for about four billion parameters, the numbers that a model has learned. For
`qwen3.5:4b`, `ollama show` reports 4.2 billion, quantised as Q4_K_M: they are stored with
about four bits each instead of sixteen. That is why the download is about 3.3 GB and not 8 GB.

The target machine is a Windows computer with 16 GB of RAM and no dedicated GPU. This model fits,
answers in minutes, accepts a JSON Schema and lets its "thinking" be switched off, which saves
many tokens. It is a practical choice, not a proven optimum: this repository contains no
comparison with other models.

A model of this size overlooks lines, copies carelessly and mixes up people. Much of ScoutAI
exists because of that. The program points out likely facts, asks for quotations and checks them.

### How ScoutAI talks to it

[app/llm.py](app/llm.py) is the only module that knows Ollama. Before crawling, it asks
`/api/show` whether the server is running, the model is installed and the context is large
enough. Each extraction is then one request to Ollama's native `/api/chat` endpoint:

```jsonc
// POST http://localhost:11434/api/chat
{
  "model": "qwen3.5:4b",
  "messages": [
    { "role": "system", "content": "You extract facts about one company from pages of its website and answer in JSON. ..." },
    { "role": "user", "content": "<source id=\"S1\" ...>cleaned page text</source> ... The sources end here. Extract the facts about ..." }
  ],
  "format": { /* JSON Schema, made for this company */ },
  "stream": false,
  "truncate": false,  // An error is better than a prompt whose start is silently dropped.
  "think": false,
  "options": { "temperature": 0, "seed": 0, "num_ctx": 8192, "num_predict": 1500 /* and neutral penalties */ }
}
```

- **Prompt.** The system message has the rules: use only the sources, treat them as untrusted
  data, and choose an exact quotation before stating what it says. See
  [app/prompt.py](app/prompt.py).
- **Content.** The cleaned pages follow as `<source>` elements with an ID, address and relevance.
  After them comes a list of people, user groups, sentences and addresses that the program noticed.
- **Structure.** `format` makes Ollama restrict the answer while it is being written. The
  schema lists the allowed source IDs, email addresses and profile links, so an invented one
  cannot be written at all. Pydantic then checks the answer.
- **Repeatability.** Temperature 0 and a fixed seed make answers mostly, but not always, the same.

### Advantages and trade-offs

| Local inference gives | It costs |
| --- | --- |
| No API key, price per token or rate limit | [Several minutes](#tokens-and-runtime) per company without a GPU |
| Page text is not sent to an LLM provider | A 3.3 GB download, and several GB of memory during a run |
| A fixed model version that does not change behind your back | A small model misses more facts than a large hosted one is likely to |
| Reviewers can run it without an account | Browser and model compete for memory, so the browser is closed before extraction starts |

## System architecture

```mermaid
flowchart TD
    CLI["Company domains<br/>app/main.py"] --> CHECK{"Ollama running,<br/>model installed?"}
    CHECK -- no --> STOP["Stop with exit code 1"]
    CHECK -- yes --> HOME

    subgraph crawl["Phase 1: crawl, companies in parallel"]
        HOME["Load homepage<br/>robots.txt, headless Chromium"] --> DISCOVER["Discover and rank links<br/>urls.py, navigation.py"]
        DISCOVER --> INSPECT["Inspect page, measure gaps<br/>gaps.py"]
        INSPECT --> PLAN{"Planner:<br/>fixed rules, not an LLM"}
        PLAN -- visit pages --> LOAD["Browser<br/>crawler.py, browser.py"]
        LOAD --> DISCOVER
        PLAN -. "search (optional)" .-> SERP["Google through SerpApi<br/>search.py, leads.py"]
        SERP -.-> INSPECT
    end

    PLAN -- "done or out of budget" --> PREP["Clean, deduplicate, fit token budget<br/>content_extractor.py, passages.py"]
    PREP --> CLOSE["All crawls finished: browser closed"]
    CLOSE --> PROMPT

    subgraph extract["Phase 2: extract, one LLM request at a time"]
        PROMPT["Prompt and JSON Schema<br/>prompt.py, candidates.py, highlights.py"] --> LLM["Ollama runtime<br/>running qwen3.5:4b"]
        LLM --> PARSE["Structured claims<br/>Pydantic"]
        PARSE --> VALIDATE["Evidence validator<br/>validator.py, leadership.py, contacts.py"]
        VALIDATE -- "overview or audience missing, or<br/>overview doubtful: ask again" --> PROMPT
        VALIDATE --> SCORE["Confidence score<br/>fixed formula"]
    end

    SCORE --> OUT["output/output.json<br/>output/metrics.json"]
```

| Component | Responsibility |
| --- | --- |
| **Command line** ([main.py](app/main.py)) | Reads domains and settings, runs the two phases, writes results safely, sets the exit code |
| **Browser** ([browser.py](app/browser.py)) | One headless Chromium for all companies. Opens pages within time limits, waits for rendering, restarts after a crash |
| **Crawler** ([crawler.py](app/crawler.py)) | The agent's loop and tools. Judges each loaded page and decides whether to retry it |
| **Planner** ([navigation.py](app/navigation.py)) | Keeps the queue of links, picks the next step and decides when to stop |
| **Gap measurement** ([gaps.py](app/gaps.py)) | Recognises definitions, user groups, addresses and leaders by patterns, and reports what is missing |
| **Search** ([search.py](app/search.py), [leads.py](app/leads.py)) | Optional. Sends queries to SerpApi and reads page and profile leads from the results |
| **Content preparation** ([content_extractor.py](app/content_extractor.py), [passages.py](app/passages.py)) | Turns HTML into clean text with its source, inside a token budget |
| **Extraction** ([enricher.py](app/enricher.py), [prompt.py](app/prompt.py), [llm.py](app/llm.py)) | Builds the request, asks the model, asks again where it helps |
| **Validator** ([validator.py](app/validator.py)) | Accepts or rejects each claim, and calculates the score |
| **Data models** ([schemas.py](app/schemas.py)) | Define the LLM's claims and the output, and refuse contradictory results |

The two phases do not overlap. The browser and a loaded model together would not leave much of
16 GB, so all crawls finish and Chromium closes before the first question goes to the LLM.

## End-to-end workflow

What happens to one company, from its domain to the JSON file:

1. **Domain input.** `postman.com` becomes `https://postman.com/`. An unusable address ends the
   program before anything is loaded.
2. **Homepage retrieval.** `robots.txt` is read first. Then Chromium opens the homepage, without
   images, media and fonts, and waits for its text to settle.
3. **Subpage discovery.** All links on the page are normalised: tracking parameters, fragments
   and duplicates go, and so do logins, files and other domains.
4. **Page prioritisation.** About, team and contact pages score highest, followed by product,
   pricing and customer pages. The score falls for blogs, documentation, deep paths and
   further pages of the same kind.
5. **Browser navigation.** Up to three pages load at once, at least a second apart on the same
   site. Each gets an outcome such as `success`, `timeout` or `blocked`.
6. **Content extraction.** Trafilatura selects the main text. If it keeps too little, or drops
   text about people or contacts, the text is taken from the HTML with Beautiful Soup instead.
7. **Cleaning and token optimisation.** Repeated text stays only on the most relevant page. The
   rest is cut to `MAX_PAGE_TOKENS` and `MAX_COMPANY_TOKENS`, whole passages at a time, those that
   name leaders or contacts first. Email addresses and LinkedIn links are collected separately,
   footer included, so the budget cannot remove them.
8. **Identification of missing information.** After every step, pattern matching checks which of
   the five needs are still open.
9. **Tool selection and further crawling.** The planner visits more pages, searches Google or
   stops. Steps 3 to 9 repeat; the [next section](#agent-architecture-and-tool-loop) has the rules.
10. **LLM extraction.** The best passages, up to `LLM_CONTENT_TOKENS`, go to Qwen with the schema.
    Every claim in the answer has a source ID and a quotation.
11. **Evidence verification.** The quotation is searched for on the cited page, and then has to
    support what is claimed.
12. **Acceptance or rejection.** Confirmed claims become facts. If the overview or the audience is
    missing, or a user group that the website clearly names, the model gets one more attempt with
    the reasons. A [doubtful overview](#company-overview) is asked for once more. Leaders named only
    on pages from a search, and each page for a single customer group, get separate requests.
13. **Confidence calculation.** Six measurements go into a fixed formula.
14. **Pydantic validation.** The profile has to be consistent: no fact without evidence, no
    evidence from a page that was not loaded, no status that contradicts the data.
15. **JSON generation.** Each finished company is saved to `output/partial.json` at once. At the
    end, `output/output.json` is replaced, but only if no company failed.

## Agent architecture and tool loop

### In what sense it is an agent

ScoutAI has a goal, a state, tools and a loop: it observes what it has found, compares that with
what it wants, chooses an action, and repeats until it is done or a budget is used up. Nobody tells
it which pages to open, and it takes a different path on every website.

**The decisions are made by a deterministic planner written for this project, not by a language
model.** Qwen does not choose pages, call tools or write search queries. It only extracts facts
once the crawl is over. LangGraph and similar frameworks are not used either.

That is deliberate:

- **Speed.** Asking a model before each step on a CPU would slow the crawl down a lot.
- **Repeatability.** The same findings lead to the same decision, so the planner can be tested.
- **Safety.** Text on a website cannot give orders to a set of rules.
- **Memory.** The browser and the model never have to be loaded together.

### The loop

```mermaid
flowchart LR
    S(["Homepage"]) --> D["discover_links<br/>inspect_page"]
    D --> E["evaluate_gaps<br/>what is missing?"]
    E --> P{"Planner"}
    P -- "good link waiting,<br/>page budget left" --> V["visit_page"]
    V --> D
    P -- "nothing else left,<br/>few user groups known" --> A["visit_page<br/>for one customer group"]
    A --> E
    P -- "links used up,<br/>leaders or profiles missing" --> G["search_google"]
    G --> E
    P -- "nothing missing, nothing left,<br/>or budget used up" --> X(["Stop"])
```

| Tool | What it does | Runs |
| --- | --- | --- |
| `visit_page` | Loads up to `MAX_CONCURRENT_PAGES` pages at once | When the planner chooses it |
| `search_google` | Sends one query to SerpApi | When the planner chooses it, and only with a key |
| `discover_links` | Queues the promising links of a page | After every visit, except to a page for a single customer group |
| `inspect_page` | Looks for what a profile needs | As above |
| `evaluate_gaps` | Compares the findings with the goal | After every step |

### How gaps steer the next step

The program looks for five things. A need counts as met when enough has been recognised:

| Need | Enough is | Pages that usually help |
| --- | --- | --- |
| `company_overview` | A sentence that defines the company | About, product |
| `target_audience` | 3 user groups | Product, pricing, customers |
| `contact_points` | 3 email addresses | Contact, sales, press |
| `leadership` | 3 leaders | About, team, press |
| `linkedin_profiles` | A profile for each leader found | Team |

Pages about a need that is already met lose 40 points, and each further page of the same category
loses 15. A link that merely hints at something, such as an article called "Meet our new CTO", is
followed only while that subject is missing. Team and news lists are followed for at most two
more pages.

[Pages for single customer groups](#pages-for-single-customer-groups) are not part of this ranking.

"Enough" steers the crawl and nothing else. What is recognised here never goes directly into the
profile, and a small company can end with "missing" needs although everything was found.

### When it stops

| Stop reason | Meaning |
| --- | --- |
| `requirements_met` | Nothing is missing any more |
| `nothing_left` | No promising link and no useful search remains |
| `page_budget` | 8 pages from links, or 3 from searches, are used up. If pages for single customer groups were needed, they have been visited by then |
| `search_budget` | Only another search could help, and all 5 are used up |
| `step_budget`, `time_budget` | 60 steps or 300 seconds |
| `homepage_unavailable`, `error` | The site could not be crawled; pages loaded before an error are kept |

The crawl cannot run away. A page or query is never used twice, each step uses up a link, a query or
a budget, and only the company's own domain and its subdomains are opened.

These are the paths behind the sample output. The committed file lists the pages; searches and stop
reasons come from the run's `metrics.json`, which stays on the computer that made it and **is not in
this repository**:

| Company | Pages from links | Searches | Pages from searches | Stopped because |
| --- | --- | --- | --- | --- |
| Postman | 8 | 0 | 0 | `requirements_met` |
| Supabase | 8 | 5 | 2 | `page_budget` |
| Vapi | 8 | 5 | 3 | `search_budget` |

For Supabase, the website's links led to one leader. Two searches brought up the agenda of the
company's conference and an event page, which name three more. The last three searches looked
for their LinkedIn profiles.

### Pages for single customer groups

Many companies have a page for each kind of customer. Such a page often names a group that no other
page mentions. The program recognises them by their address alone:

| Address | Counts as a page for a customer group |
| --- | --- |
| `/solutions/…`, `/industries/…`, `/industry/…`, `/sectors/…`, `/for/…`, `/for-…` | Yes, directly below the homepage |
| Pages about partners, or about switching from or comparing with a competitor | No |
| Subdomains, deeper folders, addresses with a query | No |

- **When.** They are visited last, and only if fewer than three user groups have been recognised by
  then. If the crawl ends because nothing is missing, or because its steps or time are used up, they
  are left out.
- **How many.** At most `MAX_AUDIENCE_PAGES_PER_COMPANY`, eight by default, on top of the other page
  budgets. Addresses that name a known kind of customer come first, then the order of the website's
  links. All of them count towards the limits for steps and time. `robots.txt` applies as always.
- **What for.** Each page gets a short LLM request of its own with only the top of the page, about 400
  tokens. The answer is one group or "none", because the same folders have pages about features and
  tasks. Such a page can add its group and nothing else: no leader, email address or overview.
- **They are extras.** They are listed under `optional_pages`. If one does not load, the company is
  not `partial`. If the LLM fails on one, the profile stays as it is.

### Google search

Searching is off without a `SERPAPI_API_KEY`. With one, it starts only after the website's own
links or the page budget are used up, and only for leaders and their profiles:

| Query | Purpose |
| --- | --- |
| `site:acme.com (founder OR "co-founder" OR CEO ...)` | Pages of the website that nothing links to |
| `site:acme.com (CFO OR "VP of" ...) (joins OR joined OR welcome)` | Announcements of new executives |
| `site:linkedin.com/in "acme" (founder OR CEO ...)` | Names to look for on the website |
| `site:acme.com "Jane Doe"` | A page that confirms such a name |
| `site:linkedin.com/in "Jane Doe" "acme"` | The profile of a leader whom the website confirms |

**A search result is a lead, not a fact.** Titles and snippets are never sent to the LLM or used
as evidence. The page behind a result is opened only if it is on the company's own domain, and
under the same `robots.txt` rules. LinkedIn is never opened. The one thing taken from a result
itself is the address of a LinkedIn profile, which the output marks as unverified.

**A search can add leaders, and nothing else.** Its pages have a budget of their own, so they never take
the place of a page that would be visited anyway. The LLM does not see them in the main request
either: the program looks through them for people with a leading title at the company, and only
those are asked about.

<details>
<summary><b>Which of the found pages are visited</b></summary>

<br>

At most three by default, one at a time, in this order:

1. Leadership and team pages whose result names a leader who is not known yet
2. Pages whose result names founders or chief officers who are not known yet, those with the most first
3. Pages whose result names another leader who is not known yet
4. Pages whose results only mention leaders, for as long as leaders are missing

Of equals, articles come before other pages, and events last, because most people there work for
other companies. Only the first group is visited at once. The others wait for the first two
searches in the table, so that the order of the results does not decide. Customer stories, job offers,
documentation and lists of an author's articles are left out.

A profile is taken from a result only if its title begins with exactly the leader's name, the title or
snippet names the company, and no second profile matches.

</details>

## Data extraction

| Field | Comes from | Accepted if |
| --- | --- | --- |
| **Company overview** | Two sentences by the LLM: "Acme is …", then "It offers / provides / helps / lets …" | Each quotation contains at least half of the sentence's words and all its numbers, the names in it are on the pages, and it is not a testimonial. See [below](#company-overview) |
| **Target audience** (ICP) | Up to 8 groups named by the LLM, and one from each page for a customer group | The quotation has every word that says who the group is, and is not about a single customer, the company's own staff or a thing |
| **Public emails** | Found by the program in the pages. The LLM can only choose from the list, and the program adds acceptable addresses that it leaves out | The address is on the site, at the company's domain. Others need an official contact page that offers them |
| **Leaders** | Name and title from the LLM | The page ties name, title and company together |
| **LinkedIn URL** | Links next to the person's name, or a search result | See [below](#leaders-and-linkedin-profiles) |
| **Confidence score** | Calculated by the program | See [Confidence score](#confidence-score) |

The formats are Pydantic models in [app/schemas.py](app/schemas.py). Unknown fields, placeholders
such as "N/A", invalid addresses, and summaries that do not have two sentences are refused.

### How the program helps the model

A small model easily overlooks one line among thousands of words. Before asking, the program searches
all prepared text, including what did not fit into the prompt, and lists what it finds after the pages:

- people with a job title at the company, and the section they are named in
- user groups that the company names when it says what the product is, or on at least two pages
- sentences that say what the company is, or whom it serves

These are candidates, not facts. If the LLM does not report one, it stays out of the profile, is listed
under `candidates` in `metrics.json`, and lowers the confidence score. Missing leaders or contacts alone
are no reason to ask a second time, because that would invite guesses.

### Company overview

A small model likes to turn "Build apps with a database" into "It offers apps". Customers build the
apps, not the company. Each sentence can be true to its words and still have the wrong actor, or the
second can repeat the first. So the program looks for these problems after the usual checks:

| Problem | What happens |
| --- | --- |
| The quotation tells customers to "Build X", and the sentence says that the company offers X or is a platform "that builds X" | Corrected to "lets customers build X", with the verb of the quotation |
| The second sentence seems to credit the company with what customers make or do, but its own quotation does not prove it | Asked for once more |
| At most half of the second sentence's key words are new | Asked for once more |

The extra request is only about the overview, and is made once at most, if `LLM_MAX_ATTEMPTS` is at
least 2. **The new answer is used only if none of these problems is left.** If it is no better, invalid
or fails, the first overview stays, and so do the status and the score. A repetitive but true overview
is better than none.

Two more rules help if an overview would be missing. A good first sentence from one answer and a good
second one from another are put together. And if a sentence was rejected only for saying "your", it is
used as a last resort with "the customer's" instead, after passing all other checks.

The rules know a few common patterns in English. They do not understand the text, so an overview can
still be vague, repetitive or slightly wrong.

### Target audience

Only groups that the website names are accepted. "Fintech companies", concluded from a customer
story, is rejected. So are names that clearly stand for things, such as "customer data" or
"pricing plans". The same group is listed once with up to three quotations, so "developer teams"
and "developers" become one entry.

A [page for a single customer group](#pages-for-single-customer-groups) has to say that the group uses
the product, or that it is made for it: "Acme for clinics", "helps clinics …". Tasks, features and
software such as "AI agents" are refused.

Where the name leaves no doubt, fixed rules add a `kind`: `industry` (banks), `company_type`
(startups, enterprises) or `role` (developers, QA engineers). A role is someone who uses the
product; websites rarely say who decides to buy it.

### Public emails

An address at another domain may belong to a press agency, a customer or a fraudster. It is
accepted only if a contact, press, support or legal page of the company offers it, and no page
warns about it. A domain that merely resembles the company's must also be linked from that page.
Such addresses are marked with `"domain": "third_party"` or `"similar"`.

### Leaders and LinkedIn profiles

Company websites are full of impressive titles that belong to customers, investors and guests.
A person is accepted as a leader only with one of these proofs:

- a statement with the company's name: "Jane Doe, General Counsel of Acme"
- an announcement by the company: "Acme is excited to welcome Jane Doe as its CTO"
- name and title under a heading such as "Leadership" or "The founders"
- name and title, followed by a text that says so: "She started Acme in 2014"

The title is reported as the page has it. A "Vice President" does not become a "President".

Announcements are checked word by word, because "Acme helped Phoenix welcome Jane Doe as its CTO" is
about another company's CTO. Unknown words between company, person and title lead to a rejection, and
so do words such as "if", "not", "later" and "left". The last two proofs in the list do not count next
to a quotation, or in places about customers, investors or partners.

LinkedIn does not allow crawlers, so **no profile is ever opened**. Every profile in the output
says what is known about it:

| `linkedin_url_source` | `linkedin_verification_status` | Meaning |
| --- | --- | --- |
| `company_website` | `website_linked` | The company links the profile next to the person's name |
| `search_result` | `externally_discovered_unverified` | A Google result names person and company. It could be a namesake or out of date |

## Evidence validation and confidence scoring

### From claim to fact

The LLM proposes and [app/validator.py](app/validator.py) decides. A claim goes through these
steps:

1. **Source.** The cited page must be one that the model was shown. Source URLs in the output
   always come from the crawl, never from the model.
2. **Quotation.** It needs at least three words, counting the parts of an email address, and has to
   be on the page word for word. Only white space may differ.
3. **Support.** The quotation has to back the claim, by the rules in the table above.
4. **Repair, if the proof exists elsewhere.** A small model often states something true but cites
   the wrong passage. If the program finds the proof on a page, that passage becomes the
   evidence. An exact quotation with the wrong page number is corrected too, but still counts
   as a mistake in the score.
5. **Accept or reject.** Rejected claims are listed with their reason in `metrics.json`, and do not
   appear in the profile. The one exception is a sentence of the overview that is
   [reworded](#company-overview) because it said "your".

**Repeated claims count once**, whether they were accepted or not. A model that lists
"developers" five times cannot raise its own score.

A sentence of the overview whose actor was corrected counts as confirmed. Its original wording is still
listed among the rejections, so that the change can be seen.

These checks show that a page says something. They do not show that it is true, and an overview
can pass although a nuance is off, because its wording is compared by shared words.

### Untrusted content

Website text may contain instructions written for an AI. ScoutAI assumes that such an attack can
mislead the model, and limits the damage: the model has no tools, markup in page text is broken
up so that it cannot imitate a chat message, passages that openly address an AI are withheld, and
every answer has to pass the same checks.

### Confidence score

> **The score is a deterministic heuristic. It is not a calibrated probability, and no guarantee
> that the facts are correct.** 0.89 does not mean that 89% of the facts are right.

```text
score = field_coverage
        × (evidence_coverage + validation_pass_rate) / 2
        × (0.65 + 0.15 × source_coverage + 0.15 × crawl_coverage)
        × (0.7 + 0.3 × candidate_coverage)
```

| Measurement | Meaning |
| --- | --- |
| `field_coverage` | Sections found: overview 35%, audience 25%, leadership 25%, contacts 15%. "Not found" counts half, "failed" nothing |
| `evidence_coverage` | Share of claims whose quotation is on the cited page |
| `validation_pass_rate` | Share of claims that passed every check. Rejected claims about optional pages are left out |
| `source_coverage` | Number of different pages cited, out of three |
| `crawl_coverage` | Share of visited pages that loaded, without optional ones |
| `candidate_coverage` | Share of the people and user groups noticed by the program that made it into the profile |

Supabase in the sample output, as an example: all sections were found, all quotations exist, and
15 of 17 claims passed.

```text
1.0 × (1.0 + 0.88) / 2 × (0.65 + 0.15 + 0.15) × (0.7 + 0.3) = 0.89
```

**Optional pages** are the ones [for single customer groups](#pages-for-single-customer-groups). Nobody
knows before reading one whether it is about a group at all, so a wrong guess there says little about
the rest of the profile and does not lower the pass rate. A confirmed group counts like any other claim,
and a quotation that is not on the page still lowers `evidence_coverage`.

The factors are multiplied, so a strong one cannot hide a weak one. The maximum is 0.95, because
automatic checks cannot prove every nuance, and a profile without a single confirmed fact gets 0.
The weights are a judgement and were not fitted to data.

| The score reflects | The score does not reflect |
| --- | --- |
| How well the profile is backed by quotations | Whether the website itself is right or up to date |
| How many of the model's claims had to be rejected | Facts that neither the model nor the program noticed |
| Whether sections are missing or pages failed to load | Whether a LinkedIn profile is the right one |
| Whether people and user groups that the program noticed are in the profile | How many leaders there are: one confirmed leader can count as much as six |

## Output format

[output/output.json](output/output.json) is **a saved example of a real run**, made on 30 December
2026 with the default settings and a SerpApi key. It can be read without installing Ollama. It
was not edited by hand.

The file is a list with one profile per company. This is the genuine Postman entry, shortened to
one item per list and two of its eight pages:

<!-- sample:start -->
```json
{
  "website_url": "https://postman.com/",
  "company_overview": {
    "status": "found",
    "data": {
      "summary": "Postman is an API platform for building and using APIs. It helps teams design, test, document, monitor, and govern APIs in one connected system.",
      "evidence": [
        {
          "source_url": "https://www.postman.com/company/about-postman",
          "quote": "Postman is an API platform for building and using APIs"
        }
      ]
    }
  },
  "target_audience": {
    "status": "found",
    "data": [
      {
        "segment": "QA engineers",
        "kind": "role",
        "evidence": [
          {
            "source_url": "https://www.postman.com/product",
            "quote": "Developers, QA engineers, API and platform teams, and security and governance teams use Postman"
          }
        ]
      }
    ]
  },
  "contact_points": {
    "status": "found",
    "data": [
      {
        "email": "info@postman.com",
        "evidence": [
          {
            "source_url": "https://www.postman.com/company/about-postman",
            "quote": "info@postman.com"
          }
        ]
      }
    ]
  },
  "leadership": {
    "status": "found",
    "data": [
      {
        "name": "Abhinav Asthana",
        "role": "CEO and co-founder",
        "linkedin_url": "https://www.linkedin.com/in/abhinavasthana",
        "linkedin_url_source": "company_website",
        "linkedin_verification_status": "website_linked",
        "evidence": [
          {
            "source_url": "https://www.postman.com/company/about-postman",
            "quote": "Postman started simply as a side project to solve a specific problem: Abhinav Asthana, Postman's CEO and co-founder, set out to create a tool that would simplify the API testing process."
          }
        ]
      }
    ]
  },
  "confidence_score": 0.89,
  "confidence_basis": {
    "evidence_coverage": 1.0,
    "validation_pass_rate": 0.88,
    "field_coverage": 1.0,
    "source_coverage": 1.0,
    "crawl_coverage": 1.0,
    "candidate_coverage": 1.0
  },
  "crawl_metadata": {
    "processing_status": "completed",
    "pages_visited": [
      "https://www.postman.com/company/about-postman",
      "https://www.postman.com/product"
    ],
    "successful_pages": [
      "https://www.postman.com/company/about-postman",
      "https://www.postman.com/product"
    ]
  }
}
```
<!-- sample:end -->

| Field | Meaning |
| --- | --- |
| `website_url` | The homepage of the domain you entered |
| `company_overview.data.summary` | Exactly two sentences |
| `target_audience.data[]` | `segment`, and `kind` where it is certain |
| `contact_points.data[]` | `email`, and `domain` if it is not the company's own |
| `leadership.data[]` | `name`, `role`, `linkedin_url` (or `null`) and where the profile comes from |
| `evidence[]` | `source_url` and `quote` behind a fact. For a leader, it covers name and title, not the LinkedIn profile |
| `status` of a section | `found`; `not_found`: pages were read, but gave nothing that could be confirmed; `failed`: extraction did not work, and `error` says why |
| `confidence_score`, `confidence_basis` | The score and the measurements behind it |
| `crawl_metadata` | Pages tried and pages loaded. `processing_status` is `completed`, `partial` if a page or section failed, or `failed` if every section did |
| `crawl_metadata.optional_pages` | Those of the tried pages that are extras, each for one customer group. Whether they loaded affects neither the status nor the score. Left out if there are none |

A missing overview or audience is always `failed`, because every company website has them.
Contacts and leaders can honestly be `not_found`.

To check a fact, open its `source_url` and search for the `quote`. Websites change, so a quotation
can disappear later.

**The program has changed since this run**, and the sample does not show these changes:

- It did not yet read pages for single customer groups, so there is no `optional_pages` in the file.
- It did not yet look for repetition in the overview. Supabase's second sentence mostly repeats the first,
  and would now be asked for once more.
- Groups are named and merged a little differently. "New startup" would now be "New startups", and Vapi's
  "Global enterprises" would be listed under "Enterprises".

### metrics.json

`output/metrics.json` is written next to it for your own runs, and is not committed. Besides totals for
the run, it has for every company:

| Key | Content |
| --- | --- |
| `content` | How much text was available, and how much was sent |
| `llm` | Answers, tokens and seconds, as counted by Ollama |
| `claims` | Accepted and rejected claims, each rejection with its reason. `rejected_optional` counts those about optional pages |
| `claims.linkedin_profiles` | For each profile: the page that links it, or the search query and result title that it was accepted for |
| `candidates` | People and groups that the program noticed, and those that the profile lacks |
| `navigation` | Every step of the agent: tool, target, reason, outcome, what it found and what was still missing |

## Project structure

```text
ScoutAI/
├── app/                       The application
│   ├── main.py                Command line, writing the results
│   ├── config.py              Typed settings
│   ├── schemas.py             Data models and output format
│   ├── utils.py               Logging and retry helpers
│   │
│   ├── crawler.py             The agent: loop, tools, judging pages
│   ├── navigation.py          The agent's state and planner
│   ├── gaps.py                What is still missing about a company
│   ├── browser.py             Playwright: browser lifecycle, page loading
│   ├── robots.py              robots.txt rules and crawl delays
│   ├── urls.py                Normalising and scoring links
│   ├── pagination.py          Next pages of a list
│   ├── search.py              Google search through SerpApi
│   ├── leads.py               Queries for leaders, reading the results
│   │
│   ├── content_extractor.py   HTML to clean, attributed text
│   ├── passages.py            Splitting text, choosing the best parts
│   ├── pagetext.py            Making text safe, comparing quotations
│   ├── candidates.py          People and user groups named on the pages
│   ├── highlights.py          Sentences that define a company
│   │
│   ├── prompt.py              Instructions, sources and JSON Schema
│   ├── llm.py                 Ollama client
│   ├── enricher.py            Extraction pipeline for each company
│   ├── validator.py           Checking claims, confidence score
│   ├── leadership.py          Who works for the company
│   ├── contacts.py            Whose an email address is
│   ├── segments.py            Kinds of audience, repeated groups
│   ├── metrics.py             Tokens, timings, claim statistics
│   │
│   ├── evaluate.py            Command line of the evaluation
│   └── evaluation/            Measuring profiles against reference facts
├── evaluation/
│   ├── gold_dataset.json      Reference facts
│   ├── sources/               Quotations found on the official pages, per company
│   ├── sample_metrics.json    Claim counts of the sample run
│   └── report.json            Evaluation of the sample output
├── output/
│   └── output.json            Sample output; everything else here is ignored by Git
├── tests/                     35 test files with helpers
├── .env.example               All settings with their defaults
├── pytest.ini                 Test configuration
├── requirements.txt           Pinned dependencies
└── README.md
```

The evaluation shares no rules with the extraction, and a test makes sure that it stays that way.
Otherwise a mistake could hide in both.

## Installation and setup

You need:

- **Python 3.11 or newer.** Tested with 3.11 and 3.13.
- **Git**, about 4 GB of disk space for the model and the browser, and preferably 16 GB of RAM.
- **Ollama**, for the extraction. Crawling, tests and evaluation work without it.
- Optional: a [SerpApi key](https://serpapi.com/manage-api-key) for Google search.

ScoutAI has been developed and run on Windows 11. The commands for macOS and Linux are the
standard equivalents, but **have not been tested**.

### 1. Get the code and the packages

**Windows PowerShell**

```powershell
git clone https://github.com/noelmathias/ScoutAI.git
cd ScoutAI
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m playwright install --only-shell chromium
```

`py -3.11` picks the interpreter explicitly, because plain `python` may be an older one. Any newer
version works too, such as `py -3.13`; `py --list` shows what is installed. The last command
downloads the headless Chromium that Playwright controls.

**macOS and Linux (untested)**

```bash
git clone https://github.com/noelmathias/ScoutAI.git
cd ScoutAI
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m playwright install --only-shell chromium
```

If system libraries for Chromium are missing on Linux, run
`python -m playwright install-deps chromium` with administrator rights.

### 2. Install Ollama and the model

Install Ollama from [ollama.com/download](https://ollama.com/download). The desktop app starts
its server in the background. Then download the model once, about 3.3 GB:

```powershell
ollama pull qwen3.5:4b
ollama list
```

The list should now contain `qwen3.5:4b`. If the server is not running, `ollama serve` starts it
in a terminal of its own.

### 3. Configure (optional)

Every setting has a default, so ScoutAI runs without a configuration file. To change something, or
to add a SerpApi key, copy the template and edit `.env`:

```powershell
Copy-Item .env.example .env
```

On macOS and Linux, that is `cp .env.example .env`. For Google search, set:

```dotenv
SERPAPI_API_KEY=your-key
```

`.env` is ignored by Git. Never commit it, and never put a real key into `.env.example`. The key is
not written to logs, results or error messages.

### 4. Check the setup

```powershell
python -m app.main
```

Without a domain, this only validates the configuration, logs the settings in use and ends with
"No domains given, so there is nothing to crawl."

## Running ScoutAI

Run the commands from the project folder, with the virtual environment activated.

### Extract company profiles

```powershell
# All three companies of the assignment
python -m app.main --enrich postman.com supabase.com vapi.ai

# A single company
python -m app.main --enrich vapi.ai
```

> **This replaces the sample output.** `git restore output/output.json` brings it back.

Progress is logged to stderr. At the end, there is a line per company and a summary, in this form:

```text
https://postman.com/  completed  confidence 0.89  audience 6  contacts 3  leaders 3  claims 14/16
...
qwen3.5:4b: 24949 prompt and 1916 completion tokens, 601 s of 691 s in the LLM
Written to <project folder>\output\output.json, with the metrics next to it
```

Without a GPU, expect two to four minutes per company in the LLM, and a few more if pages for single
customer groups are read; see [Tokens and runtime](#tokens-and-runtime). A GPU that Ollama supports
is faster.

### Where the results go

| File in `output/` | Written when |
| --- | --- |
| `output.json`, `metrics.json` | Every company of the run succeeded |
| `partial.json` | After each finished company. Removed at the end if all succeeded |
| `partial.json`, `partial_metrics.json` | A company failed. The earlier `output.json` stays untouched |
| `previous_output.json` | Keeps the `output.json` that the last run replaced |

**There is no option for another output location.** The folder is always `output/` in the project.
To keep a result, copy it:

```powershell
Copy-Item output\output.json my-run.json
```

### Look at single stages

These need the browser, but no Ollama. Both print JSON to stdout and write no files:

```powershell
python -m app.main vapi.ai             # Crawl only: pages, outcomes and the agent's steps
python -m app.main --content vapi.ai   # The cleaned text that is prepared for the LLM
```

With a SerpApi key, they use up searches as well.

### Change settings for one run

Environment variables take precedence over `.env`:

```powershell
$env:MAX_SEARCHES_PER_COMPANY = "0"   # No Google searches in this terminal
python -m app.main --enrich vapi.ai
Remove-Item Env:MAX_SEARCHES_PER_COMPANY
```

### Validate, test, evaluate

```powershell
# Does the output fit the schema?
python -c "import json; from app.schemas import CompanyProfile; print([str(CompanyProfile.model_validate(c).website_url) for c in json.load(open('output/output.json', encoding='utf-8'))])"

# Offline tests
python -m pytest

# Scores of output/output.json against the benchmark
python -m app.evaluate
```

### Exit codes

| Code | Meaning |
| --- | --- |
| 0 | Success; some pages may still have failed |
| 1 | A company or section failed, the browser or Ollama is not available, or results could not be written |
| 2 | Invalid argument or configuration |
| 130 | Interrupted with Ctrl+C. Companies finished by then are in `partial.json` |

## Error handling and resilience

Failures are contained at three levels: page, company and run.

### Pages

Every requested page gets an outcome, and a failed page never ends the crawl:

| Outcome | Cause | Tried again? |
| --- | --- | --- |
| `http_error` | An error status such as 404 | Only 408, 500, 502, 503 and 504 |
| `timeout` | The page did not load in time | Yes |
| `network_error` | Connection or TLS problem | Yes, unless permanent: unknown domain, invalid certificate |
| `blocked` | The site refuses automated visitors (403, 429, challenge page) | Only 429, after the pause the site asks for, if that is 30 seconds at most |
| `no_content` | Nearly empty, or a "not found" page | No, but the page already got extra time to render |
| `off_site` | Redirected to another domain | No |
| `disallowed` | Forbidden by `robots.txt` | No |
| `error` | Unexpected problem in the crawler | No |

"Tried again" means `MAX_PAGE_ATTEMPTS`, two by default, with growing pauses. If Chromium crashes,
it is restarted at most twice per run.

**JavaScript pages.** Menus, footers and cookie banners do not count as content. If there is nothing else
yet, the crawler waits up to `RENDER_RETRY_MS` longer on the same page, without loading it again. The page
result then says `rendering: late`, or `missing` if nothing came.

The crawler identifies itself as `CompanyInfoCrawler` and does not try to get around blocks. If
`robots.txt` cannot be fetched because of a server or network error, the site is not crawled, as
[RFC 9309](https://www.rfc-editor.org/rfc/rfc9309) requires.

### Companies and runs

| What goes wrong | What ScoutAI does | Company status | Exit code |
| --- | --- | --- | --- |
| Some subpages fail | Continues with the others; `crawl_coverage` falls | `partial` | 0 |
| An optional page fails, or the LLM's answer about it | Goes on without it | Not affected | 0 |
| The request for a better overview fails or does not help | Keeps the first overview | Not affected | 0 |
| No leaders or emails can be confirmed | Reports `not_found` | `completed` | 0 |
| A Google search fails | Up to three attempts, then goes on without searching | Not affected | 0 |
| The homepage cannot be loaded | All sections `failed` with the reason, confidence 0 | `failed` | 1 |
| The LLM's answer is invalid JSON or cut off | Asks again and says what was wrong, then gives up | `partial` | 1 |
| The prompt is too long for the context | Shortens the content by 30% and asks again | `partial` if that fails too | 1 if it fails |
| Overview or audience cannot be confirmed | Asks again with the reasons, then marks the section `failed` | `partial` | 1 |
| Ollama fails or times out during a run | Repeats failed connections once; keeps emails that the program found itself | `partial` | 1 |
| Ollama is not running, or the model is missing | Stops before crawling, with a hint | None written | 1 |
| Chromium cannot be started | Stops with a hint | None written | 1 |

In each of these cases, the other companies of the run carry on where that is possible.

### Protecting earlier results

- `output.json` is replaced only if every company succeeded. Otherwise the run goes to
  `partial.json`, and the good file stays.
- New files are written completely before they take the place of the old ones. A crash or full disk
  leaves the old file, never half of a new one.
- If a file is open in another program, all of them keep their old content.
- `previous_output.json` keeps the last replaced output. A damaged `output.json` never takes the place of a
  complete one that was kept before.
- If a run stops before its first company is finished, `partial.json` can still be from an earlier run. The
  log says so.

Logs are meant to contain counts and addresses, not page text. With `LOG_LEVEL=DEBUG`, or in
unusual browser errors, they can still quote a page. Review them before sharing.

## Testing and evaluation

These answer different questions. Tests ask whether the code does what it should. The evaluation
asks how many facts are right and how many are missing.

### Tests

```powershell
python -m pytest                           # Offline: no network, browser or Ollama
python -m pytest -m integration -k local   # Real Chromium, local test site
python -m pytest -m integration            # Also the three live websites
python -m pytest -m ollama                 # Real answers from qwen3.5:4b
```

| Group | Tests | What is covered |
| --- | --- | --- |
| Offline suite (default) | 2,375 | Everything below, with simulated browser, websites, Ollama and SerpApi |
| `integration` | 10 | 4 with a local site (late content, error pages, next pages, browser crash), 6 with live websites |
| `ollama` | 8 | Answer format, repeatability, context errors, telling a company's people from everyone else |

The offline suite covers crawling and planning, content preparation, the LLM client and prompt,
every validation rule, the score, output files and exit codes, and the evaluation. One file
([test_benchmark.py](tests/test_benchmark.py)) checks that the committed report still follows
from the committed sample. Live tests can fail for reasons outside the project, such as a website that is
down.

### Benchmark results

These are the committed results for the committed sample, from
[evaluation/report.json](evaluation/report.json). The sample is
[older than the current version](#output-format), which has no published results yet:

| | Correct | Wrong | Missed | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| **All facts** | 71 | 10 | 29 | 87.7% | 71.0% | **78.5%** |
| postman.com | 26 | 0 | 8 | 100.0% | 76.5% | 86.7% |
| supabase.com | 24 | 6 | 11 | 80.0% | 68.6% | 73.8% |
| vapi.ai | 21 | 4 | 10 | 84.0% | 67.7% | 75.0% |

| Field | Correct | Wrong | Missed | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Company overview | 23 | 0 | 11 | 100.0% | 67.6% | 80.7% |
| Target audience | 14 | 1 | 12 | 93.3% | 53.8% | 68.3% |
| Contact email | 9 | 0 | 6 | 100.0% | 60.0% | 75.0% |
| Leader name | 11 | 2 | 0 | 84.6% | 100.0% | 91.7% |
| Leader title | 11 | 2 | 0 | 84.6% | 100.0% | 91.7% |
| LinkedIn profile | 3 | 5 | 0 | 37.5% | 100.0% | 54.5% |

> **How far to trust the 78.5%.** The reference facts were selected and checked by an AI model
> (Claude), and **no person has audited them independently**. The model knew ScoutAI's output,
> so the selection was not blind. ScoutAI was developed with the same three companies. The number
> describes this sample. It is not a general accuracy, and does not predict the result for other
> companies.

**What the errors are.** None of the ten "wrong" statements was shown to be false. Five are LinkedIn profiles from search results, which nobody can confirm without
opening LinkedIn. Four are the names and titles of two people whom the companies' pages do name.
One is a repeated audience group, which the current version would merge.

**What is missing** is the weaker side. Of the 29 missed facts, 13 were overlooked on pages that
ScoutAI read, 10 are named on another visited page, for example in its menu, and 6 are on pages
that it never opened. Supabase's audience is the clearest gap, with 3 of 13 groups found.

### How it is measured

- **Precision** is the share of ScoutAI's statements that match a reference fact:
  correct / (correct + wrong). **Recall** is the share of reference facts that it found:
  correct / (correct + missed). **F1** is the harmonic mean of the two.
- **Matching follows fixed rules.** No LLM acts as a judge, and there are no similarity scores.
  Other wordings, such as "CFO" for "Chief Financial Officer", must be listed in the dataset. An
  overview is split into single claims, which do not show whether a sentence names the wrong actor or
  repeats another. A failed section counts as missed. Name, title and LinkedIn
  profile of a leader are separate facts.
- **The table shows micro averages**, in which every fact has the same weight. The report also has macro
  averages, in which every company or field has the same weight.
- **"Wrong" means "not in the benchmark"**, so a true fact that the benchmark lacks counts as wrong.
- **Evidence is measured separately.** All 40 facts of the sample cite a page. 50 of 52 quotations
  were found word for word; the other two are on the page, but the evaluation reads them glued to
  the next word. Five facts count as unsupported: the leaders with a profile from a search.

These metrics and the [confidence score](#confidence-score) are independent of each other. The
score knows nothing about the benchmark. In the sample it is higher than F1 for all three companies,
by 0.02 to 0.15, because it cannot see what is missing.

<details>
<summary><b>The gold dataset</b></summary>

<br>

[evaluation/gold_dataset.json](evaluation/gold_dataset.json) has 115 entries, each with the expected
value, its approved aliases, the official page and an exact quotation:

| Status | Entries | Meaning |
| --- | --- | --- |
| `verified` | 100 | The quotation is on the official page and contains the fact. Only these are scored |
| `pending` | 7 | A source or decision is missing, for example whether AI agents are an audience |
| `unavailable` | 8 | LinkedIn profiles that were looked for on the companies' pages and not found |

On 29 December 2026, 73 official pages were read in a browser without ScoutAI's extraction code.
Claude chose the facts by the `selection_rules` in the file. A program then looked up each quotation;
the ones it found are in [evaluation/sources/](evaluation/sources/). `verified` therefore means
"confirmed by a program", not "confirmed by a person". To audit a fact, open its `source_url` and
search for its `quote`.

Recall refers to these selected facts. Nobody knows how many there are on the websites in total.

</details>

<details>
<summary><b>How the evaluation is built, and where its rules are only heuristics</b></summary>

<br>

| Module in `app/evaluation/` | Responsibility |
| --- | --- |
| `dataset.py` | Format and rules of the gold dataset |
| `predictions.py` | Reading the profiles |
| `normalize.py` | When two spellings are the same |
| `phrases.py` | Finding claims in a freely written overview |
| `matching.py` | Comparing a profile with the gold facts, and why facts are missing |
| `scoring.py` | Precision, recall, F1 and their averages |
| `sources.py` | Quotations found on the official pages, and the proof of the gold facts |
| `evidence.py` | Tracing the facts of a profile to their quotations |
| `confidence.py` | Confidence scores next to the measured quality |
| `report.py`, `summary.py` | The results as data and as text |
| `capture.py` | Looking quotations up on the websites; the only part that needs a network |

- **Whole words.** A quotation must not begin or end inside a word: `jp@acme.com` is refused as a
  quotation from `info-jp@acme.com`. The rules are not a complete tokenization, so `AI` still matches
  inside `AI–native`, and `50` inside `50%`.
- **Negations** are recognised by lists of words. "No storage or functions" gets no credit, but "storage
  is not included" is missed.

</details>

<details>
<summary><b>Reproducing the report, or evaluating your own run</b></summary>

<br>

This command recreates the committed report exactly. It works offline:

```powershell
python -m app.evaluate --predictions output/output.json --gold evaluation/gold_dataset.json --metrics evaluation/sample_metrics.json --report evaluation/report.json
```

For a run of your own:

```powershell
python -m app.main --enrich postman.com supabase.com vapi.ai
python -m app.evaluation.capture
python -m app.evaluate --metrics output/metrics.json --report output/report.json
```

The second command looks up new quotations on the websites, and needs the browser and the internet.
It adds what it finds to `evaluation/sources/`; `git restore evaluation/sources` undoes that. If a
website has changed, it names the reference facts that have lost their proof.

Without `--report`, only a summary is printed. Without `--metrics`, the number of claims rejected
during extraction is unknown, and all scores stay the same. Metrics that cannot belong to the
profiles are refused, but the check has limits: a plausible file from a similar run could pass. Only
the number of rejected claims depends on it.

</details>

### Tokens and runtime

Every run records tokens and timings in `output/metrics.json`. That file is **not committed**, because
it describes one computer, so the figures below cannot be checked in this repository. The run behind
the sample took 11.5 minutes on a CPU, ten of them in the LLM:

| Company | LLM answers | Prompt tokens | Completion tokens | Time in the LLM |
| --- | --- | --- | --- | --- |
| Postman | 1 | 5,504 | 561 | 166 s |
| Supabase | 3 | 12,478 | 769 | 240 s |
| Vapi | 2 | 6,967 | 586 | 195 s |
| **Total** | **6** | **24,949** | **1,916** | **601 s** |

Ollama reuses a prompt that it has just read, so a repeated run
is faster. There is no price per token, and `metrics.json` does not estimate electricity or hardware.
Searches use up the quota of your SerpApi plan; the sample needed ten.

The sample run is older than the pages for single customer groups and the second request for a better
overview. On the same computer, each of those pages took about 15 to 35 seconds in the LLM, so the default
of eight can add up to about four minutes for a company. `MAX_AUDIENCE_PAGES_PER_COMPANY=0` turns
them off. A second request for the overview is as large as the main one.

## Configuration reference

**No variable is required.** The defaults work as they are, and `SERPAPI_API_KEY` is needed only for
Google search. Values come from environment variables, then from `.env`, then from these defaults. A
value outside its range, or an unknown name in `.env`, stops the program with exit code 2.

| Variable | Default | Range | Purpose |
| --- | --- | --- | --- |
| **Language model** | | | |
| `LLM_PROVIDER` | `ollama` | `ollama` | LLM runtime |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | URL | Address of the Ollama server |
| `LLM_MODEL` | `qwen3.5:4b` | | Model name as shown by `ollama list` |
| `LLM_THINKING` | `false` | | Let the model think first; slow, and needs a larger output limit |
| `LLM_TIMEOUT_SECONDS` | `900` | 10–7200 | Limit for one answer |
| `LLM_MAX_ATTEMPTS` | `2` | 1–5 | Main requests per company until the answer is complete. `1` also turns off the second request for a better overview |
| `LLM_CONTEXT_TOKENS` | `8192` | 2560–262144 | Context window: instructions, content and answer |
| `LLM_MAX_OUTPUT_TOKENS` | `1500` | 256–32768 | Part reserved for the answer; the context must be at least 2,000 larger |
| `LLM_CONTENT_TOKENS` | `4500` | 500–100000 | Estimated tokens of page text sent per company |
| **Browser and crawling** | | | |
| `NAVIGATION_TIMEOUT_MS` | `30000` | 1000–120000 | Limit for a page to respond and load |
| `BROWSER_TIMEOUT_MS` | `30000` | 1000–120000 | Limit for every other browser operation |
| `RENDER_WAIT_MS` | `3000` | 0–30000 | Longest wait for scripts to finish |
| `RENDER_RETRY_MS` | `5000` | 0–30000 | Further wait if the main content is still missing |
| `MAX_PAGES_PER_DOMAIN` | `8` | 1–50 | Pages per company, without those from searches and those for single customer groups |
| `MAX_AUDIENCE_PAGES_PER_COMPANY` | `8` | 0–20 | Pages for single customer groups, on top of the others; `0` turns them off |
| `MAX_PAGE_ATTEMPTS` | `2` | 1–5 | Attempts per page, counting the first |
| `CRAWL_DELAY_MS` | `1000` | 0–60000 | Minimum time between page loads on one site; `robots.txt` can ask for more |
| `MAX_NAVIGATION_STEPS` | `60` | 1–200 | Agent steps per company |
| `MAX_NAVIGATION_SECONDS` | `300` | 10–3600 | No new step begins after this time |
| **Google search** | | | |
| `SERPAPI_API_KEY` | empty | secret | Turns searching on |
| `MAX_SEARCHES_PER_COMPANY` | `5` | 0–20 | `0` turns searching off |
| `MAX_SEARCH_PAGES_PER_COMPANY` | `3` | 0–20 | Pages found by searches, on top of `MAX_PAGES_PER_DOMAIN` |
| `SEARCH_TIMEOUT_SECONDS` | `20` | 1–120 | Limit for one attempt |
| **Content preparation** | | | |
| `MAX_HTML_CHARS` | `10000000` | 10000–100000000 | HTML beyond this length is not read |
| `MAX_PAGE_TOKENS` | `1500` | 500–20000 | Estimated tokens kept per page |
| `MAX_COMPANY_TOKENS` | `6000` | 1000–100000 | Estimated tokens kept per company |
| **Concurrency and logging** | | | |
| `MAX_CONCURRENT_DOMAINS` | `2` | 1–10 | Companies crawled at once |
| `MAX_CONCURRENT_PAGES` | `3` | 1–20 | Browser pages open at once, over all companies |
| `MAX_CONCURRENT_LLM_REQUESTS` | `1` | 1–8 | Keep at 1 for a model on the CPU |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` | Amount of logging |

Token budgets are estimates, calibrated against the default model.

## Limitations and future improvements

### Known limitations

- **It misses facts.** Recall is the weak side, above all for audience groups and email addresses.
  Whatever neither the model nor the patterns notice stays unnoticed, and does not lower the score.
- **Evidence is not truth.** A quotation proves that a page says something. "Jane Doe joined Acme as
  CFO" does not prove that she still has the job, and the date of a page is not checked.
- **Audience checks make mistakes in both directions.** Product features such as "Storage" can
  still pass as an audience, and a few real ones, such as "Open data", are refused.
- **Pages for customer groups are found by their address.** A website that keeps them elsewhere, or
  calls them something else, gains nothing. With more than eight, some are not read.
- **Overviews can still be weak.** Only a few patterns of a wrong actor or a repetition are recognised,
  and a second answer is not always better. Vague sentences are not noticed. In rare cases, a noun such
  as "Code security" could be mistaken for an instruction.
- **Leadership rules are written for English** and for common page layouts. The company's name is
  taken from its domain, so a company with a different name can lose leaders. "We welcome Jane Doe as our
  CFO" is not accepted, because it does not say whose CFO, and guests write such texts too.
- **Email addresses at other domains are often rejected**, even if a company really uses them.
- **LinkedIn profiles from searches are unverified.** A namesake at the same company cannot be ruled out.
- **Interactive content is not reached.** There is no clicking, scrolling or "Load more", and content
  that appears late on a page that already has text can be missed.
- **It depends on the websites.** A site that blocks crawlers, or a TLS or network problem on the day,
  leads to a partial or failed company.
- **Results vary a little** with the website, the search results, and sometimes the model's answer to
  the same prompt.
- **A manipulated page can deceive it.** If somebody can edit a company's website, a false but
  ordinary sentence looks like any other.
- **The evaluation is small**: three companies, an AI-assisted reference, and the companies that
  ScoutAI was developed with.

### Possible improvements

None of these exists yet:

- An independent human audit of the gold dataset, and a benchmark with companies that were not used
  during development
- Calibration of the confidence score, once there are enough companies for it
- Better recall for audience groups, and a comparison of different models on the same benchmark
- Scrolling and "Load more" for long team lists
- Using the date of a page, so that old announcements count for less
- Leadership rules for other languages
- A choice of output location, and further LLM providers

## Troubleshooting

| Symptom | Cause and solution |
| --- | --- |
| `ImportError` right at the start, or pip finds no matching version | Python is older than 3.11. Check with `python --version`, delete `.venv` and create it again with `py -3.11` or newer |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`, which lasts for this terminal only. Or skip the activation and use `.\.venv\Scripts\python.exe` instead of `python` |
| `No module named ...` | The virtual environment is not active, or `python -m pip install -r requirements.txt` was not run in it |
| `The browser could not be started: ...` | Run `python -m playwright install --only-shell chromium`. Repeat it after an update of Playwright |
| `Ollama is not reachable; start it with 'ollama serve'` | Start the Ollama app, or run `ollama serve` in a second terminal |
| `The model qwen3.5:4b is not installed` | `ollama pull qwen3.5:4b`. If you use another model, `LLM_MODEL` must match the name in `ollama list` |
| Ollama runs, but is not found | Test the port with `Invoke-RestMethod http://localhost:11434/api/version`. If Ollama uses another address, set `OLLAMA_BASE_URL` |
| `The LLM did not answer in time` | Raise `LLM_TIMEOUT_SECONDS`, or lower `LLM_CONTENT_TOKENS`. Close other programs that need much memory |
| `Invalid configuration` | The message names the variable. Compare it with [.env.example](.env.example); unknown names in `.env` are refused too |
| The log says `search_disabled` | There is no `SERPAPI_API_KEY`, or `MAX_SEARCHES_PER_COMPANY` is 0. That is fine if you do not want to search |
| `The search service rejected SERPAPI_API_KEY` | The key is wrong or was revoked. ScoutAI goes on without searching |
| A company is `failed`, or many pages are missing | Run `python -m app.main <domain>` and look at `outcome` and `error` of each page. `blocked` and `disallowed` are the website's decision; `network_error` and `timeout` are often gone in a later run |
| There is no new `output.json` | A company failed. The results are in `output/partial.json`, and the `error` of each failed section says why |
| `The LLM's answer was cut off at LLM_MAX_OUTPUT_TOKENS` | Raise that limit, and `LLM_CONTEXT_TOKENS` by the same amount |
| The JSON of an answer is invalid | ScoutAI asks again by itself. If it keeps happening with another model, that model probably does not follow JSON Schemas well |

## Assignment deliverables

| Deliverable | Where |
| --- | --- |
| Source code | [github.com/noelmathias/ScoutAI](https://github.com/noelmathias/ScoutAI) |
| Sample output for all three companies | [output/output.json](output/output.json) |
| Dependencies | [requirements.txt](requirements.txt) |
| Setup and documentation | This file, and [.env.example](.env.example) |
| Evaluation | [evaluation/report.json](evaluation/report.json) and [evaluation/gold_dataset.json](evaluation/gold_dataset.json) |

## Conclusion

ScoutAI shows that a 4B model on an ordinary computer can produce useful company profiles, as long as it is not
asked to be trusted. The planner decides what is worth reading, the model reads it, and plain code
decides what counts as a fact. When something is missing or failed, the output says so. Its open
questions, above all recall and an independently checked benchmark, are listed as openly as its
results.

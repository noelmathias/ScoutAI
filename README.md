# ScoutAI

An autonomous company intelligence and lead enrichment agent. Given a company's
website, ScoutAI crawls the relevant pages, extracts their content and uses a locally
hosted LLM to produce a structured company profile: what the company does, who it is
for, how to contact it and who leads it. Every fact carries the page and the exact
words it is based on.

The LLM only proposes facts. Deterministic code checks each one against the crawled
pages, rejects what they do not support, and calculates the confidence score.

**Just want to see the result?** Open [output/output.json](output/output.json). It is the
real output for postman.com, supabase.com and vapi.ai, and needs neither Ollama nor any
installation. See [Sample output](#sample-output).

## Requirements

- Python 3.11 or newer
- [Ollama](https://ollama.com), for the `--enrich` command

The defaults target a Windows machine with 16 GB of RAM and no dedicated GPU.

## Setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m playwright install --only-shell chromium
```

`py -3.11` selects the interpreter explicitly, because plain `python` may point
to an older version. Any newer installed version works too, such as `py -3.13`.

The last command downloads headless Chromium. Then install the language model, about
3.3 GB, and make sure that Ollama is running:

```powershell
ollama pull qwen3.5:4b
```

## Run

```powershell
python -m app.main --enrich postman.com supabase.com vapi.ai
```

This writes two files and prints one line per company:

- `output/output.json`: the company profiles, described under
  [Output format](#output-format)
- `output/metrics.json`: tokens, timings and every rejected claim with the reason.
  Ollama reuses a prompt that it has read shortly before, so `prompt_seconds` is close to
  zero when a run is repeated.

Without a GPU, expect two to four minutes per company. Logs go to stderr. The run
replaces the sample output; `git restore output/output.json` brings it back.

The steps before the LLM can be run on their own. The first command prints a JSON
summary of the crawl, the second the cleaned text that is prepared for the LLM:

```powershell
python -m app.main vapi.ai
python -m app.main --content vapi.ai
```

Without domains, the command only checks the configuration.

| Exit code | Meaning |
| --- | --- |
| 0 | Success; some pages may still have failed |
| 1 | A company could not be processed, or the browser or the LLM is not available |
| 2 | Invalid domain or configuration |

## Test

```powershell
python -m pytest
```

These tests need no network access, browser or Ollama server; the server is replaced
by a fake. Two groups of live tests are run separately:

```powershell
python -m pytest -m ollama                 # Real answers from the local model
python -m pytest -m integration            # A real browser and live websites
python -m pytest -m integration -k local   # A real browser, but a local test site
```

Tests with live websites can fail for reasons outside this project, such as a site
being down.

## How crawling works

1. Read `robots.txt`, then load the homepage.
2. Collect links from the rendered page, so JavaScript navigation is included.
   Links to other domains, and duplicates such as tracking or translated
   variants, are dropped.
3. Score each link by its address and text. About, team, contact, product and
   pricing pages come first. Login, legal and blog pages score low or are
   excluded, and pages with no recognisable purpose are not visited.
4. Visit the best links, adding new ones as they appear, until the page limit is
   reached or nothing useful is left. Each further page from the same category
   counts for less, so one section cannot use up the limit.

Every page gets an outcome, and a failed page never stops the crawl:

| Outcome | Meaning | Retried |
| --- | --- | --- |
| `success` | Loaded, with usable content | |
| `http_error` | Error status, such as 404 | Only 408, 500, 502, 503 and 504 |
| `timeout` | Did not load in time | Yes |
| `network_error` | Could not be reached | Unless permanent, such as an unknown domain |
| `blocked` | The site refuses automated visitors | No |
| `no_content` | Nearly empty, or a "not found" page | No |
| `off_site` | Redirected to a different domain | No |
| `disallowed` | `robots.txt` forbids crawling the homepage | No |
| `error` | Unexpected problem in the crawler | No |

The crawler identifies itself as `CompanyInfoCrawler` and does not try to get
around blocks. If `robots.txt` cannot be fetched, the site is not crawled, as
[RFC 9309](https://www.rfc-editor.org/rfc/rfc9309) requires.

## Configuration

Every setting has a default, so a `.env` file is optional. To change something:

```powershell
Copy-Item .env.example .env
```

Environment variables take precedence over `.env`. `.env` is ignored by Git and
must not be committed.

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_PROVIDER` | `ollama` | LLM backend; only `ollama` is supported |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server address |
| `LLM_MODEL` | `qwen3.5:4b` | Model name, as shown by `ollama list` |
| `LLM_THINKING` | `false` | Let models that can think do so first; needs more output tokens |
| `LLM_TIMEOUT_SECONDS` | `900` | Limit for one answer |
| `LLM_MAX_ATTEMPTS` | `2` | Answers requested per company until one is usable |
| `LLM_CONTEXT_TOKENS` | `8192` | Context window: instructions, content and answer |
| `LLM_MAX_OUTPUT_TOKENS` | `1500` | Part of the context window reserved for the answer |
| `LLM_CONTENT_TOKENS` | `4500` | Estimated tokens of page text sent per company |
| `NAVIGATION_TIMEOUT_MS` | `30000` | Limit for a page to respond and load its document |
| `BROWSER_TIMEOUT_MS` | `30000` | Limit for every other browser operation |
| `RENDER_WAIT_MS` | `3000` | Longest wait for scripts to finish rendering |
| `MAX_PAGES_PER_DOMAIN` | `8` | Maximum pages visited per company domain |
| `MAX_PAGE_ATTEMPTS` | `2` | Attempts per page, counting the first |
| `CRAWL_DELAY_MS` | `1000` | Minimum time between page loads on one domain |
| `MAX_HTML_CHARS` | `10000000` | HTML beyond this length is not read |
| `MAX_PAGE_TOKENS` | `1500` | Estimated tokens of text kept per page |
| `MAX_COMPANY_TOKENS` | `6000` | Estimated tokens of text kept per company |
| `MAX_CONCURRENT_DOMAINS` | `2` | Company domains processed at once |
| `MAX_CONCURRENT_PAGES` | `3` | Browser pages open at once, across all domains |
| `MAX_CONCURRENT_LLM_REQUESTS` | `1` | LLM requests in flight at once |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |

## How content is prepared

Raw pages are far too large for a local model. Each crawled page is turned into a
`PageDocument`, and the pages of a company into one `CompanyDocument`:

1. **Clean.** Scripts, styles, hidden elements, navigation, footers, cookie
   banners and advertisements are removed.
2. **Extract.** [Trafilatura](https://trafilatura.readthedocs.io) selects the main
   content. If it fails, keeps too little, or drops text about people or contacts,
   the text is taken from the HTML with BeautifulSoup instead.
3. **Collect contacts.** Email addresses and personal LinkedIn profiles are read
   from the whole page, including the footer, with the text around them. They are
   kept separately, so the token budget cannot remove them.
4. **Deduplicate.** Text repeated across pages stays only in the most relevant one.
5. **Fit the budget.** Text is split into passages under their headings. Passages
   that name leaders or contacts come first, then those describing the company and
   its customers, with more relevant pages preferred. Anything important that does
   not fit is reported in the page's `warnings`.

Every document records its source URL, extraction method, a quality label, and its
size before and after. Token counts are estimates, calibrated against the default
model.

Website content is untrusted. It is only ever handled as text, characters that can
hide text are removed, and logs contain counts rather than page content. Raw HTML
is dropped as soon as a company's pages are prepared.

## How facts are extracted

1. **Select.** Every page with text gets an ID: `S1`, `S2` and so on. The most useful
   passages are chosen until `LLM_CONTENT_TOKENS` is reached, or less if the context
   window needs the room for the instructions and the answer. Paragraphs are never cut,
   and passages that may name people or contacts go first.
2. **Point out.** A small model easily overlooks one line among thousands of words. The
   program therefore searches all prepared text first, including what did not fit in the
   budget, and lists what it finds after the pages:
   - people with a job title at the company, with the section they are named in
   - user groups, such as developers, that the company names when it says what the
     product is, or on at least two pages
   - sentences that say what the company is ("Acme is a ...") or whom it serves
3. **Ask.** The LLM must give a source ID and an exact quotation with every claim. A
   JSON Schema restricts what it can write at all: only existing source IDs, only email
   addresses and LinkedIn profiles that the program found itself, and an overview of
   the form "Acme is ... It offers ...". Quotations cannot end with a full stop, because
   models tend to add one where the page has none.
4. **Check.** Every claim is tested by the rules below.
5. **Ask again.** If the overview or the audience is still missing, or lacks a user group
   from step 2, the LLM gets one more attempt, with the reasons for the rejections and
   the names it left out. Missing leaders or contacts alone are no reason to ask again,
   because that would invite guesses.

The findings of step 2 are candidates, not facts. If the LLM does not report one, it stays
out of the profile. It is then listed under `candidates` in `metrics.json`, and lowers the
confidence score.

| Claim | Accepted if |
| --- | --- |
| Any | The source exists, and the quotation is on that page word for word, apart from white space |
| Overview | The quotation says at least half of it, has the same numbers, and is not a testimonial; names must be on the pages |
| Audience | The quotation names the group, and is not a testimonial or about a single customer, a form or the company's own staff |
| Contact | The program found the address on the site, and its domain belongs to the company |
| Leader | The page ties name, job title and company together; see below |
| LinkedIn profile | The program found the link next to that person's name |

Company websites mention many people with impressive titles who work elsewhere, such as
customers and investors. A leader is therefore only accepted with one of these:

- a statement with the company's name, such as "Jane Doe, General Counsel of Acme"
- a name and title under a heading such as "Leadership" or "The founders"
- a name and title followed by a text that says so: "She started Acme in 2014"

The last two do not count next to a quotation, or in places about customers, investors
or partners. The title is always reported as it stands on the page: a "Vice President" does
not become a "President", even if the LLM says so.

A small model often states something true, but picks the wrong passage or page number. If
the pages do contain the proof, that passage becomes the evidence, together with its
heading if the two only make sense together. An exact quotation
with the wrong page number gets the right one, and still lowers the score. Source URLs
always come from the crawl, never from the LLM. If other pages name the same user group,
their statements are added as further evidence.

### Untrusted content

Website text can contain instructions meant for an AI. ScoutAI assumes that such an
attack may succeed in misleading the model, and limits what it can achieve:

- The model has no tools, and its prompt holds nothing but instructions and page text.
- Markup in page text is broken up, so that a page cannot forge a chat message.
- Passages that openly address an AI are withheld, and counted in the metrics.
- Whatever the model answers has to pass the same checks.

### Confidence score

The score is calculated from measurements, never by the LLM. They are part of the
output as `confidence_basis`:

```text
score = field_coverage
        x (evidence_coverage + validation_pass_rate) / 2
        x (0.65 + 0.15 x source_coverage + 0.15 x crawl_coverage)
        x (0.7 + 0.3 x candidate_coverage)
```

| Measurement | Meaning |
| --- | --- |
| `field_coverage` | Sections found: overview 35%, audience 25%, leadership 25%, contacts 15%. A section that is not on the website counts half, a failed one nothing |
| `evidence_coverage` | Share of claims whose quotation is on the cited page |
| `validation_pass_rate` | Share of claims that passed every check |
| `source_coverage` | Number of pages cited, out of three |
| `crawl_coverage` | Share of visited pages that loaded |
| `candidate_coverage` | Share of the people and user groups recognised by the program that are in the profile, averaged over both. Left out, and without effect, if none were recognised |

The parts are multiplied, so a strong one cannot make up for a weak one. They keep apart
what can go wrong: information that the website does not have lowers the first line,
unsupported claims the second, and overlooked information the last. The highest score is
0.95, because automatic checks cannot prove that every nuance is right. The
score says how well a profile is supported by the website, not whether the website is
right. The weights are a judgement; they were not fitted to data.

### Cost

No API is paid for, so `metrics.json` reports external costs of zero. Running a model
is not free, though: its electricity and hardware costs are not calculated.

## Sample output

[output/output.json](output/output.json) is committed, so that the results can be
reviewed without running a model. The command under [Run](#run) wrote it on 29 December
2026 with the default settings and `qwen3.5:4b`. It was not edited by hand.

What to look at for each company:

- `evidence`: the page and the exact words behind every fact. To check one, open the
  `source_url` and search for the `quote`. Websites change, so a quotation can disappear
  after that date.
- `status`: `not_found` for Vapi's leadership, for example, is a result and not an error.
- `confidence_score` and `confidence_basis`: the score and the measurements behind it,
  explained under [Confidence score](#confidence-score).

To check the file against the output schema, only the Python packages are needed:

```powershell
python -c "import json; from app.schemas import CompanyProfile; print([str(CompanyProfile.model_validate(c).website_url) for c in json.load(open('output/output.json', encoding='utf-8'))])"
```

`output/metrics.json` is not committed. It holds the timings, token counts and rejected
claims of the last run on your own machine.

## Output format

`output/output.json` holds one `CompanyProfile` per company, defined in
`app/schemas.py`. This illustrative example uses made-up data:

```json
{
  "website_url": "https://acme.com/",
  "company_overview": {
    "status": "found",
    "data": {
      "summary": "Acme is scheduling software for clinics. It helps them fill free slots.",
      "evidence": [
        {
          "source_url": "https://acme.com/",
          "quote": "Scheduling software that helps small clinics fill free slots."
        }
      ]
    }
  },
  "target_audience": {
    "status": "found",
    "data": [
      {
        "segment": "Small clinics",
        "evidence": [
          {
            "source_url": "https://acme.com/",
            "quote": "Scheduling software that helps small clinics fill free slots."
          }
        ]
      }
    ]
  },
  "contact_points": {
    "status": "not_found",
    "data": []
  },
  "leadership": {
    "status": "found",
    "data": [
      {
        "name": "Jane Doe",
        "role": "CEO",
        "linkedin_url": null,
        "evidence": [
          {
            "source_url": "https://acme.com/team",
            "quote": "Jane Doe, CEO of Acme"
          }
        ]
      }
    ]
  },
  "confidence_score": 0.75,
  "confidence_basis": {
    "evidence_coverage": 1.0,
    "validation_pass_rate": 0.8,
    "field_coverage": 0.92,
    "source_coverage": 0.67,
    "crawl_coverage": 1.0,
    "candidate_coverage": 1.0
  },
  "crawl_metadata": {
    "processing_status": "completed",
    "pages_visited": [
      "https://acme.com/",
      "https://acme.com/team",
      "https://acme.com/pricing"
    ],
    "successful_pages": [
      "https://acme.com/",
      "https://acme.com/team",
      "https://acme.com/pricing"
    ]
  }
}
```

- **Missing is not the same as failed.** `not_found` means the pages were read, but no
  supported information came out. Usually the website does not publish it, but the LLM
  may also have overlooked it. `failed` means extraction did not work, and always
  includes an `error`.
- **Facts carry their sources.** Evidence only cites pages that were loaded.
- **`processing_status`** is `completed`, `partial` if a page or a section failed, or
  `failed` if every section failed.

## Known limitations

- **Only what the website says.** People, addresses and customers that the crawled pages
  do not mention are not found. Evidence proves that the page says something, not that it
  is true or up to date.
- **Overlooked facts are noticed only if the program recognises them.** It knows common job
  titles, sentence forms and kinds of users. Whatever else a small local model misses stays
  unnoticed, and the confidence score cannot show it.
- **The overview is free text.** The checks catch unknown names and numbers, and sentences
  that differ much from their quotation. They cannot prove that every nuance is right.
- **Only groups that the website names are accepted as audience.** A conclusion that a
  person would draw, such as "fintech companies" from a customer story, is rejected.
- **Leadership rules are written for English** and rely on common page layouts. The
  company's name is taken from its domain, so a company with a different name can lose
  leaders. People without a stated job title are left out.
- **Addresses on unrelated domains are rejected**, even if a company really uses one.
- **Injected text can look like an ordinary fact.** If someone can edit a company's page
  to say "Jane Doe is the CEO of Acme", nothing distinguishes that from the truth.
- **Results can change** with the website, the model or the Ollama version. For the same
  prompt on the same machine, the answers are usually the same.

## Project structure

| Path | Responsibility |
| --- | --- |
| `app/main.py` | Command-line entry point, writing the results |
| `app/config.py` | Typed, validated settings |
| `app/utils.py` | Logging and retry helpers |
| `app/schemas.py` | Data models and output format |
| `app/browser.py` | Browser lifecycle and page loading |
| `app/crawler.py` | Visiting a site's best pages and judging the results |
| `app/urls.py` | URL normalisation, crawl scope and relevance scoring |
| `app/robots.py` | `robots.txt` rules and crawl delays |
| `app/content_extractor.py` | Turning HTML into compact, attributed text |
| `app/passages.py` | Splitting text, and choosing the best parts for a budget |
| `app/highlights.py` | Finding the sentences that say what the company is and whom it serves |
| `app/candidates.py` | Finding the people and user groups that a profile should contain |
| `app/prompt.py` | Sources, instructions and answer format for the LLM |
| `app/llm.py` | Ollama client |
| `app/validator.py` | Checking claims against the pages, confidence score |
| `app/leadership.py` | Deciding who works for the company |
| `app/pagetext.py` | Making page text safe for the LLM, and comparing quotations with it |
| `app/enricher.py` | The extraction pipeline for all companies |
| `app/metrics.py` | Tokens, timings and claim statistics |
| `tests/` | Automated tests |
| `output/output.json` | Sample output; everything else in `output/` is ignored by Git |

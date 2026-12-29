# ScoutAI

An autonomous company intelligence and lead enrichment agent. Given a company's
website, ScoutAI crawls the relevant pages, extracts their content and uses a locally
hosted LLM to produce a structured company profile: what the company does, who it is
for, how to contact it and who leads it. Every fact carries the page and the exact
words it is based on.

The LLM only proposes facts, each with its evidence. Deterministic code checks that the
cited page exists, that the quotation is on the website word for word, and that email
addresses, leaders, job titles and LinkedIn profiles are really stated there. It also
calculates the confidence score.

**These checks do not guarantee that a fact is right.** Overviews and audiences are compared
with their quotations by heuristics, such as shared words. A sentence can therefore pass
although it adds or changes a detail.

**Just want to see the result?** Open [output/output.json](output/output.json). It is the
real output for postman.com, supabase.com and vapi.ai, and needs neither Ollama nor any
installation. See [Sample output](#sample-output).

**How good is it?** Measured against 100 reference facts from the companies' own websites,
98.3% of the scored statements match the benchmark (precision), and 57.0% of the facts are
found (recall). F1 is 72.2%. Read these numbers with care:

- An AI model selected and checked the reference facts, and **no person has audited them
  independently**.
- It already knew ScoutAI's output, so the precision may be optimistic.
- Three companies are a small sample.

See [Evaluation](#evaluation) for the details.

## Requirements

- Python 3.11 or newer
- [Ollama](https://ollama.com), for the `--enrich` command

The defaults target a Windows machine with 16 GB of RAM and no dedicated GPU.

## Setup

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m playwright install --only-shell chromium
```

`py -3.11` selects the interpreter explicitly, because plain `python` may point
to an older version. Any newer installed version works too, such as `py -3.13`.

### macOS and Linux

**These commands are documented, but not tested.** ScoutAI has only been run on Windows.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m playwright install --only-shell chromium
```

If Chromium does not start on Linux because system libraries are missing, run
`python -m playwright install-deps chromium`, which needs administrator rights.

### Language model (all systems)

The last command above downloads headless Chromium. Then install [Ollama](https://ollama.com),
make sure that it is running, and download the default model, about 3.3 GB:

```text
ollama pull qwen3.5:4b
```

If the Ollama app is not running in the background, `ollama serve` starts it in a terminal of
its own.

## Run

With the virtual environment activated, the command is the same on every system:

```text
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
Copy-Item .env.example .env   # macOS and Linux: cp .env.example .env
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
hide text are removed, and raw HTML is dropped as soon as a company's pages are prepared.

Logs are meant to contain counts rather than page content, but they can include some:

- With `LOG_LEVEL=DEBUG`, the text extraction library logs pieces of page text even in normal
  runs, and traces of unexpected errors can quote a page.
- At the default level `INFO`, the message of an unusual browser or network error can contain
  text that comes from the page.

**Review logs before you share them publicly.**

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
- `status`: `not_found` means that the visited pages do not say it. Vapi's leadership is an
  example: its leaders are named in blog posts, which the crawler leaves out. The
  [evaluation](#evaluation) shows what else is missing.
- `confidence_score` and `confidence_basis`: the score and the measurements behind it,
  explained under [Confidence score](#confidence-score).

To check the file against the output schema, only the Python packages are needed:

```powershell
python -c "import json; from app.schemas import CompanyProfile; print([str(CompanyProfile.model_validate(c).website_url) for c in json.load(open('output/output.json', encoding='utf-8'))])"
```

`output/metrics.json` is not committed. It holds the timings, token counts and rejected
claims of the last run on your own machine.

## Evaluation

The evaluation compares finished profiles with a benchmark: reference facts with exact
quotations from the companies' own websites. It works offline, takes about a second, and
follows fixed rules. No language model acts as a judge. The facts themselves were selected and
checked with the help of an AI model, and **have not been audited by a person**.

```powershell
python -m app.evaluate --predictions output/output.json --gold evaluation/gold_dataset.json --metrics evaluation/sample_metrics.json --report evaluation/report.json
```

This prints a summary, and writes every single result to
[evaluation/report.json](evaluation/report.json). The same files always give the same report,
so this command leaves the committed one unchanged. The first two paths are the defaults.

- **Without `--report`**, only the summary is printed, and no file is written.
- **Without `--metrics`**, the number of claims that ScoutAI rejected in that run is not known,
  because its output does not say it. It is then `unknown` in the summary and `null` in a
  report. All scores stay the same.

### Results for the sample output

```text
SCORES                     correct  wrong  missed  precision  recall      F1
All facts (micro average)       57      1      43      98.3%   57.0%   72.2%
Mean of 3 companies                                    97.2%   56.4%   70.2%
Mean of 6 fields                                       98.9%   59.0%   71.8%

postman.com                     26      0       8     100.0%   76.5%   86.7%
supabase.com                    20      0      15     100.0%   57.1%   72.7%
vapi.ai                         11      1      20      91.7%   35.5%   51.2%

company_overview                23      0      11     100.0%   67.6%   80.7%
target_audience                 14      1      12      93.3%   53.8%   68.3%
contact_email                    9      0       6     100.0%   60.0%   75.0%
leader_name                      4      0       7     100.0%   36.4%   53.3%
leader_title                     4      0       7     100.0%   36.4%   53.3%
linkedin_profile                 3      0       0     100.0%  100.0%  100.0%

FACTS FOUND       postman.com  supabase.com  vapi.ai
company_overview      8 of 12      10 of 11  5 of 11
target_audience        6 of 7       3 of 13   5 of 6
contact_email          3 of 6        5 of 5   1 of 4
leader_name            3 of 3        1 of 3   0 of 5
leader_title           3 of 3        1 of 3   0 of 5
linkedin_profile       3 of 3             -        -

EVIDENCE                      postman.com       supabase.com            vapi.ai                all
Facts with a citation   13 of 13 (100.0%)  10 of 10 (100.0%)    8 of 8 (100.0%)  31 of 31 (100.0%)
Exact quotations        19 of 19 (100.0%)  11 of 11 (100.0%)  13 of 13 (100.0%)  43 of 43 (100.0%)
Valid source addresses  19 of 19 (100.0%)  11 of 11 (100.0%)  13 of 13 (100.0%)  43 of 43 (100.0%)
Unsupported facts          0 of 13 (0.0%)     0 of 10 (0.0%)      0 of 8 (0.0%)     0 of 31 (0.0%)
Claims rejected before                  2                  2                  3                  7

CONFIDENCE    score  precision  recall     F1  score - F1
postman.com    0.89     100.0%   76.5%  86.7%       +0.02
supabase.com   0.88     100.0%   57.1%  72.7%       +0.15
vapi.ai        0.73      91.7%   35.5%  51.2%       +0.22
```

- **Nearly everything ScoutAI reports matches the benchmark.** 57 of 58 statements do, and all
  43 quotations are on the cited pages word for word. The one mistake is a repetition: Vapi
  has both "Enterprises" and "Global enterprises".
- **What it leaves out is the weak side.** 43 of the 100 facts are missing. Of these, 13 were
  overlooked on pages that it visited, and 18 are only on pages that it did not visit. The
  other 12 are named on visited pages, but mostly as labels in the site menu, which is
  removed as navigation.
- **Leaders and their titles are the weakest fields**, followed by the audience.
- **Postman** has the best profile, with all founders, titles and LinkedIn profiles. Three of
  its six addresses are on pages that were not visited.
- **Supabase** has all addresses, but only 3 of 13 audience groups. The others have pages of
  their own, which were not visited.
- **Vapi** has none of its five leaders. As far as the checked pages show, they are only named
  in blog posts, which the crawler leaves out. The same is true for the positions of
  Supabase's CEO and CTO.
- **The confidence score is higher than F1 for every company**, by 0.02 to 0.22. It says how
  well a profile is supported, and cannot know what is missing.

The extraction was not changed in response to these results.

### What is measured

| Metric | Meaning |
| --- | --- |
| Correct (true positive) | A statement that matches a reference fact |
| Wrong (false positive) | A statement that is not in the benchmark, repeats another one, or names something that was not found on the pages checked |
| Missed (false negative) | A reference fact that the profile does not have |
| Precision | Correct / (correct + wrong) |
| Recall | Correct / (correct + missed) |
| F1 | Harmonic mean of precision and recall |
| Micro average | Adds up all counts first, so every fact has the same weight |
| Macro average | Mean of the companies' or fields' scores, so each of them has the same weight |
| Facts with a citation (`citation_coverage`) | Share of the profile's facts that cite at least one page |
| Exact quotations (`quotation_validity`) | Share of quotations that are on the cited page word for word. White space is ignored. Most pieces of words or addresses are refused, but not all: see below |
| Valid source addresses (`source_url_validity`) | Share of citations whose page is on the company's own website and was loaded in the crawl |
| Unsupported facts (`unsupported_claim_rate`) | Share of facts that are not in any valid quotation. An overview is one fact, but every claim in it has to be quoted |
| Claims rejected before (`rejected_claims`) | Claims of the LLM that ScoutAI itself had left out of the profile |

A score that cannot be calculated, such as the precision of an empty section, is `null` in
the report and `-` in the summary. Macro averages leave it out.

**Whole quotations are recognised by heuristics.** Rules for common word boundaries refuse
`jp@acme.com` as a quotation from `info-jp@acme.com`, for example. They are not a complete,
Unicode-aware tokenization, so some pieces still count as exact quotations:

- `jp@acme.com` can match inside `info/jp@acme.com`.
- `AI` can match inside `AI–native`, which has a dash instead of a hyphen.
- `50` can match inside `50%`.

Statements are matched like this:

- **No similarity scores.** Case, white space, typographic quotes and equivalent forms of a
  web address make no difference. Every other wording has to be listed as an alias in the
  gold dataset, such as "CFO" for "Chief Financial Officer".
- **Names, titles and LinkedIn profiles are separate facts.** The right name with a wrong
  title is one correct statement, one wrong statement and one missed fact.
- **An overview is split into claims.** Each gold claim lists the phrases that express it.
  Informative words that no phrase explains count as wrong. So does a phrase that is negated,
  also in a list such as "no storage or functions". Negations are recognised by lists of words,
  which is a heuristic: "storage is not included" is missed, for example. If it is unclear where
  a negation ends, there is no credit.
- **Failure is not hidden.** If a section failed or a company has no profile, its facts are
  missed.
- **Open questions are not scored**, and neither are fields for which the benchmark has
  nothing about a company.

### The gold dataset

[evaluation/gold_dataset.json](evaluation/gold_dataset.json) has 115 entries. Each one names
the company, the category, the expected value with its approved aliases, the official page,
the exact quotation, a status and notes on what was checked:

| Status | Entries | Meaning |
| --- | --- | --- |
| `verified` | 100 | The quotation was found on the official page and contains the fact. Only these are scored. It does not mean that a person has confirmed them |
| `pending` | 7 | A source or a decision is missing, for example whether AI agents are an audience |
| `unavailable` | 8 | Looked for without success: LinkedIn profiles that were not found on the pages checked |

The facts were collected in three steps:

1. On 29 December 2026, 73 official pages were read in a browser, without any of ScoutAI's
   extraction code. ScoutAI had visited 24 of them. The list is in `pages_checked`.
2. Claude, an AI model, selected the facts by the rules in `selection_rules`, and noted the
   page and the exact words for each.
3. A program looked up each quotation on its page, and checks that it contains the fact. The
   quotations that it found are in `evaluation/sources/`, with the address and the date; the
   pages themselves are not saved. The evaluation does not start if one of the scored
   facts lacks this proof.

**No person has audited the facts yet, and the selection was not blind**: the AI model knew
ScoutAI's output. That can make the results look better than they are, above all the precision. To audit
a fact, open its `source_url` and search for its `quote`. The report and the summary carry this
warning until `human_audited` is set to `true` in the dataset.

### Evaluating another run

```powershell
python -m app.main --enrich postman.com supabase.com vapi.ai
python -m app.evaluation.capture
python -m app.evaluate --metrics output/metrics.json --report output/report.json
```

The second command looks up the quotations of the new profiles on the websites, and saves
which of them it finds. It needs the browser and the internet. Without it, new quotations
count as not checked. If a website has changed in the meantime, the command names the gold
facts that have lost their proof, and they have to be checked again. `--refresh` loads all
pages again, even if nothing new has to be looked for.

`output/metrics.json` belongs to the last run on your own machine. For the sample output,
`evaluation/sample_metrics.json` has the numbers of rejected claims. Metrics of another run
are refused if they can be recognised: the counts have to be possible, they have to fit the
rates in the `confidence_basis` of every profile, and a fingerprint of the predictions has to
match if the file has one.

**The origin of these counts is not verified.** ScoutAI does not write a fingerprint, so metrics
of a similar run could pass. A matching fingerprint only names the predictions. It does not cover
the counts, so changed ones that are possible and fit the rates are not noticed. The summary
and the report say which of the two cases applies. A complete proof would need the extraction
itself to write a fingerprint of its metrics. Only the numbers of rejected claims are affected,
and none of the scores.

### How it is built

```text
gold_dataset.json ---+
                     +--> matching --> scoring, confidence --+
output.json ---------+                                       +--> report.json, summary
                     +--> evidence --------------------------+
sources/*.json ------+
```

The evaluation is a package of its own, `app/evaluation/`. It reads the finished files, uses
none of the rules of the extraction, and nothing in the extraction depends on it. A test
makes sure that it stays this way.

| Module | Responsibility |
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

### What the numbers do not say

- **Recall refers to the selected facts**, not to everything on the websites. Nobody knows
  how many facts there are in total.
- **Three companies are a small sample.** The scores describe these three profiles. In a small
  field such as Vapi's email addresses, a single fact changes the recall by 25 points.
- **They do not calibrate the confidence score.** Whether a confidence of 0.8 can be trusted
  takes many more companies. The report has averages by range of confidence, but only for
  ranges with at least five companies.
- **"Wrong" means "not in the benchmark".** A true fact that the benchmark lacks also counts
  as wrong until someone has checked and added it. The report lists every such case.
- **The benchmark is a snapshot.** Websites change, so a new run can be right and still differ
  from facts of December 2026.
- **Only short quotations are kept, not the pages.** A quotation that is not saved yet has to
  be looked up on the website, which may have changed by then.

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

- **Only what the crawled pages say.** People, addresses and customers that they do not
  mention are not found, even if another page of the website does. Evidence proves that the
  page says something, not that it is true or up to date.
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
| `app/evaluate.py` | Command-line entry point of the evaluation |
| `app/evaluation/` | Measuring profiles against reference facts, see [How it is built](#how-it-is-built) |
| `evaluation/` | Gold dataset, quotations found on the official pages, and the report for the sample output |
| `tests/` | Automated tests |
| `output/output.json` | Sample output; everything else in `output/` is ignored by Git |

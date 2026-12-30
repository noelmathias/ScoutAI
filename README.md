# ScoutAI

An autonomous company intelligence and lead enrichment agent. Given a company's
website, ScoutAI crawls the relevant pages, extracts their content and uses a locally
hosted LLM to produce a structured company profile: what the company does, who it is
for, how to contact it and who leads it. Every fact carries the page and the exact
words it is based on. LinkedIn profiles are the exception: they only say where they were found.

The LLM only proposes facts, each with its evidence. Deterministic code checks that the
cited page exists, that the quotation is on the website word for word, and that email
addresses, leaders and job titles are really stated there. It also calculates the confidence
score.

**LinkedIn profiles are never opened.** Each one is either linked on the company's website next
to the person's name, or, with the optional [Google search](#google-search-optional), taken from
a search result. A profile from a search result is **not verified**, and `output.json` marks it
as `externally_discovered_unverified`.

**These checks do not guarantee that a fact is right.** Overviews and audiences are compared
with their quotations by heuristics, such as shared words. A sentence can therefore pass
although it adds or changes a detail.

**Just want to see the result?** Open [output/output.json](output/output.json). It is the
real output for postman.com, supabase.com and vapi.ai, and needs neither Ollama nor any
installation. See [Sample output](#sample-output).

**How good is it?** Measured against 100 reference facts from the companies' own websites,
87.7% of the scored statements match the benchmark (precision), and 71.0% of the facts are
found (recall). F1 is 78.5%. Read these numbers with care:

- An AI model selected and checked the reference facts, and **no person has audited them
  independently**.
- It already knew ScoutAI's output, so the precision may be optimistic.
- Three companies are a small sample, and ScoutAI was developed with the same three. The numbers
  do not show how well it works for others.

See [Evaluation](#evaluation) for the details.

## Requirements

- Python 3.11 or newer
- [Ollama](https://ollama.com), for the `--enrich` command
- Optional: a [SerpApi](https://serpapi.com) key, to let the crawler search Google. See
  [Google search](#google-search-optional)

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

- `output/output.json`: the company profiles, if none of the companies failed, described under
  [Output format](#output-format)
- `output/metrics.json`: tokens, timings and every rejected claim with the reason.
  Ollama reuses a prompt that it has read shortly before, so `prompt_seconds` is close to
  zero when a run is repeated.

Without a GPU, expect two to four minutes per company. Logs go to stderr. The run
replaces the sample output; `git restore output/output.json` brings it back.

**Results are not lost easily:**

- Every finished company is saved to `output/partial.json` at once. The file stays if the run
  is interrupted, a company fails or the final file cannot be written, and is removed otherwise.
  If a run stops before its first company is finished, the file of an earlier run stays, and
  the log says so.
- `output/output.json` is only replaced if every company of the run succeeded. If one failed,
  all results are in `output/partial.json` and `output/partial_metrics.json`, and an earlier
  `output.json` stays as it was. A company has failed if the LLM gave no usable answer, or if
  one of the four sections could not be worked on. An overview or audience that is still missing
  is a failure too. A few pages that did not load, or missing contacts and leaders, are not.
- The output that a run replaces is kept as `output/previous_output.json`, but only the last one.
  A damaged `output.json` never replaces a complete one that was kept before.
- Files are written next to the old ones first, and only then take their places. A crash or a
  full disk therefore leaves the old file, and never half of a new one. If one of the files is
  open in another program, all of them keep their old content.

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
| 1 | A company or one of its sections could not be processed, or the browser or the LLM is not available |
| 2 | Invalid domain or configuration |
| 130 | A run with `--enrich` was interrupted, for example with Ctrl+C. The companies finished by then are in `output/partial.json` |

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

The crawler is an agent with a budget. It loads the homepage, and then repeats three things:

1. **Measure what is missing.** After every step, the program searches the pages read so far
   for a definition of the company, its user groups, email addresses, leaders and their
   LinkedIn profiles. It uses the same patterns that later point the LLM to these facts.
   What it recognises only steers the crawl, and is not put into the profile.
2. **Choose the next step.** A planner decides between visiting pages and searching Google.
3. **Do it,** and add the new links to those that are waiting.

It stops when nothing is missing, nothing promising is left, or a budget is used up. Three
leaders, three user groups and three addresses count as enough. A smaller company can
therefore have "missing" facts in the log although everything was found.

| Tool | What it does | When |
| --- | --- | --- |
| Visit page | Loads up to `MAX_CONCURRENT_PAGES` pages at once | Chosen by the planner |
| Search Google | Sends one query to SerpApi | Chosen by the planner, if there is a key |
| Discover links | Queues the promising links of a page | After every visit |
| Inspect page | Looks for what a profile needs | After every visit |
| Evaluate gaps | Compares the findings with what is wanted | After every step |

**The planner is a set of rules, not an LLM.** Without a GPU, asking a local model before
every step would slow the crawl down a lot. Rules are also repeatable, and nothing written
on a website can give them orders. This is how they rank links:

- About, team, contact, product and pricing pages come first, recognised by address and link
  text. Pages about something that has already been found count for less, and so does each
  further page from the same category.
- After them come links whose words only hint at something missing, such as an article
  called "Meet our new CTO". A link labelled "Blog" or "News" is opened last, and only while
  leaders are missing and a page is left for an article.
- A team or news list with several pages is followed for at most two more pages, one after the
  other, and only while leaders are missing. Addresses such as `/team?page=2` and
  `/team/page/2` are recognised, and so are links marked or labelled "Next". These pages count
  towards `MAX_PAGES_PER_DOMAIN` like all others. The other page numbers are ignored.
- Logins, translations and other domains are never visited. Links with no recognisable
  purpose are not visited either, nor are duplicates.

`metrics.json` has the history of every company under `navigation`: each step with its
reason, its outcome, what it found and what was still missing. The commands without
`--enrich` print it as well.

### Google search (optional)

Without a key, ScoutAI uses the companies' websites only. To turn searching on, get a key from
[SerpApi](https://serpapi.com/manage-api-key) and add it to `.env`:

```text
SERPAPI_API_KEY=your-key
```

Every search counts towards the quota of your SerpApi plan. There are at most
`MAX_SEARCHES_PER_COMPANY` for each company, also in runs without `--enrich`.
[Results with Google search](#results-with-google-search) shows what searches gained in a
test with three companies, and what they cost.

The crawler only searches for leaders and their LinkedIn profiles, and only once the website's
own links or `MAX_PAGES_PER_DOMAIN` are used up without finding enough of them:

| Query | Purpose |
| --- | --- |
| `site:acme.com (founder OR "co-founder" OR CEO ...)` | Pages of the website that nothing links to |
| `site:acme.com (CFO OR "VP of" ...) (joins OR joined OR welcome)` | Announcements of new executives |
| `site:linkedin.com/in "acme" (founder OR CEO ...)` | Names to look for on the website |
| `site:acme.com "Jane Doe"` | A page that confirms such a name |
| `site:linkedin.com/in "Jane Doe" "acme"` | The profile of a leader whom the website confirms |

The pages found this way are visited one at a time, in this order:

1. Leadership and team pages whose result names a leader of the company who is not known yet.
2. Pages whose result names founders or chief officers who are not known yet, those with the
   most of them first.
3. Pages whose result names another leader who is not known yet.
4. Pages whose results only mention leaders, for as long as leaders are missing.

Of equals, articles come before other pages, and events come last, because most people there
work for other companies. Only pages of the first group are visited at once. The others
wait for the first two searches in the table, so that the few visits go to the best pages and
do not depend on the order of the results.

Customer stories, job offers, documentation and lists of an author's articles are left out.

**A search can add leaders, and nothing else.** `MAX_SEARCH_PAGES_PER_COMPANY` is a budget of its
own, so no page takes the place of one that would be visited without a search. The LLM does not
see these pages together with the others either: the program looks through them for people with
a leading title at the company, and only those are asked about, in a separate request. Engineers
who speak at the company's conference, and guests from other companies, are left out.

**A search result is a lead, not a fact.** Titles and snippets are never used as evidence and
never sent to the LLM. Only pages on the company's own domain are opened, under the same
`robots.txt` rules as all others. LinkedIn is never opened, because it does not allow crawlers.

There is one exception to "not a fact": if the website names a leader without linking a
LinkedIn profile, the profile can come from a search result. The result's title must begin
with exactly that name, the title or snippet must name the company, and no second profile may
match. ScoutAI cannot open the profile to check it.

Every leader with a LinkedIn profile has two more fields in `output.json`:

| `linkedin_url_source` | `linkedin_verification_status` | What is known |
| --- | --- | --- |
| `company_website` | `website_linked` | A page of the company links the profile next to the person's name. That the profile is really theirs, and up to date, has not been checked |
| `search_result` | `externally_discovered_unverified` | Google's result, read through SerpApi, names the person and the company. No page of the company confirms the profile |

What this does and does not prove:

- **Checked against the company's pages:** the leader's name and job title. Their `evidence` is
  about these two, and never about a profile from a search.
- **Only found by a search:** the address of the profile. It can belong to a namesake at the same
  company, or be out of date.
- **Not checked at all:** whether the person still has the job. LinkedIn may show another title
  than the company's page, and ScoutAI does not compare them.

The search behind each profile is in `metrics.json`: for every company,
`claims.linkedin_profiles` has one entry for each LinkedIn profile in the output.

| Field | Meaning |
| --- | --- |
| `name`, `linkedin_url` | As in `output.json` |
| `origin` | The same as `linkedin_url_source` |
| `source_url` | The page that links the profile next to the name; `null` for a search result |
| `search_query`, `search_result_title` | The search that found it, and the title it was accepted for |

If a search fails, the company's crawl goes on without searching. Timeouts and server errors
are tried three times. A rejected key or a used-up quota ends searching for the whole run.
The key is not written to logs, results or error messages.

### Problems with pages

Every page gets an outcome, and a failed page never stops the crawl:

| Outcome | Meaning | Retried |
| --- | --- | --- |
| `success` | Loaded, with usable content | |
| `http_error` | Error status, such as 404 | Only 408, 500, 502, 503 and 504 |
| `timeout` | Did not load in time | Yes |
| `network_error` | Could not be reached | Unless permanent, such as an unknown domain |
| `blocked` | The site refuses automated visitors | Only 429 (too many requests), once, after the pause that the site asks for; not if that is longer than 30 seconds, and with at most two pauses per site |
| `no_content` | Nearly empty, or a "not found" page | No |
| `off_site` | Redirected to a different domain | No |
| `disallowed` | `robots.txt` forbids the homepage, or the page that an address redirects to | No |
| `error` | Unexpected problem in the crawler | No |

If the browser crashes, it is started again and the page loaded once more, at most twice in a
run.

**Pages that build their content with JavaScript** are read once the network is quiet and the
text has stopped growing. Menus, footers and cookie banners do not count as content. If there is
none yet, the crawler waits up to `RENDER_RETRY_MS` longer on the same page, without loading it
again. The result then says `rendering: late`, or `missing` if nothing came. Content that
appears after more than about half a second on a page that already has other text can still be
missed, and so can content that needs scrolling or a click.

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
| `RENDER_RETRY_MS` | `5000` | Further wait, only for a page whose main content is still missing |
| `MAX_PAGES_PER_DOMAIN` | `8` | Maximum pages visited per company, apart from those that only a search found |
| `MAX_PAGE_ATTEMPTS` | `2` | Attempts per page, counting the first |
| `CRAWL_DELAY_MS` | `1000` | Minimum time between page loads on one domain |
| `MAX_NAVIGATION_STEPS` | `60` | Steps per company: a search, or pages loaded together |
| `MAX_NAVIGATION_SECONDS` | `300` | No new step begins after this time |
| `SERPAPI_API_KEY` | none | Turns on Google searches; secret |
| `MAX_SEARCHES_PER_COMPANY` | `5` | Google searches per company; `0` turns them off |
| `MAX_SEARCH_PAGES_PER_COMPANY` | `3` | Pages that only a search found, on top of `MAX_PAGES_PER_DOMAIN` |
| `SEARCH_TIMEOUT_SECONDS` | `20` | Limit for one attempt at a search |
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
   content. If it fails, keeps too little, drops text about people or contacts, or joins
   the entries of a list of people, the text is taken from the HTML with BeautifulSoup
   instead. Words that only the page's layout separates get a space between them.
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
6. **Ask about found leaders.** This step is only needed after a search. If pages that only
   the search has found name leaders whom the profile lacks, a short request asks about these
   people. It shows the LLM the passages that name them. For each person, the LLM either
   confirms the title that the program has read there, or answers that the person does not
   have it at this company. Step 4 checks every confirmed title. If the request fails, the
   profile stays as it is.

The findings of step 2 are candidates, not facts. If the LLM does not report one, it stays
out of the profile. It is then listed under `candidates` in `metrics.json`, and lowers the
confidence score.

| Claim | Accepted if |
| --- | --- |
| Any | The source exists, and the quotation is on that page word for word, apart from white space |
| Overview | The quotation says at least half of it, has the same numbers, and is not a testimonial; names must be on the pages |
| Audience | The quotation names the group, and is not a testimonial or about a single customer, a form or the company's own staff |
| Contact | The program found the address on the site, at the company's own domain or a subdomain. Any other address needs an official contact page that offers it, see below |
| Leader | The page ties name, job title and company together; see below |
| LinkedIn profile | The program found the link next to that person's name. Or a search result names person and company: then it is marked as unverified, see [Google search](#google-search-optional) |

**Email addresses at other domains** can belong to a press agency, but also to a customer or a
cheat. They are accepted if a contact, press, support or legal page of the company offers them as
a contact, and no page says otherwise, for example in a warning about phishing. If the domain
looks like the company's, such as `acme-login.com` or `acme.io`, the page must also link to it.
The output marks these addresses with `"domain": "third_party"` or `"similar"`.

**Things are not an audience.** The LLM sometimes reports "APIs" or "rain and wind" as one. Names
that clearly stand for things only are refused, such as "customer data" or "pricing plans". Names
that could also be an industry are not, such as "payments", "hardware" or "consumer apps".

**Audience segments have a `kind`** where the group's name leaves no doubt. It is set by fixed
rules, not by the LLM, and only if the deciding words are in the quotation:

| `kind` | Examples |
| --- | --- |
| `industry` | Banks, healthcare companies |
| `company_type` | Startups, enterprises, small businesses |
| `role` | Developers, QA engineers, platform teams. Websites say who uses a product, not who decides about buying it, so this is not a buyer role |

Without a `kind`, the name settles nothing, as with "individuals" or "early teams".

**The same segment is listed once,** with up to three quotations from all places that name it.
"Developer teams" are developers, and "global enterprises" are enterprises. Segments stay
apart if their names differ in anything that could matter, such as "growing startups" and
"startups", or "software companies" and "software teams". Listing a group twice is a smaller
mistake than losing one. Names are otherwise left as the page has them. Only an article is
dropped, and a single member becomes the group: "a new startup" is listed as "New startups".

Company websites mention many people with impressive titles who work elsewhere, such as
customers and investors. A leader is therefore only accepted with one of these:

- a statement with the company's name, such as "Jane Doe, General Counsel of Acme"
- an announcement in which the company gives the person the job, such as "Acme is excited to
  welcome Jane Doe as its CTO" or "Jane Doe joined Acme as CTO"
- a name and title under a heading such as "Leadership" or "The founders"
- a name and title followed by a text that says so: "She started Acme in 2014"

The last two do not count next to a quotation, or in places about customers, investors
or partners. The title is always reported as it stands on the page: a "Vice President" does
not become a "President", even if the LLM says so.

Announcements are checked word by word, because "Acme helped Phoenix welcome Jane Doe as its
CTO" is about another company's CTO. Apart from a short description such as "software
veteran", any unknown word between the company, the person and the title leads to a rejection.
So do words such as "if" and "not", or "later" and "left".

A small model often states something true, but picks the wrong passage or page number. If
the pages do contain the proof, that passage becomes the evidence, together with its
heading if the two only make sense together. An exact quotation
with the wrong page number gets the right one, and still lowers the score. Source URLs
always come from the crawl, never from the LLM. If other pages name the same user group,
their statements are added as further evidence.

### Untrusted content

Website text can contain instructions meant for an AI. ScoutAI assumes that such an
attack may succeed in misleading the model, and limits what it can achieve:

- The model has no tools, and its prompt holds nothing but instructions and page text. The
  crawler's planner is not a model, and search results are not part of the prompt.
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

**It is a rule of thumb for how well the evidence supports a profile.** The same measurements
always give the same score. It is not a probability: 0.89 does not mean that 89% of the facts
are right. It is not an F1 score either, because the program cannot know what it has missed.

**A claim that the LLM repeats counts once,** whether it was accepted or rejected, and also if it
comes back in a second answer. Accepted claims are the same if they end up as one entry of the
profile, such as "developers" and "developer teams". If one of the repetitions cites the wrong
page, the claim counts as wrongly cited. Repeating a confirmed claim can therefore never raise
these two shares. Only a quotation from another page can still raise `source_coverage`, because it is
further evidence.

The parts are multiplied, so a strong one cannot make up for a weak one. They keep apart
what can go wrong: information that the website does not have lowers the first line,
unsupported claims the second, and overlooked information the last. The highest score is
0.95, because automatic checks cannot prove that every nuance is right. The
score says how well a profile is supported by the website, not whether the website is
right. The weights are a judgement; they were not fitted to data.

Keep these limits in mind:

- **It has not been calibrated.** In the [evaluation](#evaluation), it is higher than F1 for all
  three companies, by 0.02 to 0.15. Three companies are too few to correct it.
- **It only notices what the program recognises.** `candidate_coverage` covers people and user
  groups. Overlooked email addresses, products or unusual job titles do not lower the score.
- **One leader can count as much as six.** The section is found, and nothing shows that others
  are missing unless a page names them in a way that the program knows.
- **Where a LinkedIn profile comes from has no influence.** Unverified profiles are marked in the
  output, but do not lower the score.
- **The age of a page is not checked,** so an outdated statement counts like a new one.

### Cost

Without searches, no API is paid for, and `metrics.json` reports external costs of zero. With
them it reports the number of searches and no amount, because that depends on your SerpApi
plan. Running a model is not free either: its electricity and hardware costs are not
calculated.

## Sample output

[output/output.json](output/output.json) is committed, so that the results can be
reviewed without running a model. The command under [Run](#run) wrote it on 30 December
2026 with the default settings, `qwen3.5:4b` and a SerpApi key, so it includes the results of
[Google searches](#google-search-optional). Without a key, fewer leaders are found. It was not
edited by hand. Since then, ScoutAI has learned to list the same segment only once. A new run would
therefore call Supabase's "New startup" "New startups", and list Vapi's "Global enterprises"
under "Enterprises".

What to look at for each company:

- `evidence`: the page and the exact words behind every fact. To check one, open the
  `source_url` and search for the `quote`. Websites change, so a quotation can disappear
  after that date.
- `linkedin_url_source` and `linkedin_verification_status`: where a leader's LinkedIn profile
  comes from. Postman's three are linked on its website. Supabase's four and the one of Vapi
  come from search results and are not verified. Vapi's other five leaders have none.
- `status`: every section was found here. That does not mean that it is complete: the
  [evaluation](#evaluation) shows what is missing.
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
SCORES                     correct  wrong  missed  precision  recall     F1
All facts (micro average)       71     10      29      87.7%   71.0%  78.5%
Mean of 3 companies                                    88.0%   70.9%  78.5%
Mean of 6 fields                                       83.3%   80.2%  77.0%

postman.com                     26      0       8     100.0%   76.5%  86.7%
supabase.com                    24      6      11      80.0%   68.6%  73.8%
vapi.ai                         21      4      10      84.0%   67.7%  75.0%

company_overview                23      0      11     100.0%   67.6%  80.7%
target_audience                 14      1      12      93.3%   53.8%  68.3%
contact_email                    9      0       6     100.0%   60.0%  75.0%
leader_name                     11      2       0      84.6%  100.0%  91.7%
leader_title                    11      2       0      84.6%  100.0%  91.7%
linkedin_profile                 3      5       0      37.5%  100.0%  54.5%

FACTS FOUND       postman.com  supabase.com  vapi.ai
company_overview      8 of 12      10 of 11  5 of 11
target_audience        6 of 7       3 of 13   5 of 6
contact_email          3 of 6        5 of 5   1 of 4
leader_name            3 of 3        3 of 3   5 of 5
leader_title           3 of 3        3 of 3   5 of 5
linkedin_profile       3 of 3             -        -

EVIDENCE                      postman.com       supabase.com            vapi.ai                all
Facts with a citation   13 of 13 (100.0%)  13 of 13 (100.0%)  14 of 14 (100.0%)  40 of 40 (100.0%)
Exact quotations        19 of 19 (100.0%)   12 of 14 (85.7%)  19 of 19 (100.0%)   50 of 52 (96.2%)
Valid source addresses  19 of 19 (100.0%)  14 of 14 (100.0%)  19 of 19 (100.0%)  52 of 52 (100.0%)
Unsupported facts          0 of 13 (0.0%)    4 of 13 (30.8%)     1 of 14 (7.1%)    5 of 40 (12.5%)
Claims rejected before                  2                  2                  3                  7

CONFIDENCE    score  precision  recall     F1  score - F1
postman.com    0.89     100.0%   76.5%  86.7%       +0.02
supabase.com   0.89      80.0%   68.6%  73.8%       +0.15
vapi.ai        0.87      84.0%   67.7%  75.0%       +0.12
```

- **Every leader of the benchmark is found**, with the right title: 11 of 11.
- **71 of the 81 scored statements match the benchmark.** The other ten are:
  - five LinkedIn profiles from search results. The benchmark has no profiles for these people,
    and ScoutAI cannot open LinkedIn to check them.
  - the names and titles of Kevin Brolly (Supabase) and Alex Tandy (Vapi). The companies' own
    pages name both, but the benchmark does not.
  - one repetition: Vapi has both "Enterprises" and "Global enterprises". The current version
    lists them as one, but the sample and its scores are from before that change.
- **What it leaves out is still the weak side.** 29 of the 100 facts are missing. Of these, 13
  were overlooked on pages that it visited, 10 are named on another visited page, for example in
  its menu, and 6 are only on pages that it did not visit. Supabase has only 3 of 13 audience
  groups, and six of Postman's and Vapi's ten email addresses are missing.
- **Five of the 40 facts count as unsupported.** These are the five leaders with a LinkedIn
  profile from a search: nothing on the companies' pages proves such a profile. Their names and
  titles do have evidence.
- **Two of the 52 quotations count as not found, although the page shows them:** "Paul
  Copplestone, CEO, Supabase" and "Ant Wilson, CTO, Supabase". They are on lines of their own in
  Supabase's agenda, but the evaluation reads the page as "SupabaseAnt Wilson", and only accepts
  whole words. The rule was not changed to improve the result.
- **The confidence score is higher than F1 for every company**, by 0.02 to 0.15. It says how
  well a profile is supported, and cannot know what is missing.

The crawler, the search and the rules for leaders were developed with these same three
companies. The scores therefore do not show how well ScoutAI works for others.

### Results with Google search

The sample output was made with searches on 30 December 2026. These are its scores, and those of
five earlier runs of 29 December. Each row is a run of its own, and only the first one is in the
repository:

| Run | Correct | Wrong | Missed | Precision | Recall | F1 | Leaders found |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Sample output**, with searches | 71 | 10 | 29 | 87.7% | 71.0% | 78.5% | 11 of 11 |
| Previous sample output, with searches | 71 | 10 | 29 | 87.7% | 71.0% | 78.5% | 11 of 11 |
| Earlier run 1 with searches | 69 | 8 | 31 | 89.6% | 69.0% | 78.0% | 10 of 11 |
| Earlier run 2 with searches | 68 | 10 | 32 | 87.2% | 68.0% | 76.4% | 11 of 11 |
| Earlier run without a search | 54 | 1 | 46 | 98.2% | 54.0% | 69.7% | 4 of 11 |
| Older sample output, without a search | 57 | 1 | 43 | 98.3% | 57.0% | 72.2% | 4 of 11 |

| F1 | Postman | Supabase | Vapi |
| --- | --- | --- | --- |
| **Sample output**, with searches | 86.7% | 73.8% | 75.0% |
| Previous sample output, with searches | 86.7% | 73.8% | 75.0% |
| Earlier run 1 with searches | 86.7% | 73.8% | 73.1% |
| Earlier run 2 with searches | 86.7% | 67.7% | 75.0% |
| Earlier run without a search | 86.7% | 65.4% | 51.2% |
| Older sample output, without a search | 86.7% | 72.7% | 51.2% |

Before relying on these numbers, keep in mind:

- **They look better than they would for other companies.** The search was developed with these
  three. An earlier version of it lowered F1 to 64.2%, and the order in which pages are visited
  was changed once more after run 1.
- **The newest changes did not raise the scores.** Since the previous sample, ScoutAI waits longer
  for late content, survives more kinds of failure, checks email domains more strictly and follows
  lists with several pages. The three websites needed none of it in this run, so the sample has
  the same facts and scores as before. The new `kind` of a segment is not scored.
- **The answers of the model vary.** In run 2 and in the run without a search, the overview of
  Supabase was different, which cost three facts. Nothing else separates the scores of the
  sample from those of run 2.
- **Searches only changed the leaders.** Overviews, audiences and addresses in the sample are
  the same as in the older one without a search.
- **Precision falls**, from 98.3% to 87.7%, for the reasons given above.
- **A title can be out of date.** One event page of Supabase calls Kevin Brolly "Head of
  Customer Success", while the title of the LinkedIn result says "Head of Managed Postgres".
  `output.json` has the title from Supabase's page.
- **It takes longer and uses up a quota.** The sample needed ten searches: five each for
  Supabase and Vapi, and none for Postman, whose website names its leaders. It took eleven and
  a half minutes. Run 1 took about twelve (742 seconds), run 2 six, and the run without a search
  four.

The output of the earlier runs is not part of the repository. To make another one, add a key and see
[Evaluating another run](#evaluating-another-run). Google's results change, and so will the
scores.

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
   extraction code. The run of the older sample output, without a search, had visited
   24 of them; that of the current one visited 26. The list is in `pages_checked`.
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
        "kind": "industry",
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
        "linkedin_url": "https://www.linkedin.com/in/janedoe",
        "linkedin_url_source": "search_result",
        "linkedin_verification_status": "externally_discovered_unverified",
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
  includes an `error`. Every website says what the company does and for whom, so a missing
  overview or audience counts as `failed`. Contacts and leaders can be `not_found`.
- **Facts carry their sources.** Evidence only cites pages that were loaded. A leader's evidence
  is about the name and job title, not about the LinkedIn profile.
- **LinkedIn profiles say where they come from**, in `linkedin_url_source` and
  `linkedin_verification_status`, see [Google search](#google-search-optional). Without a
  profile, `linkedin_url` is `null` and both fields are left out. Files from before these
  fields existed stay valid.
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
- **Some things still pass as an audience,** if the LLM claims them and a page names them. The
  program only refuses what is clearly a thing. It cannot tell whether "security and compliance"
  means departments or features, does not know unusual things such as "snow and ice", product
  names or abstract words such as "growth", and keeps "developers and APIs" for the developers.
- **Only groups that the website names are accepted as audience.** A conclusion that a
  person would draw, such as "fintech companies" from a customer story, is rejected.
- **Lists behind a button stay incomplete.** "Load more" and endless scrolling are not used,
  only links to a next page.
- **Leadership rules are written for English** and rely on common page layouts. The
  company's name is taken from its domain, so a company with a different name can lose
  leaders. People without a stated job title are left out.
- **A page that names a leader is not always accepted as proof.** The company has to be named
  as well. "We welcome Jane Doe as our CFO" and "Jane Doe, CEO" above an article do not say
  whose CFO or CEO that is, because guests also write such texts. Headlines in capitals are
  left out too, since they do not show where a name begins.
- **An old announcement looks like a new one.** "Jane Doe joined Acme as CFO" proves that she
  got the job, not that she still has it. The page's date is not checked. Searches make this
  more likely, because they also find old articles.
- **LinkedIn profiles from a search are not verified.** They are only marked as such. The
  strict comparison of names rules out similar names, but not a namesake at the same company.
- **A search needs luck.** Which pages Google returns, and in which order, changes. Leaders
  on pages that the results do not describe as such are missed. On these pages the program
  only recognises usual titles, so a "Head of Databases" can be left out.
- **Addresses at other domains are often rejected**, even if a company really uses them. They
  are only accepted if a contact, press, support or legal page says so in words that the program
  knows. That page is trusted: if someone can edit it, they can add an address.
- **Injected text can look like an ordinary fact.** If someone can edit a company's page
  to say "Jane Doe is the CEO of Acme", nothing distinguishes that from the truth.
- **Results can change** with the website, the model or the Ollama version. For the same
  prompt on the same machine, the answers are usually the same, but not always: runs on the
  same day gave Supabase two different overviews, which moved its F1 score by 7 points.

## Project structure

| Path | Responsibility |
| --- | --- |
| `app/main.py` | Command-line entry point, writing the results |
| `app/config.py` | Typed, validated settings |
| `app/utils.py` | Logging and retry helpers |
| `app/schemas.py` | Data models and output format |
| `app/browser.py` | Browser lifecycle and page loading |
| `app/crawler.py` | The agent: its loop and tools, visiting pages and judging the results |
| `app/navigation.py` | The agent's state and planner: what to do next, and when to stop |
| `app/gaps.py` | Measuring what is still missing about a company |
| `app/search.py` | Google search through SerpApi, and normalising its results |
| `app/leads.py` | Search queries for leaders, and reading people from the results |
| `app/urls.py` | URL normalisation, crawl scope and relevance scoring |
| `app/pagination.py` | Recognising page links, and finding the next page of a list |
| `app/robots.py` | `robots.txt` rules and crawl delays |
| `app/content_extractor.py` | Turning HTML into compact, attributed text |
| `app/passages.py` | Splitting text, and choosing the best parts for a budget |
| `app/highlights.py` | Finding the sentences that say what the company is and whom it serves |
| `app/candidates.py` | Finding the people and user groups that a profile should contain |
| `app/prompt.py` | Sources, instructions and answer format for the LLM |
| `app/llm.py` | Ollama client |
| `app/validator.py` | Checking claims against the pages, confidence score |
| `app/leadership.py` | Deciding who works for the company |
| `app/contacts.py` | Deciding whose an email address is |
| `app/segments.py` | Telling industries, types of company and roles apart, and finding repeated segments |
| `app/pagetext.py` | Making page text safe for the LLM, and comparing quotations with it |
| `app/enricher.py` | The extraction pipeline for all companies |
| `app/metrics.py` | Tokens, timings and claim statistics |
| `app/evaluate.py` | Command-line entry point of the evaluation |
| `app/evaluation/` | Measuring profiles against reference facts, see [How it is built](#how-it-is-built) |
| `evaluation/` | Gold dataset, quotations found on the official pages, and the report for the sample output |
| `tests/` | Automated tests |
| `output/output.json` | Sample output; everything else in `output/` is ignored by Git |

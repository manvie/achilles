# Achilles

An agentic job-search system. Every morning it collects new roles from several job feeds,
filters them, removes duplicates, checks whether each employer can sponsor a work visa,
and stores the results for review. Later stages will match each job against a candidate's
experience, draft cover letters and outreach notes, and track applications. Nothing is
sent without the candidate's approval.

Built with [LangGraph](https://github.com/langchain-ai/langgraph); runs as a Cloud Run job on
Google Cloud with Postgres (Cloud SQL).

## Pipeline

```
collect ──► filter ──► dedupe ──► sponsor_check ──► store
   │           │          │             │
   │           │          │             └─ UK Home Office register (daily CSV)
   │           │          │                NL IND recognised-sponsor register (monthly)
   │           │          │                DE: EU Blue Card, no licence needed
   │           │          └─ same role across boards → one record
   │           └─ title include/exclude, target cities, max age
   └─ Company careers sites: Greenhouse · Lever · Ashby · Workday · SmartRecruiters ·
      Workable · Personio · Recruitee  (config/companies.yaml)
      Feeds: Arbeitnow (visa sponsorship) · Bundesagentur für Arbeit · HN "Who is hiring?" ·
      Reed.co.uk UK search, free key (opt-in) · Adzuna (opt-in) ·
      public LinkedIn hiring posts via Brave Search (opt-in)
      Job-alert emails via Gmail IMAP: LinkedIn · Indeed · Glassdoor · Welcome to the Jungle ·
      eFinancialCareers (config/alerts.yaml)
```

Design choices:

- **One failing source never sinks the run.** Each source is isolated, and its errors are logged with the run.
- **Cheap filters before LLMs.** Deterministic filtering cuts most postings before any model call.
- **"Unknown" is not "no".** If a sponsor register can't be fetched, jobs are marked `unknown`, never `not_listed`.
- **Legal names ≠ trading names.** Sponsor matching normalises company names, then fuzzy-matches within the same first word.
- **Config, not code.** Role queries, keywords, cities and target companies live in `config/*.yaml`.

## Profile builder (PB)

The candidate's experience lives in one **evidence bank**: a list of facts, each with its numbers,
dates, skills, the candidate's part (built, led, scoped), the sources that state it, and wording
that would overstate it. Matching and cover letters may only claim what a verified fact supports.

```
CV / LinkedIn PDF ──► text ──► unchanged? stop (no model call)
                                  │
                                  ▼
             one Haiku call compares it with the current facts
                                  │
            every item must quote the source, or it is dropped
                                  │
     same → tag the fact with this source      new / changed / contradicted / gone
                                                    → proposal, waits for a decision
```

```bash
achilles profile import  profile.private.yaml   # load or bulk-edit the whole profile
achilles profile ingest  CV_Applied_AI.pdf      # propose changes from a revised CV
achilles profile ingest  Profile.pdf --kind linkedin
achilles profile changes                        # what is waiting, with the source's words
achilles profile accept  12 13 | reject 14
achilles profile export  profile.private.yaml
achilles profile show                           # the bank as the models see it
```

Every fact change is versioned in `fact_history`; nothing is deleted, only retired. Real profiles
stay outside the repo (`*.private.yaml` and PDFs are git-ignored); `examples/sample_profile.yaml`
is an invented candidate for tests and demos.

### The web app

```bash
uv pip install -e '.[ui]'
achilles ui        # opens http://localhost:8501 with three tabs: Main, PB, CL
```

The PB tab shows the whole evidence bank grouped by kind, lets you edit any fact (every save is a
new version), upload a revised CV or LinkedIn PDF and accept or reject what changed, and answer
the questions jobs will ask. The sidebar shows model spend, lessons waiting for approval and recent
activity. It runs locally against the same database, so set `DATABASE_URL` first.

## Job cards and the daily ten (Main)

After the free filters, the morning run sends every new job to Claude Haiku as one Message Batch
(half price), with the instructions and evidence bank prompt-cached, and gets back a **job card**:
required skills, salary, industry, work mode and office days, sponsorship and relocation, language
and clearance, contract type, individual contributor or people manager, experience asked, closing
date, agency or direct, selection stages, benefits, tech stack, culture signals and red flags (in
the advert's own words), and reasons it fits or doesn't.

Code checks every card: quotes must be in the advert, salary numbers must appear in it, and the
score and verdict go through the same rules as the CL matcher. Fully remote jobs are set aside.
Jobs with no description (most alert emails) are listed as unscored, to paste into CL.
At about 100 new jobs a day this costs roughly $1 to $2.50 a month.

```bash
achilles cards          # make cards now (the morning run does this itself)
achilles top            # today's best matches
```
The Main tab shows the daily ten with their cards; "Applied" and "Not interested" are logged as
feedback for the weekly lessons, and "Write a letter" hands the job to CL.

## Job fit and cover letters (Main + CL)

```bash
achilles match  --file advert.txt                 # verdict, fit, gaps, blockers, which CV, interview format
achilles letter --file advert.txt --instruction "lead with governance" --approve
```

Or use the CL tab: paste an advert (or a link), check the fit, write the letter, edit, approve.

**Matching.** One model call lists the advert's requirements and judges each against the evidence
bank. Code then drops any requirement that doesn't quote the advert, removes citations of facts
that don't exist, and computes the score (80% essential, 20% desirable) and the verdict:
Apply (70+), Apply (stretch) (50 to 69) or Skip (below 50, or a stated blocker such as no
sponsorship, clearance or a language requirement). The same advert is never assessed twice.

**Letters.** The writer must cite the facts behind every sentence about the candidate. Code checks
each one: claims cite real facts, every number appears in the cited facts, no "never say" wording,
no visa talk, no contact details, no stock phrases, 250 to 350 words, and an opening that isn't a
near-copy of a recent letter. A cheap second call looks for claims the facts don't support. Up to
two revisions; anything still wrong is shown, never hidden. Every version is kept; approved
letters are saved as Calibri .docx and .pdf in `~/.achilles/letters/`.

## Memory

Two levels, shared by all modules:

| Level | Table | Holds | Used for |
|---|---|---|---|
| 1. What happened | `events` | Every upload, decision, edit, rating and model call | Skipping repeated work; model spend; raw material for lessons |
| 2. What was learned | `lessons` | At most 20 short instructions | Added to the prompts of their module, once approved |

```bash
achilles memory events --module pb
achilles memory reflect main        # propose up to 3 lessons from the last 7 days (one model call)
achilles memory lessons --status proposed
achilles memory accept 3 | reject 4 | retire 2
achilles memory spend               # model spend today and over 30 days
```

A proposed lesson must cite at least three real events; ones citing events that don't exist are
discarded. Lessons do nothing until accepted.

## Scout: the weekly research agent

Every Sunday, Scout looks for what the daily run is missing: company boards worth watching, role
titles worth searching and cities worth adding. It runs as a LangGraph graph:

```
gather -> expand -> plan -> investigate -> verify -> judge -> propose -> reflect
 code     Haiku     Haiku    Haiku+tools    code     Sonnet    table     Haiku
```

| Step | What happens |
|---|---|
| gather | Signals from the data: jobs the user liked, applied to or rejected (with reasons), companies that keep appearing in alert emails, good matches from companies whose board isn't watched, thin cities |
| expand | Your own leads (typed ideas, "More like this" on a job) become concrete leads: a named company, title or city stays one lead, a broad idea becomes up to 3 |
| plan | Haiku picks at most 8 leads of its own, different from yours, skipping anything researched in the last 8 weeks or rejected before |
| investigate | Haiku works each lead in at most 4 steps, choosing one tool per step |
| verify | Code checks every suggestion: its quote must be on a page a tool returned, a company's board must have been checked live and have relevant roles, a role or city must be new |
| judge | One Sonnet call ranks the survivors against the profile, feedback and lessons; at most 10 of Scout's own kept, and every verified lead of yours kept too |
| propose | Stored for a decision in the Main tab (*Scout's suggestions*) |
| reflect | Proposes lessons from the week's feedback; they take effect only once approved |

Tools: `web_search` and `fetch_page` (Tavily; LinkedIn excluded and refused), `find_board`
(detects Greenhouse, Lever, Ashby, SmartRecruiters, Workable, Personio, Recruitee and Workday
boards and fetches them live), `check_sponsor` (UK and NL registers; "unknown" is never "no"),
and `my_history` (what the database already knows about a company).

**Your leads.** Type an idea in *Suggest a lead* (a company, a job title, a city, or something broad
like "fintechs in Amsterdam with ML teams"), or press *More like this* on a job. They wait in a queue
and are researched first in the next weekly run, with their own budget (5 searches, 3 pages and $0.02
each, up to 20 per run, the rest carried over), so they never push out Scout's own 8 leads. Every
lead gets an answer: suggested, with the suggestion to approve, or dropped, with the reason.

Limits per run: 40 searches, 25 page reads, $0.40 of model spend for Scout's own leads (a typical run
is about $0.15), plus your leads' budget.
Approved changes are stored as overrides on top of `config/*.yaml`, used by the daily run from
the next morning, and can be switched off again. Rejection reasons are logged and shown to the
next week's planner.

```bash
achilles scout run          # run now
achilles scout list         # suggestions waiting, and changes in use
achilles scout approve 3    # or: reject 4 --reason "not my kind of company"
achilles scout undo 2       # stop using an approved change
achilles scout suggest "Revolut" --why "a friend says they hire ML people"
achilles scout leads        # your leads: waiting, and the answers from past runs
```

## Optional sources

| Source | Turn on by creating these secrets |
|---|---|
| Job-alert emails | `GMAIL_USER` (your address), `GMAIL_APP_PASSWORD` (a Google app password) |
| LinkedIn hiring posts | `BRAVE_API_KEY` (Brave Search API) |
| Scout's web research | `TAVILY_API_KEY` (free at app.tavily.com) |
| Adzuna | deploy with `ENABLE_ADZUNA=1` once on a paid plan |

Re-run `deploy/deploy.sh` after adding a secret. Switch a feed off with the env var
`ACHILLES_DISABLE=bundesagentur,hackernews,linkedin_posts,email`.

LinkedIn is never crawled. Jobs arrive through LinkedIn's own alert emails, and hiring posts
through public search-engine results.

## Keeping secrets out of the repo

Keys live in Google Secret Manager (cloud) or a git-ignored `.env` (local). Two scans guard the
repo: a [gitleaks](https://github.com/gitleaks/gitleaks) pre-commit hook on your machine, and the
`secrets-scan` GitHub Action on every push, alongside GitHub's own push protection.

## Roadmap

- [x] Daily discovery: sources → filter → dedupe → visa check → Postgres
- [x] Profile builder (PB): one verified evidence bank from CVs and a LinkedIn PDF, versioned
- [x] Two-level memory: an event log, and lessons that take effect only once approved
- [x] Match scoring against the evidence bank (LLM, with a reason for each score)
- [x] Job cards and the daily ten (Haiku, half-price batches, prompt caching)
- [x] Feedback on any job (like, not for me with a reason, applied) and an application tracker
- [x] Cover letters with per-sentence fact citations, checks and revisions
- [x] Scout: a weekly research agent with tools, code verification and human approval
- [ ] Follow-up nudges and interview packs
- [ ] Evals: scoring vs. hand labels; letter quality rubric; cost per job

## Run locally

```bash
pip install -e '.[dev]'
cp .env.example .env            # fill in what you need; .env is never committed
set -a && source .env && set +a
pip install pre-commit && pre-commit install   # secret scan before every commit
pytest                         # offline tests
# database tests too: ACHILLES_TEST_DATABASE_URL=postgresql://... pytest  (a throwaway database)
achilles run --dry-run         # live sources, no database; prints a sample
achilles validate-boards       # check every board in config/companies.yaml
```

## Deploy (Google Cloud)

Prerequisites: a Cloud SQL Postgres instance with an `achilles` database and user, and secrets
`ACHILLES_DB_PASSWORD`, `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` and `ANTHROPIC_API_KEY` in Secret Manager.

```bash
bash deploy/deploy.sh                                       # deploys + schedules daily 06:30
gcloud run jobs execute achilles-daily --region REGION --wait   # run now
```

To see today's jobs, use Cloud SQL Studio (console → SQL → instance → Cloud SQL Studio, database `achilles`):

```sql
SELECT sponsor_status, company, title, location, url
FROM jobs WHERE first_seen_at > now() - interval '1 day'
ORDER BY sponsor_status, company;
```

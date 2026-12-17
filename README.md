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
      Adzuna (opt-in) · public LinkedIn hiring posts via Brave Search (opt-in)
      Job-alert emails via Gmail IMAP: LinkedIn · Indeed · Glassdoor · Welcome to the Jungle ·
      eFinancialCareers (config/alerts.yaml)
```

Design choices:

- **One failing source never sinks the run.** Each source is isolated, and its errors are logged with the run.
- **Cheap filters before LLMs.** Deterministic filtering cuts most postings before any model call.
- **"Unknown" is not "no".** If a sponsor register can't be fetched, jobs are marked `unknown`, never `not_listed`.
- **Legal names ≠ trading names.** Sponsor matching normalises company names, then fuzzy-matches within the same first word.
- **Config, not code.** Role queries, keywords, cities and target companies live in `config/*.yaml`.

## Optional sources

| Source | Turn on by creating these secrets |
|---|---|
| Job-alert emails | `GMAIL_USER` (your address), `GMAIL_APP_PASSWORD` (a Google app password) |
| LinkedIn hiring posts | `BRAVE_API_KEY` (Brave Search API) |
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
- [ ] Match scoring against a "proof bank" of the candidate's projects (LLM, with a reason for each score)
- [ ] Review queue with optional 👍/👎 feedback, fed back into scoring
- [ ] Cover-letter and outreach drafts with a human-approval step (LangGraph interrupt)
- [ ] Application tracker and follow-up nudges
- [ ] Evals: scoring vs. hand labels; letter quality rubric; cost per job

## Run locally

```bash
pip install -e '.[dev]'
cp .env.example .env            # fill in what you need; .env is never committed
set -a && source .env && set +a
pip install pre-commit && pre-commit install   # secret scan before every commit
pytest                         # offline tests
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

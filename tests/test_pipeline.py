from datetime import datetime, timedelta, timezone

from achilles import filters, sponsors
from achilles.config import SearchConfig
from achilles.models import Job
from achilles.sources import adzuna, arbeitnow, ats, guess_country, reed

CFG = SearchConfig.load()
NOW = datetime.now(timezone.utc)


def job(**kw) -> Job:
    base = dict(source="x", external_id="1", company="Monzo", title="Senior Machine Learning Engineer",
                location="London, UK", country="gb", url="https://example.com", posted_at=NOW)
    return Job(**{**base, **kw})


# ---- sources --------------------------------------------------------------

def test_arbeitnow_parse():
    payload = {"data": [{"slug": "ml-engineer-berlin-1", "company_name": "Peec AI", "title": "ML Engineer",
                         "description": "<p>Build <b>models</b></p>", "remote": False,
                         "url": "https://arbeitnow.com/x", "tags": ["IT"], "job_types": ["Full Time"],
                         "location": "Berlin", "created_at": 1796334012}]}
    [j] = arbeitnow.parse(payload, visa_only=True)
    assert (j.company, j.country, j.visa_advertised) == ("Peec AI", "de", True)
    assert j.description == "Build models" and j.posted_at.year == 2026


def test_adzuna_parse():
    payload = {"results": [{"id": 42, "title": "<strong>NLP</strong> Scientist", "description": "...",
                            "redirect_url": "https://adzuna/x", "created": "2026-12-01T09:00:00Z",
                            "company": {"display_name": "Bloomberg"},
                            "location": {"display_name": "London, UK"}, "salary_min": 90000}]}
    [j] = adzuna.parse(payload, country="gb")
    assert j.title == "NLP Scientist" and j.source == "adzuna:gb" and j.salary_min == 90000


def test_reed_parse():
    payload = {"results": [{"jobId": 5521, "employerName": "Wise", "jobTitle": "Lead Data Scientist",
                            "locationName": "London", "minimumSalary": 95000.0, "maximumSalary": 120000.0,
                            "date": "22/12/2026", "jobUrl": "https://www.reed.co.uk/jobs/lead-data-scientist/5521",
                            "jobDescription": "<p>Lead our ML research lab...</p>"}]}
    [j] = reed.parse(payload)
    assert (j.source, j.company, j.country, j.salary_min) == ("reed", "Wise", "gb", 95000.0)
    assert j.posted_at.date().isoformat() == "2026-12-22" and j.description == "Lead our ML research lab..."
    assert reed._date("not a date") is None


def test_ats_parsers():
    gh = {"jobs": [{"id": 7, "title": "Applied Scientist", "absolute_url": "u",
                    "location": {"name": "Amsterdam"}, "content": "&lt;p&gt;Hi&lt;/p&gt;",
                    "updated_at": "2026-12-01T00:00:00-05:00"}]}
    [g] = ats.parse_greenhouse(gh, "Adyen", "adyen")
    assert g.country == "nl" and g.description == "Hi"

    lv = [{"id": "a1", "text": "AI Engineer", "hostedUrl": "u", "createdAt": 1796334012000,
           "categories": {"location": "Paris", "allLocations": ["Paris", "London"]},
           "descriptionPlain": "Do AI", "workplaceType": "hybrid"}]
    [l] = ats.parse_lever(lv, "Mistral AI", "mistral")
    assert l.location == "Paris / London" and l.country == "gb"

    ab = {"jobs": [{"id": "z", "title": "Research Engineer", "location": "Remote",
                    "secondaryLocations": [{"location": "London"}], "isRemote": True,
                    "jobUrl": "u", "descriptionPlain": "x", "publishedAt": "2026-12-02T00:00:00Z"}]}
    [a] = ats.parse_ashby(ab, "ElevenLabs", "elevenlabs")
    assert a.remote and a.country == "gb"


def test_guess_country_ignores_ukraine():
    assert guess_country("Kyiv, Ukraine") is None
    assert guess_country("München, Bayern") == "de"


# ---- filters -------------------------------------------------------------

def test_title_filter():
    assert filters.keep(job(), CFG)[0]
    assert filters.keep(job(title="Lead Applied Scientist, NLP"), CFG)[0]
    assert filters.keep(job(title="Machine Learning Intern"), CFG) == (False, "title")
    assert filters.keep(job(title="Account Executive, AI Platform"), CFG) == (False, "title")
    assert filters.keep(job(title="Backend Engineer"), CFG) == (False, "title")


def test_location_and_age_filter():
    assert filters.keep(job(location="Paris", country=None), CFG) == (False, "location")
    assert filters.keep(job(location="Remote - Berlin", country=None), CFG)[0]
    assert filters.keep(job(posted_at=NOW - timedelta(days=60)), CFG) == (False, "stale")


def test_dedupe_prefers_company_board():
    a = job(source="adzuna:gb", company="Monzo Bank Ltd", description="short")
    b = job(source="greenhouse:monzo", company="Monzo", description="a much fuller description")
    [kept] = filters.dedupe([a, b])
    assert kept.source == "greenhouse:monzo"


# ---- sponsors ------------------------------------------------------------

UK = sponsors.Register(["Monzo Bank Limited", "Bloomberg L.P.", "Deliveroo Hop Ltd", "AI Ltd"], "uk")


def test_register_matching():
    assert UK.match("Monzo") == "Monzo Bank Limited"
    assert UK.match("Bloomberg") == "Bloomberg L.P."
    assert UK.match("Revolut") is None
    assert UK.match("AI") == "AI Ltd"  # exact match is fine...
    assert sponsors.Register(["AI Labs Ltd"], "uk").match("AI") is None  # ...but too short for prefix


def test_classify():
    regs = {"gb": UK, "nl": None}
    assert sponsors.classify(job(), regs).sponsor_status == "listed"
    assert sponsors.classify(job(company="Revolut"), regs).sponsor_status == "not_listed"
    assert sponsors.classify(job(company="Revolut", visa_advertised=True), regs).sponsor_status == "advertised"
    assert sponsors.classify(job(country="nl"), regs).sponsor_status == "unknown"  # register down
    assert sponsors.classify(job(country="de"), regs).sponsor_status == "not_required"


def test_register_parsers():
    csv_text = '"Organisation Name","Town/City","County","Type & Rating","Route"\n"Monzo Bank Ltd","London","","Worker (A rating)","Skilled Worker"\n'
    assert sponsors.parse_uk_csv(csv_text) == ["Monzo Bank Ltd"]
    html = "<table><tr><th>Organisation</th><th>KvK</th></tr><tr><td>Adyen N.V.</td><td>34259528</td></tr></table>"
    assert sponsors.parse_nl_html(html) == ["Adyen N.V."]


# ---- graph end-to-end (offline) ------------------------------------------

def test_graph_dry_run(monkeypatch):
    from achilles import graph
    monkeypatch.setenv("ACHILLES_DISABLE", "bundesagentur,hackernews")
    monkeypatch.delenv("GMAIL_USER", raising=False)
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    monkeypatch.setattr(graph.arbeitnow, "fetch", lambda client: [
        job(source="arbeitnow", company="Peec AI", location="Berlin", country="de", visa_advertised=True),
        job(source="arbeitnow", title="Sales Lead", external_id="2"),
    ])
    monkeypatch.setattr(graph, "load_companies", lambda: [{"name": "Monzo", "ats": "greenhouse", "slug": "monzo"},
                                                         {"name": "Broken", "ats": "lever", "slug": "nope"}])

    def board(client, c):
        if c["slug"] == "nope":
            raise RuntimeError("404")
        return [job(source="greenhouse:monzo")]
    monkeypatch.setattr(graph.ats, "fetch_board", board)
    monkeypatch.setattr(graph.sponsors, "load_uk", lambda client: UK)
    monkeypatch.setattr(graph.sponsors, "load_nl", lambda client: None)

    state = graph.run(dry_run=True)
    assert state["stats"]["collected"] == 3
    assert state["stats"]["filter"] == {"kept": 2, "title": 1}
    assert state["stats"]["sponsor"] == {"not_required": 1, "listed": 1}
    assert {e["source"] for e in state["errors"]} == {"lever:nope", "register:nl"}

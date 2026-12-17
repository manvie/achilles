from datetime import datetime, timezone

from achilles.config import SearchConfig
from achilles.sources import boards, email_alerts, feeds

CFG = SearchConfig.load()


def test_workday_parts_and_dates():
    assert boards.workday_parts("https://bnymellon.wd1.myworkdayjobs.com/en-US/BNY") == \
        ("bnymellon.wd1.myworkdayjobs.com", "bnymellon", "BNY")
    assert boards.workday_parts("https://wd5.myworkdaysite.com/recruiting/acme/Careers")[1:] == ("acme", "Careers")
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    assert boards.workday_posted("Posted 3 Days Ago", now).day == 12
    assert boards.workday_posted("Posted 30+ Days Ago", now).month == 11


def test_workday_detail():
    listing = {"title": "VP, Machine Learning", "externalPath": "/job/London/VP-ML_R123", "postedOn": "Posted Today"}
    detail = {"jobPostingInfo": {"title": "VP, Machine Learning Engineer", "jobReqId": "R123",
                                 "location": "London, United Kingdom", "jobDescription": "<p>Build ML</p>",
                                 "startDate": "2026-12-10", "externalUrl": "https://x/job/R123"}}
    j = boards.parse_workday_detail(detail, "BNY", "bnymellon.wd1.myworkdayjobs.com", "BNY", listing)
    assert (j.country, j.external_id, j.description) == ("gb", "R123", "Build ML")


def test_smartrecruiters_workable_recruitee():
    sr = {"content": [{"id": "744", "name": "Data Scientist", "releasedDate": "2026-12-01T10:00:00.000Z",
                       "location": {"city": "London", "country": "gb", "fullLocation": "London, UK"}}]}
    [a] = boards.parse_smartrecruiters(sr, "Visa", "Visa")
    assert a.country == "gb" and a.url.endswith("/Visa/744")
    wk = {"jobs": [{"title": "ML Engineer", "shortcode": "AB12", "url": "https://apply.workable.com/x/j/AB12/",
                    "locations": [{"city": "Amsterdam", "country": "Netherlands"}], "published_on": "2026-12-02"}]}
    [b] = boards.parse_workable(wk, "X", "x")
    assert b.country == "nl"
    rc = {"offers": [{"id": 9, "title": "AI Engineer", "location": "Berlin, Germany", "country_code": "DE",
                      "careers_url": "u", "description": "<p>x</p>", "published_at": "2026-12-03 09:00:00 UTC"}]}
    [c] = boards.parse_recruitee(rc, "Y", "y")
    assert c.country == "de" and c.posted_at.day == 3


def test_personio():
    xml = """<?xml version="1.0"?><workzag-jobs><position><id>1834171</id><office>Munich</office>
      <additionalOffices><office>Berlin</office></additionalOffices><name>Senior ML Engineer</name>
      <createdAt>2026-12-01T10:00:00+00:00</createdAt><jobDescriptions><jobDescription><name>Role</name>
      <value><![CDATA[<p>LLMs</p>]]></value></jobDescription></jobDescriptions></position></workzag-jobs>"""
    [j] = boards.parse_personio(xml, "Celonis", "celonis")
    assert j.location == "Munich / Berlin" and j.country == "de" and j.description == "LLMs"


def test_bundesagentur():
    payload = {"stellenangebote": [{"refnr": "10000-123-S", "titel": "Machine Learning Engineer (m/w/d)",
                                    "arbeitgeber": "Zalando SE", "arbeitsort": {"ort": "Berlin", "land": "Deutschland"},
                                    "aktuelleVeroeffentlichungsdatum": "2026-12-08"}]}
    [j] = feeds.parse_bundesagentur(payload)
    assert j.country == "de" and j.url.endswith("10000-123-S")


def test_hn_comment():
    c = {"id": 4242, "created_at_i": 1796334012,
         "text": "Acme AI | Senior ML Engineer | London, UK | Onsite | VISA sponsorship available<p>We build LLM tools."}
    j = feeds.parse_hn_comment(c, CFG.title_include)
    assert (j.company, j.title, j.country, j.visa_advertised) == ("Acme AI", "Senior ML Engineer", "gb", True)
    c2 = {"id": 1, "text": "Foo | Data Scientist | Amsterdam | No visa sponsorship<p>..."}
    assert feeds.parse_hn_comment(c2, CFG.title_include).visa_advertised is False
    assert feeds.parse_hn_comment({"id": 2, "text": "just chatting"}, CFG.title_include) is None


def test_brave_posts():
    payload = {"web": {"results": [
        {"title": "Jane Doe on LinkedIn: We're hiring a Senior ML Engineer in London", "description": "Join us",
         "url": "https://www.linkedin.com/posts/janedoe_hiring-ml-activity-123?utm=x"},
        {"title": "Some blog", "url": "https://example.com/x"}]}}
    [j] = feeds.parse_brave(payload, "gb")
    assert j.raw["author"] == "Jane Doe" and "?" not in j.url


def test_email_alert_linkedin():
    html = """<table><tr><td>
      <a href="https://www.linkedin.com/comm/jobs/view/4012345678/?trk=eml"><img src="logo.png"></a>
      <a href="https://www.linkedin.com/comm/jobs/view/4012345678/?trk=eml">Senior Applied Scientist</a>
      <p>Bloomberg · London, England, United Kingdom</p><p>Actively recruiting</p></td></tr>
      <tr><td><a href="https://www.linkedin.com/comm/jobs/view/4099999999/">Lead Data Scientist</a>
      <p>Raylo</p><p>London</p></td></tr></table>"""
    spec = email_alerts.load_alert_config()["senders"]["linkedin"]
    jobs = {j.external_id: j for j in email_alerts.parse_alert_html(html, "linkedin", spec)}
    a, b = jobs["4012345678"], jobs["4099999999"]
    assert (a.title, a.company, a.country) == ("Senior Applied Scientist", "Bloomberg", "gb")
    assert a.url == "https://www.linkedin.com/jobs/view/4012345678"
    assert (b.company, b.location) == ("Raylo", "London")


def test_email_alert_indeed_tracking_link():
    html = '<a href="https://cts.indeed.com/v1/x?url=https%3A%2F%2Fuk.indeed.com%2Frc%2Fclk%3Fjk%3Dabc123def4567890">NLP Engineer</a><div>Monzo - London</div>'
    spec = email_alerts.load_alert_config()["senders"]["indeed"]
    [j] = email_alerts.parse_alert_html(html, "indeed", spec)
    assert j.external_id == "abc123def4567890" and j.title == "NLP Engineer"


def test_location_text_prefilter():
    from achilles import filters
    assert filters.location_text_ok("London", CFG)
    assert filters.location_text_ok("3 Locations", CFG)
    assert filters.location_text_ok("", CFG)
    assert not filters.location_text_ok("California - San Francisco", CFG)
    assert not filters.location_text_ok("Italy - Milan", CFG)

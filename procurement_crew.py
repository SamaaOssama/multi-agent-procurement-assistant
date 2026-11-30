"""
procurement_crew.py
===================

Multi-Agent Procurement Assistant — CrewAI backend.

Four agents run in a strict ``Process.sequential`` pipeline, all sharing one
injected ``CompanyContext``:

    01  Product Discovery & Search Specialist   -> Tavily web search
    02  Product Data & Spec Scraper             -> ScrapeGraph extraction
    03  Procurement & Value Analyst             -> price / spec / value ranking
    04  Executive Report Generator              -> HTML procurement report

Every step is pushed to the UI through a ``ProgressEvent`` callback
(agent_index, status, log_line). A Demo / Mock mode replays the same pipeline
with offline data so the UI can be tested without API keys or rate limits.

Verified against (Nov 2026): crewai 1.15.x, tavily-python 0.7.x,
scrapegraph-py 2.x, gradio 6.x.

Note on ScrapeGraph: ``crewai_tools.ScrapegraphScrapeTool`` still imports
``scrapegraph_py.Client``, which was removed in scrapegraph-py 2.x (the SDK is
now ``ScrapeGraphAI().extract(...)``). It also closes its client after the
first call. So this module wraps the current SDK in a custom CrewAI ``@tool``.
Tavily is wrapped the same way so every discovered URL streams to the UI.
"""

from __future__ import annotations

import datetime as dt
import html
import json
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, Field

REPORT_PATH = Path(__file__).resolve().with_name("procurement_report.html")

# --------------------------------------------------------------------------- #
#  Agent registry (shared with the UI)
# --------------------------------------------------------------------------- #
AGENTS: list[dict[str, str]] = [
    {"code": "01", "name": "Search Agent", "tool": "Tavily Web Search", "accent": "amber"},
    {"code": "02", "name": "Scraper Agent", "tool": "ScrapeGraph Extractor", "accent": "steel"},
    {"code": "03", "name": "Analyst Agent", "tool": "Price & Spec Ranker", "accent": "emerald"},
    {"code": "04", "name": "Report Agent", "tool": "HTML Report Builder", "accent": "violet"},
]

Status = Literal["idle", "running", "done", "error"]
LogKind = Literal["system", "info", "thought", "tool", "url", "json", "success", "error"]


# --------------------------------------------------------------------------- #
#  Company context
# --------------------------------------------------------------------------- #
@dataclass
class CompanyContext:
    """Structured company profile injected into every agent and task."""

    name: str = "Acme Labs"
    industry: str = "Technology"
    budget_per_unit: float = 1800.0
    quantity: int = 15
    currency: str = "USD"
    required_specs: str = "32GB RAM, 1TB SSD, 14-16 inch display"
    priority: str = "Best value"  # "Best value" | "Lowest price"
    preferred_regions: str = "United States, EU"
    preferred_vendors: str = ""
    compliance: str = "3-year warranty minimum, business support line"

    @property
    def total_budget(self) -> float:
        return round(self.budget_per_unit * max(self.quantity, 1), 2)

    def as_prompt_block(self) -> str:
        """The exact block injected into roles, goals and task descriptions."""
        vendors = self.preferred_vendors.strip() or "No fixed vendor list (open market)"
        return (
            "=== COMPANY CONTEXT ===\n"
            f"Company: {self.name}\n"
            f"Industry: {self.industry}\n"
            f"Budget cap: {self.currency} {self.budget_per_unit:,.0f} per unit "
            f"x {self.quantity} units = {self.currency} {self.total_budget:,.0f} total\n"
            f"Required specs: {self.required_specs}\n"
            f"Decision priority: {self.priority}\n"
            f"Preferred regions: {self.preferred_regions}\n"
            f"Preferred vendors: {vendors}\n"
            f"Compliance & quality priorities: {self.compliance}\n"
            "======================="
        )


PRESETS: dict[str, dict[str, Any]] = {
    "Enterprise Tech Startup": {
        "name": "Northbeam Software",
        "industry": "B2B SaaS",
        "budget_per_unit": 1800,
        "quantity": 15,
        "required_specs": "32GB RAM, 1TB SSD, 14-16 inch display, Linux-friendly",
        "priority": "Best value",
        "preferred_regions": "United States, Canada",
        "preferred_vendors": "",
        "compliance": "3-year warranty minimum, next-business-day support",
        "query": "15 developer laptops with 32GB RAM under $1,800 each",
    },
    "Healthcare Clinic": {
        "name": "Riverside Family Clinic",
        "industry": "Healthcare",
        "budget_per_unit": 650,
        "quantity": 8,
        "required_specs": "27 inch, IPS, antimicrobial or wipe-safe housing, VESA mount",
        "priority": "Best value",
        "preferred_regions": "United States",
        "preferred_vendors": "",
        "compliance": "Medical-grade or wipe-safe, 3-year warranty, HIPAA-friendly privacy filter",
        "query": "8 wipe-safe 27 inch clinical display monitors under $650 each",
    },
    "University Research Lab": {
        "name": "Halden University — Vision Lab",
        "industry": "Higher education research",
        "budget_per_unit": 4200,
        "quantity": 4,
        "required_specs": "24GB+ VRAM GPU, 64GB RAM, 2TB NVMe, Ubuntu support",
        "priority": "Lowest price",
        "preferred_regions": "United States, EU",
        "preferred_vendors": "",
        "compliance": "Education pricing preferred, on-site warranty, quiet under load",
        "query": "4 deep learning GPU workstations with 24GB VRAM under $4,200 each",
    },
}


def context_from_preset(preset: str) -> CompanyContext:
    data = {k: v for k, v in PRESETS[preset].items() if k != "query"}
    return CompanyContext(**data)


# --------------------------------------------------------------------------- #
#  Progress events
# --------------------------------------------------------------------------- #
@dataclass
class ProgressEvent:
    agent_index: Optional[int]
    status: Optional[Status]
    log_line: str
    kind: LogKind = "info"
    payload: Any = None
    ts: str = field(default_factory=lambda: dt.datetime.now().strftime("%H:%M:%S"))


Emitter = Callable[[ProgressEvent], None]


def _noop(_: ProgressEvent) -> None:  # pragma: no cover
    pass


# --------------------------------------------------------------------------- #
#  Structured outputs passed between tasks
# --------------------------------------------------------------------------- #
class CandidateProduct(BaseModel):
    title: str = Field(description="Product listing title")
    url: str = Field(description="Direct product page URL")
    vendor: str = Field(description="Retailer or vendor name / domain")
    snippet: str = Field(default="", description="Why this matches the request")


class CandidateList(BaseModel):
    search_queries: list[str] = Field(default_factory=list)
    candidates: list[CandidateProduct]


class ScrapedProduct(BaseModel):
    name: str
    vendor: str
    url: str
    unit_price: Optional[float] = Field(default=None, description="Unit price as a number")
    currency: str = "USD"
    specs: list[str] = Field(default_factory=list, description="Key technical specs, short phrases")
    warranty: str = ""
    shipping: str = ""
    availability: str = ""


class ScrapedCatalog(BaseModel):
    products: list[ScrapedProduct]


class RankedProduct(ScrapedProduct):
    rank: int
    price_score: float = Field(description="0-10, higher is cheaper")
    spec_score: float = Field(description="0-10, fit against required specs")
    value_score: float = Field(description="0-10, capability per dollar")
    overall_score: float = Field(description="0-10 weighted by the company priority")
    total_cost: Optional[float] = None
    within_budget: bool = True
    verdict: str = Field(default="", description="One-line verdict")
    pros: list[str] = Field(default_factory=list)
    cons: list[str] = Field(default_factory=list)


class ProcurementAnalysis(BaseModel):
    ranked: list[RankedProduct]
    recommended: str = Field(description="Name of the #1 recommended product")
    runner_up_tradeoffs: str = Field(description="What you give up / gain with the runner-up")
    methodology: str = Field(description="How scores were weighted")


class ReportNarrative(BaseModel):
    headline: str
    executive_summary: str
    recommendation: str
    next_steps: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)


@dataclass
class CrewResult:
    mode: Literal["live", "demo"]
    context: CompanyContext
    query: str
    candidates: CandidateList
    catalog: ScrapedCatalog
    analysis: ProcurementAnalysis
    narrative: ReportNarrative
    report_html: str
    report_path: Path
    elapsed_s: float


# --------------------------------------------------------------------------- #
#  Keys / LLM
# --------------------------------------------------------------------------- #
def _gemini_key() -> Optional[str]:
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


def _scrapegraph_key() -> Optional[str]:
    return os.getenv("SGAI_API_KEY") or os.getenv("SCRAPEGRAPH_API_KEY")


def missing_live_keys() -> list[str]:
    missing = []
    if not (os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY") or _gemini_key()):
        missing.append("GEMINI_API_KEY (or OPENAI / ANTHROPIC)")
    if not os.getenv("TAVILY_API_KEY"):
        missing.append("TAVILY_API_KEY")
    if not _scrapegraph_key():
        missing.append("SGAI_API_KEY")
    return missing


def resolve_llm(model_override: Optional[str] = None):
    """LLM_MODEL overrides; otherwise Anthropic, then OpenAI, then Gemini (free tier)."""
    from crewai import LLM

    model = model_override or os.getenv("LLM_MODEL")
    if not model:
        if os.getenv("ANTHROPIC_API_KEY"):
            model = "anthropic/claude-sonnet-4-6"
        elif os.getenv("OPENAI_API_KEY"):
            model = "openai/gpt-4.1-mini"
        else:
            model = "gemini/gemini-3.8-flash"
    return LLM(model=model, temperature=0.2)


GEMINI_BACKUP_MODEL = "gemini/gemini-flash-lite-latest"
_TRANSIENT_MARKERS = ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "overloaded", "high demand", "rate limit")


def _is_transient(exc: BaseException) -> bool:
    msg = str(exc)
    return any(m.lower() in msg.lower() for m in _TRANSIENT_MARKERS)


def _using_free_tier_llm() -> bool:
    model = os.getenv("LLM_MODEL", "")
    if model:
        return model.startswith("gemini/")
    return not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY"))


# --------------------------------------------------------------------------- #
#  Tools (custom @tool wrappers that also stream to the UI)
# --------------------------------------------------------------------------- #
_EMIT_LOCK = threading.Lock()
_ACTIVE_EMIT: Emitter = _noop
_ACTIVE_CTX: Optional[CompanyContext] = None
_SEEN_URLS: set[str] = set()  # every URL Tavily actually returned during this run
_SEEN_INFO: dict[str, dict] = {}  # normalised url -> Tavily title / snippet
_SEEN_RAW: dict[str, str] = {}  # normalised -> URL exactly as Tavily returned it


def _norm_url(u: str) -> str:
    from urllib.parse import unquote

    u = unquote((u or "").strip())
    m = re.match(r"(https?://)([^/]+)(.*)", u, re.I)
    if not m:
        return u.rstrip("/")
    return (m.group(1).lower() + m.group(2).lower() + m.group(3)).rstrip("/")


def _match_seen(url: str) -> Optional[str]:
    """Exact match against Tavily URLs, or repair a URL the LLM mangled while copying
    (e.g. '15-6' -> '15.6'). Returns the canonical Tavily URL or None."""
    import difflib

    n = _norm_url(url)
    if n in _SEEN_URLS:
        return _SEEN_RAW.get(n, url)
    best = difflib.get_close_matches(n, list(_SEEN_URLS), n=1, cutoff=0.9)
    return _SEEN_RAW.get(best[0]) if best else None


_NON_RETAIL_DOMAINS = (
    "reddit.com", "youtube.com", "pricehistory.app", "camelcamelcamel.com",
    "pricespy.co.uk", "windowstip.com", "notebookcheck.net",
    "facebook.com", "instagram.com", "x.com", "twitter.com", "tiktok.com", "pinterest.com",
)


def _availability_penalty(avail: str) -> float:
    a = (avail or "").lower()
    if any(k in a for k in ("out of stock", "unavailable", "backorder", "sold out", "discontinued")):
        return 1.5
    if "unverified" in a:
        return 1.0
    return 0.0


_USED_MARKERS = ("used", "refurbished", "renewed", "open box", "open-box", "pre-owned", "grade a", "grade b")


def _is_used(r: "ScrapedProduct") -> bool:
    text = f"{r.name} {r.availability} {r.url}".lower()
    return any(re.search(rf"\b{re.escape(m)}\b", text) for m in _USED_MARKERS)


def _penalties(r: "RankedProduct", ctx: CompanyContext) -> list[tuple[str, float]]:
    out = []
    if r.unit_price is None:
        out.append(("no verified price", 3.0))
    elif r.unit_price > ctx.budget_per_unit:
        out.append(("over budget", 2.0))
    av = _availability_penalty(r.availability)
    if av >= 1.5:
        out.append(("out of stock / backordered", av))
    elif av:
        out.append(("price only from a search result", av))
    if _is_used(r):
        out.append(("used / refurbished", 1.0))
    return out


def _verdict(r: "RankedProduct", pens: list[tuple[str, float]]) -> str:
    issues = ", ".join(name for name, _ in pens)
    if r.rank == 1:
        return "Recommended: highest overall score" + (f" (note: {issues})" if issues else "")
    if r.rank == 2:
        return "Runner-up" + (f": {issues}" if issues else ": close alternative")
    return f"Outranked: {issues}" if issues else "Viable but outranked"


def _analysis_guardrail(result: Any):
    """Make the ranking consistent with the rubric: recompute each overall score from
    its price/spec/value scores, apply the penalties, then re-rank. Verdicts and the
    runner-up note are rewritten from the final numbers so the report never
    contradicts itself."""
    data = _as_model(result, ProcurementAnalysis)
    ctx = _ACTIVE_CTX
    if data is None or not data.ranked or ctx is None:
        return (True, result)
    w = (0.60, 0.20, 0.20) if ctx.priority.lower().startswith("lowest") else (0.25, 0.35, 0.40)
    pens = {}
    for r in data.ranked:
        if r.unit_price is not None:
            r.within_budget = r.unit_price <= ctx.budget_per_unit
            r.total_cost = round(r.unit_price * ctx.quantity, 2)
        pens[id(r)] = _penalties(r, ctx)
        score = w[0] * r.price_score + w[1] * r.spec_score + w[2] * r.value_score
        score -= sum(v for _, v in pens[id(r)])
        r.overall_score = round(max(0.0, min(10.0, score)), 1)
    previous_top = min(data.ranked, key=lambda r: r.rank).name
    data.ranked.sort(key=lambda r: r.overall_score, reverse=True)
    rank_words = ("top-ranked", "runner-up", "top pick", "recommended", "#1", "#2", "than the")
    for i, r in enumerate(data.ranked, 1):
        r.rank = i
        r.verdict = _verdict(r, pens[id(r)])
        # model-written pros/cons that compare against the old ranking would now be wrong
        r.pros = [x for x in r.pros if not any(k in x.lower() for k in rank_words)]
        r.cons = [x for x in r.cons if not any(k in x.lower() for k in rank_words)]
        for name, _ in pens[id(r)]:
            label = name[0].upper() + name[1:]
            if not any(name.split()[0] in c.lower() for c in r.cons):
                r.cons.append(label)
    data.recommended = data.ranked[0].name
    if data.recommended != previous_top:
        _emit(ProgressEvent(2, None, f"Guardrail: re-ranked by the scoring rubric — #1 is now "
                            f"{_clip(data.recommended, 60)}", "error"))
    if len(data.ranked) > 1:
        a, b = data.ranked[0], data.ranked[1]
        bp = ", ".join(n for n, _ in pens[id(b)]) or "no penalties"
        ap = ", ".join(n for n, _ in pens[id(a)]) or "no penalties"
        data.runner_up_tradeoffs = (
            f"{_clip(b.name, 60)} scores {b.overall_score}/10 vs {a.overall_score}/10 "
            f"(price {b.price_score} vs {a.price_score}, spec {b.spec_score} vs {a.spec_score}, "
            f"value {b.value_score} vs {a.value_score}; penalties: {bp} vs {ap})."
        )
    else:
        data.runner_up_tradeoffs = "Only one product had readable data, so there is no runner-up to compare."
    data.methodology = (
        f"Overall = {int(w[0]*100)}% price + {int(w[1]*100)}% spec fit + {int(w[2]*100)}% value "
        f"({ctx.priority}). Penalties: −3.0 no verified price, −2.0 over the per-unit budget, "
        "−1.5 out of stock or backordered, −1.0 price only from a search result, −1.0 used or "
        "refurbished. Ranked by overall score."
    )
    return (True, data)


_LAST_PRODUCTS: list["ScrapedProduct"] = []  # what the scraper returned (for the analyst guardrail)

_LISTING_PATTERNS = ("/clp/", "/s?", "/search", "/browse/", "/category/", "/collections/", "/c/", "?q=", "?k=")


def _is_listing_page(url: str) -> bool:
    u = (url or "").lower()
    return any(p in u for p in _LISTING_PATTERNS)


_SCRAPED: dict[str, dict] = {}       # url -> what the scraping tools really returned
_LAST_CANDIDATES: list[str] = []     # candidate URLs kept by the search step
_SCRAPE_LOCK = threading.Lock()


def _scrape_url(url: str) -> dict:
    """ScrapeGraph extraction with Tavily Extract fallback. Cached per run."""
    with _SCRAPE_LOCK:
        if url in _SCRAPED:
            return _SCRAPED[url]
    from scrapegraph_py import ScrapeGraphAI

    _emit(ProgressEvent(1, None, f"scrapegraph.extract({url})", "tool"))
    os.environ.setdefault("SGAI_TIMEOUT", "45")  # fail fast instead of the SDK's 120s default
    sgai = ScrapeGraphAI(api_key=_scrapegraph_key())
    res, err = None, None
    try:
        res = sgai.extract(
            "Extract the product name (short: brand + model + key config, max "
            "80 characters, no marketing text), seller/vendor, current unit price as a "
            "number, currency, the key technical specifications as short "
            "phrases, warranty terms, shipping terms and stock availability.",
            url=url,
            schema=ScrapedProduct.model_json_schema(),
        )
    except Exception as exc:
        err = exc
    finally:
        sgai.close()
    if res is None or res.status != "success" or not res.data or not res.data.json_data:
        err = err or (res.error if res is not None else "unknown error") or "empty result"
        _emit(ProgressEvent(1, None, f"ScrapeGraph failed for {url}: {_clip(str(err), 120)} — "
                            "falling back to Tavily Extract", "error"))
        out = json.loads(_tavily_extract_fallback(url))
    else:
        out = dict(res.data.json_data)
        out.setdefault("url", url)
        _emit(ProgressEvent(1, None, f"structured product from {_domain(url)}", "json", payload=out))
    with _SCRAPE_LOCK:
        _SCRAPED[url] = out
    return out


_PRICE_RE = re.compile(r"\$\s?([0-9]{1,2},?[0-9]{3}(?:\.[0-9]{2})?|[0-9]{3}(?:\.[0-9]{2})?)")


def _price_from_text(text: str) -> Optional[float]:
    for m in _PRICE_RE.finditer(text or ""):
        v = float(m.group(1).replace(",", ""))
        if 100 <= v <= 20000:
            return v
    return None


def _product_from_scrape(url: str, data: dict, llm: Optional[ScrapedProduct]) -> Optional[ScrapedProduct]:
    """Build the product from what the tool really returned; the LLM's version only
    fills gaps and never supplies a price the page didn't show."""
    if "error" in data:
        info = _SEEN_INFO.get(_norm_url(url), {})
        price = _price_from_text(info.get("content", ""))
        if info.get("title") and price:  # page unreadable, but the search result lists a price
            return ScrapedProduct(name=_clip(info["title"], 80), vendor=_domain(url), url=url,
                                  unit_price=price, availability="Unverified (price from search result)")
        return None
    if "page_text" in data:  # Tavily Extract fallback: plain text only
        price = _price_from_text(data["page_text"])
        if llm is not None:
            if llm.unit_price is None or (price and abs(llm.unit_price - price) / price > 0.25):
                llm.unit_price = price
            llm.url = url
            return llm
        title = (data["page_text"].strip().splitlines() or [_domain(url)])[0]
        return ScrapedProduct(name=_clip(title, 80), vendor=_domain(url), url=url, unit_price=price)
    fields = {k: v for k, v in data.items() if k in ScrapedProduct.model_fields and v not in (None, "", [])}
    fields["url"] = url
    fields.setdefault("vendor", _domain(url))
    fields.setdefault("name", llm.name if llm else _domain(url))
    if isinstance(fields.get("unit_price"), str):
        fields["unit_price"] = _price_from_text("$" + fields["unit_price"].lstrip("$"))
    if isinstance(fields.get("specs"), str):
        fields["specs"] = [x.strip() for x in fields["specs"].split(",") if x.strip()]
    try:
        return ScrapedProduct(**fields)
    except Exception:
        return llm


_STOPWORDS = {"the", "and", "with", "for", "laptop", "notebook", "business", "inch", "new", "buy", "shop", "gb", "tb", "ssd", "ram"}


def _tokens(t: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (t or "").lower()) if len(w) > 2 and w not in _STOPWORDS}


def _sanity_check(p: ScrapedProduct) -> ScrapedProduct:
    """Catch the scraper grabbing the wrong thing from a page (a banner, an ad, a
    bundle): fix names that don't match the search result, drop absurd prices, and
    try harder to find a price when the page extraction had none."""
    info = _SEEN_INFO.get(_norm_url(p.url), {})
    title = info.get("title") or ""
    junk = ("no content", "not available", "n/a", "unknown", "none")
    if not p.vendor or any(j in p.vendor.lower() for j in junk):
        p.vendor = _domain(p.url)
    for f in ("warranty", "shipping", "availability"):
        if any(j in (getattr(p, f) or "").lower() for j in junk):
            setattr(p, f, "")
    if title and len(_tokens(p.name)) < 2:  # e.g. just "Dell"
        p.name = _clip(title, 80)
    if title and not (_tokens(p.name) & _tokens(title)):
        _emit(ProgressEvent(1, None, f"name '{_clip(p.name, 40)}' doesn't match the listing — using "
                            f"'{_clip(title, 60)}'", "error"))
        p.name = _clip(title, 80)
        p.unit_price = None  # the scraper read the wrong element, so its price is suspect too
    ctx = _ACTIVE_CTX
    cap = ctx.budget_per_unit if ctx else None
    if p.unit_price is not None and cap and not (0.1 * cap <= p.unit_price <= 2.5 * cap):
        _emit(ProgressEvent(1, None, f"price {p.unit_price:,.0f} for {_clip(p.name, 40)} is implausible — "
                            "discarded", "error"))
        p.unit_price = None
    if p.unit_price is None:
        cached = _SCRAPED.get(p.url, {})
        text = cached.get("page_text")
        if text is None:  # structured extraction without a price: read the page text too
            try:
                text = json.loads(_tavily_extract_fallback(p.url)).get("page_text")
            except Exception:
                text = None
        price = _price_from_text(text or "")
        source = "page text"
        if price is None and info.get("content"):
            price, source = _price_from_text(info["content"]), "search snippet"
        if price is not None and cap and 0.1 * cap <= price <= 2.5 * cap:
            p.unit_price = price
            _emit(ProgressEvent(1, None, f"price {price:,.0f} for {_clip(p.name, 40)} found in the {source}", "info"))
    return p


def _scrape_guardrail(result: Any):
    """The scraper agent must not invent products. Every candidate URL gets really
    scraped (in parallel, here, for any the agent skipped), and the catalog is rebuilt
    from the tool outputs."""
    from concurrent.futures import ThreadPoolExecutor

    data = _as_model(result, ScrapedCatalog)
    llm_by_url = {}
    if data is not None:
        for p in data.products:
            real = _match_seen(p.url) or p.url
            llm_by_url[_norm_url(real)] = p
    if not _LAST_CANDIDATES:  # fall back to whatever the tools actually touched
        _LAST_CANDIDATES[:] = list(_SCRAPED.keys())[:8]
    todo = [u for u in _LAST_CANDIDATES if u not in _SCRAPED]
    if todo:
        _emit(ProgressEvent(1, None, f"Guardrail: {len(todo)} candidate page(s) were not scraped by the "
                            "agent — scraping them now.", "error"))
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(_scrape_url, todo))
    products = []
    for url in _LAST_CANDIDATES:
        p = _product_from_scrape(url, _SCRAPED.get(url, {"error": "missing"}), llm_by_url.get(_norm_url(url)))
        if p is not None:
            products.append(p)
    with ThreadPoolExecutor(max_workers=4) as pool:
        products = list(pool.map(_sanity_check, products))
    invented = [u for u in llm_by_url if u not in {_norm_url(x) for x in _LAST_CANDIDATES}]
    if invented:
        _emit(ProgressEvent(1, None, f"Guardrail: removed {len(invented)} product(s) that were not scraped.", "error"))
    if not products:
        return (True, result)
    catalog = ScrapedCatalog(products=products)
    priced = sum(p.unit_price is not None for p in products)
    _emit(ProgressEvent(1, None, f"{len(products)} products verified against the pages, {priced} with a price", "info"))
    return (True, catalog)


def _tavily_extract_fallback(url: str) -> str:
    """Second-chance extraction: Tavily Extract returns the page text, and the scraper
    agent turns it into the structured product itself."""
    try:
        from tavily import TavilyClient

        res = TavilyClient(api_key=os.environ["TAVILY_API_KEY"]).extract(
            urls=[url], extract_depth="advanced", format="text", timeout=30
        )
        items = res.get("results") or []
        if not items or not items[0].get("raw_content"):
            raise RuntimeError("no content returned")
        text = items[0]["raw_content"][:6000]
    except Exception as exc:
        _emit(ProgressEvent(1, None, f"Tavily Extract also failed for {url}: {_clip(str(exc), 120)}", "error"))
        return json.dumps({"url": url, "error": "page could not be read; skip this product"})
    _emit(ProgressEvent(1, None, f"page text from {_domain(url)} via Tavily Extract ({len(text)} chars)", "tool"))
    return json.dumps({
        "url": url,
        "source": "tavily_extract",
        "instructions": "Read this page text and fill name, vendor, unit_price (number, the current "
                        "selling price only — never guess), currency, specs, warranty, shipping, availability.",
        "page_text": text,
    }, ensure_ascii=False)


def _analysis_completeness_guardrail(result: Any):
    """Keep the analysis faithful to the scraped data: every scraped product is ranked,
    and prices/URLs/terms always come from the scraper, never from the analyst."""
    data = _as_model(result, ProcurementAnalysis)
    if data is None or not _LAST_PRODUCTS:
        return (True, result)
    by_url = {_norm_url(p.url): p for p in _LAST_PRODUCTS}
    by_name = {_norm_name(p.name): p for p in _LAST_PRODUCTS}
    seen = set()
    for r in data.ranked:
        src = by_url.get(_norm_url(r.url)) or by_name.get(_norm_name(r.name))
        if src is None:
            continue
        seen.add(_norm_url(src.url))
        r.url, r.unit_price, r.vendor = src.url, src.unit_price, src.vendor or r.vendor
        r.warranty = src.warranty or r.warranty
        r.shipping = src.shipping or r.shipping
        r.availability = src.availability or r.availability
        r.specs = src.specs or r.specs
    missing = [p for p in _LAST_PRODUCTS if _norm_url(p.url) not in seen]
    if missing:
        prices = [p.unit_price for p in _LAST_PRODUCTS if p.unit_price]
        lo, hi = (min(prices), max(prices)) if prices else (0, 0)
        for p in missing:
            ps = 5.0 if not p.unit_price or hi == lo else round(4 + 6 * (hi - p.unit_price) / (hi - lo), 1)
            data.ranked.append(RankedProduct(
                **p.model_dump(), rank=len(data.ranked) + 1, price_score=ps, spec_score=5.0,
                value_score=ps, overall_score=0.0, verdict="Not reviewed by the analyst — scored on price only",
            ))
        _emit(ProgressEvent(2, None, f"Guardrail: added {len(missing)} scraped product(s) the analyst left out.", "error"))
    return (True, data)


def _norm_name(n: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (n or "").lower())[:40]


def _as_model(result: Any, cls):
    """CrewAI leaves outputs unexported while guardrails run, so `.pydantic` can be
    None here: parse it from the raw text instead."""
    data = getattr(result, "pydantic", None)
    if isinstance(data, cls):
        return data
    raw = getattr(result, "raw", None) or ""
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        return cls.model_validate_json(m.group(0))
    except Exception:
        try:
            return cls.model_validate(json.loads(m.group(0)))
        except Exception:
            return None


def _search_guardrail(result: Any):
    """Reject search output that wasn't grounded in real Tavily results."""
    if not _SEEN_URLS:
        _emit(ProgressEvent(0, None, "Guardrail: no Tavily search was run — asking the agent to search.", "error"))
        return (False, "You did not call the Tavily Product Search tool. Call it now with 2-4 focused "
                       "queries and return ONLY URLs that appear in its results.")
    data = _as_model(result, CandidateList)
    if data is None:
        return (True, result)
    kept = []
    for c in data.candidates:
        real = _match_seen(c.url)
        if real and _is_listing_page(real):
            _emit(ProgressEvent(0, None, f"Guardrail: dropped listing/category page {real}", "error"))
            continue
        if real:
            c.url = real
            kept.append(c)
    dropped = len(data.candidates) - len(kept)
    if not kept:
        _emit(ProgressEvent(0, None, "Guardrail: none of the URLs came from Tavily — retrying.", "error"))
        return (False, "None of the URLs you returned appear in the Tavily results. Return only URLs "
                       "copied exactly from the Tavily Product Search output.")
    _LAST_CANDIDATES[:] = [c.url for c in kept][:8]
    for c in kept:
        _SEEN_INFO.setdefault(_norm_url(c.url), {}).setdefault("title", c.title)
    if dropped:
        _emit(ProgressEvent(0, None, f"Guardrail: dropped {dropped} URL(s) not found in Tavily results.", "error"))
    data.candidates = kept
    return (True, data)


def _emit(ev: ProgressEvent) -> None:
    try:
        _ACTIVE_EMIT(ev)
    except Exception:  # UI problems must never kill the crew
        pass


def _build_tools():
    from crewai.tools import tool

    @tool("Tavily Product Search")
    def tavily_product_search(query: str, max_results: int = 6) -> str:
        """Search the web (e-commerce stores, vendor sites, B2B resellers) for
        product listings that match a procurement query. Returns JSON with
        title, url and content snippet per result. Run several focused queries
        to cover multiple vendors."""
        from tavily import TavilyClient

        _emit(ProgressEvent(0, None, f'tavily.search("{query}")', "tool"))
        client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
        res = client.search(
            query=query,
            search_depth="advanced",
            max_results=max(1, min(int(max_results), 10)),
            include_answer=False,
            exclude_domains=list(_NON_RETAIL_DOMAINS),
        )
        items = [
            {
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "content": (r.get("content") or "")[:400],
            }
            for r in res.get("results", [])
        ]
        for it in items:
            _SEEN_URLS.add(_norm_url(it["url"]))
            _SEEN_RAW[_norm_url(it["url"])] = it["url"]
            _SEEN_INFO[_norm_url(it["url"])] = it
            _emit(ProgressEvent(0, None, it["url"], "url", payload=it))
        return json.dumps(items, ensure_ascii=False)

    @tool("ScrapeGraph Product Extractor")
    def scrapegraph_extract_product(url: str) -> str:
        """Extract structured product data from ONE product page URL: name,
        vendor, unit price (number), currency, key technical specs, warranty,
        shipping terms and availability. Returns JSON."""
        if _SEEN_URLS:
            real = _match_seen(url)
            if real and real != url:
                _emit(ProgressEvent(1, None, f"repaired URL copied with a typo → {real}", "info"))
                url = real
        if _SEEN_URLS and not _match_seen(url):
            _emit(ProgressEvent(1, None, f"skipped {url}: not in the search results", "error"))
            return json.dumps({"url": url, "error": "URL was not returned by the search step; only "
                               "scrape URLs from the previous task's candidate list."})
        return json.dumps(_scrape_url(url), ensure_ascii=False)

    return tavily_product_search, scrapegraph_extract_product


# --------------------------------------------------------------------------- #
#  Live CrewAI pipeline
# --------------------------------------------------------------------------- #
def _build_crew(ctx: CompanyContext, query: str, model: Optional[str] = None):
    from crewai import Agent, Crew, Process, Task

    llm = resolve_llm(model)
    tavily_tool, scrape_tool = _build_tools()
    block = ctx.as_prompt_block()

    searcher = Agent(
        role=f"Product Discovery & Search Specialist for {ctx.name}",
        goal=(
            f"Find 5-8 real product pages from at least 3 different vendors that "
            f"satisfy '{query}' within {ctx.name}'s constraints."
        ),
        backstory=(
            "A sourcing specialist who knows which retailers and B2B resellers "
            "carry business-grade stock and how to phrase searches that land on "
            f"product pages instead of reviews.\n\n{block}"
        ),
        tools=[tavily_tool],
        llm=llm,
        max_iter=8,
        verbose=False,
    )
    scraper = Agent(
        role="Product Data & Spec Scraper",
        goal="Turn each candidate URL into clean, structured price and spec data.",
        backstory=(
            "A meticulous data engineer. Never guesses a price: if the page does "
            f"not show one, the price is left empty.\n\n{block}"
        ),
        tools=[scrape_tool],
        llm=llm,
        max_iter=12,
        verbose=False,
    )
    analyst = Agent(
        role="Procurement & Value Analyst",
        goal=(
            f"Rank every product on price, spec fit and overall value for "
            f"{ctx.name}, weighted by the priority '{ctx.priority}'."
        ),
        backstory=(
            "A procurement analyst who has signed off on seven-figure hardware "
            "purchases and explains trade-offs plainly to finance and IT."
            f"\n\n{block}"
        ),
        llm=llm,
        verbose=False,
    )
    reporter = Agent(
        role="Executive Report Generator",
        goal="Write the executive narrative for the procurement report.",
        backstory=(
            "Writes for a CFO who reads one page. Concrete numbers, no hype, "
            f"clear recommendation.\n\n{block}"
        ),
        llm=llm,
        verbose=False,
    )

    t_search = Task(
        description=(
            f"Procurement request: '{query}'.\n{block}\n\n"
            "You MUST call the Tavily Product Search tool with 2-4 focused queries "
            "(vary vendor names / model families). Keep only direct product "
            "pages (not reviews, forums or category pages) from at least 3 "
            "vendors. Use retailer or vendor product pages only: no price trackers, "
            "comparison sites, forums or reviews. Prefer the preferred regions and vendors when given."
        ),
        expected_output="6-8 single-product pages (not category or search pages) from at least 4 vendors, with title, url, vendor and a short match note.",
        agent=searcher,
        output_pydantic=CandidateList,
        guardrail=_search_guardrail,
        guardrail_max_retries=2,
    )
    t_scrape = Task(
        description=(
            "For EACH candidate URL from the previous task, call the ScrapeGraph "
            "Product Extractor tool once, copying the URL exactly. If the tool returns "
            "page_text instead of structured data, build the product from that text. "
            "Drop only pages that fail completely or show no single product. "
            f"\n{block}"
        ),
        expected_output="A list of structured products with price, specs, warranty, shipping, availability.",
        agent=scraper,
        context=[t_search],
        output_pydantic=ScrapedCatalog,
        guardrail=_scrape_guardrail,
    )
    t_analyze = Task(
        description=(
            f"Compare and rank every scraped product for the request '{query}'.\n"
            f"{block}\n\n"
            "Score each 0-10 on price, spec fit (against required specs and "
            "compliance priorities) and value (capability per dollar). Weight "
            "the overall score by the decision priority: 'Lowest price' -> price "
            "60/spec 20/value 20; 'Best value' -> price 25/spec 35/value 40. "
            "Penalise products over the per-unit budget. total_cost = unit_price "
            f"x {ctx.quantity}. Rank 1 is the recommendation; explain the "
            "runner-up trade-off in one or two sentences. Rank EVERY product from the "
            "previous task — do not drop any."
        ),
        expected_output="A complete ranked analysis with scores, verdicts, pros, cons.",
        agent=analyst,
        context=[t_scrape],
        output_pydantic=ProcurementAnalysis,
        guardrails=[_analysis_completeness_guardrail, _analysis_guardrail],
        guardrail_max_retries=2,
    )
    t_report = Task(
        description=(
            "Write the narrative for the HTML procurement report: a headline, an "
            "executive summary (3-4 sentences, with total cost vs budget), the "
            "final purchasing recommendation, 3 next steps and up to 3 risks."
            f"\n{block}"
        ),
        expected_output="Report narrative fields.",
        agent=reporter,
        context=[t_analyze],
        output_pydantic=ReportNarrative,
    )
    tasks = [t_search, t_scrape, t_analyze, t_report]
    agents = [searcher, scraper, analyst, reporter]
    return agents, tasks


def _run_live(ctx: CompanyContext, query: str, emit: Emitter, model: Optional[str] = None) -> CrewResult:
    from crewai import Crew, Process
    from crewai.agents.parser import AgentAction, AgentFinish

    global _ACTIVE_EMIT, _ACTIVE_CTX
    t0 = time.time()
    agents, tasks = _build_crew(ctx, query, model)
    current = {"i": 0}

    def step_callback(step: Any) -> None:
        i = current["i"]
        if isinstance(step, AgentAction):
            if step.thought and not _is_boilerplate_thought(step.thought):
                emit(ProgressEvent(i, None, _clip(step.thought, 260), "thought"))
            if step.tool:
                emit(ProgressEvent(i, None, f"→ {step.tool}", "info"))
        elif isinstance(step, AgentFinish):
            emit(ProgressEvent(i, None, "final answer drafted", "info"))

    def task_callback(output: Any) -> None:
        i = current["i"]
        data = getattr(output, "pydantic", None)
        # Surface each task's structured result in the log (and the card counters)
        if i == 0 and isinstance(data, CandidateList):
            emit(ProgressEvent(i, None, f"{len(data.candidates)} candidate product pages kept", "info"))
        elif i == 1 and isinstance(data, ScrapedCatalog):
            _LAST_PRODUCTS[:] = list(data.products)
            emit(ProgressEvent(i, None, f"{len(_LAST_PRODUCTS)} products ready for analysis", "info"))
        elif i == 2 and isinstance(data, ProcurementAnalysis):
            for r in sorted(data.ranked, key=lambda r: r.rank):
                price = f"{r.currency} {r.unit_price:,.0f}" if r.unit_price is not None else "no price"
                flag = "" if r.within_budget else "  · over budget"
                emit(ProgressEvent(i, None, f"#{r.rank}  {_clip(r.name, 70)} — overall {r.overall_score}/10, "
                                   f"{price}{flag}", "info"))
            emit(ProgressEvent(i, None, f"Runner-up trade-off: {data.runner_up_tradeoffs}", "thought"))
        emit(ProgressEvent(i, "done", f"{AGENTS[i]['name']} finished", "success"))
        current["i"] = i + 1
        if current["i"] < len(AGENTS):
            nxt = current["i"]
            emit(ProgressEvent(nxt, "running", f"{AGENTS[nxt]['name']} started", "system"))

    crew = Crew(
        agents=agents,
        tasks=tasks,
        process=Process.sequential,
        step_callback=step_callback,
        task_callback=task_callback,
        # Gemini's free tier allows only a few requests per minute; pace the crew.
        max_rpm=8 if _using_free_tier_llm() else None,
        verbose=False,
    )

    with _EMIT_LOCK:
        _ACTIVE_EMIT, _ACTIVE_CTX = emit, ctx
        _SEEN_URLS.clear()
        _SEEN_RAW.clear()
        _SEEN_INFO.clear()
        _LAST_PRODUCTS.clear()
        _SCRAPED.clear()
        _LAST_CANDIDATES.clear()
        try:
            emit(ProgressEvent(0, "running", "Search Agent started", "system"))
            crew.kickoff()
        finally:
            _ACTIVE_EMIT, _ACTIVE_CTX = _noop, None

    candidates = tasks[0].output.pydantic or CandidateList(candidates=[])
    catalog = tasks[1].output.pydantic or ScrapedCatalog(products=[])
    analysis = tasks[2].output.pydantic
    narrative = tasks[3].output.pydantic
    if analysis is None or narrative is None:
        raise RuntimeError("Crew finished without structured analysis/report output.")
    analysis.ranked.sort(key=lambda p: p.rank)

    report = render_report_html(ctx, query, analysis, narrative, catalog, mode="live")
    REPORT_PATH.write_text(report, encoding="utf-8")
    return CrewResult("live", ctx, query, candidates, catalog, analysis, narrative,
                      report, REPORT_PATH, time.time() - t0)


# --------------------------------------------------------------------------- #
#  Demo / mock pipeline
# --------------------------------------------------------------------------- #
# Fictional vendors on .example domains: demo prices are illustrative only.
_DEMO_CATALOGS: dict[str, list[dict[str, Any]]] = {
    "laptop": [
        dict(name="Aster Pro 14 — 32GB / 1TB", vendor="Northwind Tech Supply", region="United States",
             url="https://northwind.example/p/aster-pro-14-32gb", price=1649,
             specs=["Intel Core Ultra 7 155H", "32GB LPDDR5x", "1TB NVMe SSD", "14\" 2.8K OLED", "Ubuntu certified"],
             warranty="3-year on-site, next business day", shipping="Free, 3-5 business days",
             availability="In stock (120+)", fit=9.1),
        dict(name="Kestrel 16 Developer Edition", vendor="Contoso Direct", region="United States",
             url="https://contoso-direct.example/kestrel-16-dev", price=1789,
             specs=["AMD Ryzen 9 8945HS", "32GB DDR5", "1TB NVMe SSD", "16\" 2.5K 165Hz", "RTX 4060 8GB"],
             warranty="3-year depot", shipping="Free, 5-7 business days",
             availability="In stock (40)", fit=9.4),
        dict(name="Lumen Slim 15 (32GB)", vendor="Fabrikam Business", region="Canada",
             url="https://fabrikam-business.example/lumen-slim-15", price=1399,
             specs=["Intel Core Ultra 5 125H", "32GB LPDDR5", "512GB NVMe SSD", "15.6\" FHD IPS"],
             warranty="1-year standard (+$129 for 3-year)", shipping="$25 flat, 2-4 business days",
             availability="In stock (300+)", fit=6.8),
        dict(name="Corvid X14 Workstation", vendor="Tailspin Pro IT", region="EU",
             url="https://tailspin-pro.example/corvid-x14", price=1949,
             specs=["Intel Core Ultra 9 185H", "32GB DDR5", "2TB NVMe SSD", "14\" 3K 120Hz", "ISV certified"],
             warranty="3-year on-site + accidental damage", shipping="Free, 7-10 business days",
             availability="Backorder, ships in 2 weeks", fit=9.7),
        dict(name="Pinnacle Air 14 Business", vendor="Wingtip Resellers", region="United States",
             url="https://wingtip.example/pinnacle-air-14", price=1529,
             specs=["AMD Ryzen 7 8840U", "32GB LPDDR5x", "1TB NVMe SSD", "14\" 2.2K IPS", "Linux friendly"],
             warranty="3-year depot", shipping="Free, 3-5 business days",
             availability="In stock (85)", fit=8.4),
    ],
    "monitor": [
        dict(name="ClearView 27 Clinical (CV27M)", vendor="Medline-style Supply Co.", region="United States",
             url="https://clinicsupply.example/cv27m", price=619,
             specs=["27\" QHD IPS", "Antimicrobial housing", "IP32 front", "VESA 100", "Privacy filter incl."],
             warranty="3-year advance replacement", shipping="Free, 3-5 business days",
             availability="In stock (60)", fit=9.5),
        dict(name="Halcyon 27 Wipe-Safe", vendor="Northwind Tech Supply", region="United States",
             url="https://northwind.example/p/halcyon-27-ws", price=489,
             specs=["27\" FHD IPS", "Sealed bezel, wipe-safe", "VESA 100", "USB-C 65W"],
             warranty="3-year standard", shipping="Free, 2-4 business days",
             availability="In stock (200+)", fit=8.0),
        dict(name="Contoso Care 27Q", vendor="Contoso Direct", region="United States",
             url="https://contoso-direct.example/care-27q", price=559,
             specs=["27\" QHD IPS", "Antimicrobial coating", "VESA 100", "Height-adjust stand"],
             warranty="3-year standard", shipping="Free, 5-7 business days",
             availability="In stock (35)", fit=8.7),
        dict(name="Fabrikam Office 27", vendor="Fabrikam Business", region="Canada",
             url="https://fabrikam-business.example/office-27", price=289,
             specs=["27\" FHD VA", "Standard plastic housing", "VESA 75"],
             warranty="1-year standard", shipping="$15 flat, 2-4 business days",
             availability="In stock (500+)", fit=4.9),
        dict(name="MedVue 27 Diagnostic-Lite", vendor="Tailspin Pro IT", region="EU",
             url="https://tailspin-pro.example/medvue-27", price=749,
             specs=["27\" QHD IPS, DICOM preset", "Antimicrobial housing", "IP54 front", "VESA 100"],
             warranty="5-year advance replacement", shipping="Free, 7-10 business days",
             availability="Ships in 10 days", fit=9.8),
    ],
    "workstation": [
        dict(name="Forge ML-1 (RTX 4090 24GB)", vendor="Tailspin Pro IT", region="EU",
             url="https://tailspin-pro.example/forge-ml1", price=3990,
             specs=["RTX 4090 24GB", "Ryzen 9 7950X", "64GB DDR5", "2TB NVMe", "Ubuntu 24.04 preloaded"],
             warranty="3-year on-site", shipping="Free, 7-10 business days",
             availability="Build-to-order, 2 weeks", fit=9.2),
        dict(name="Contoso Studio WS-A6000", vendor="Contoso Direct", region="United States",
             url="https://contoso-direct.example/studio-ws-a6000", price=6890,
             specs=["RTX A6000 48GB", "Xeon w5-2455X", "128GB ECC", "2TB NVMe"],
             warranty="3-year on-site", shipping="Free, 5-7 business days",
             availability="In stock (6)", fit=9.9),
        dict(name="Northwind Lab Tower 24", vendor="Northwind Tech Supply", region="United States",
             url="https://northwind.example/p/lab-tower-24", price=3640,
             specs=["RTX 4090 24GB", "Core i9-14900K", "64GB DDR5", "2TB NVMe", "Quiet case (32 dBA)"],
             warranty="3-year depot", shipping="Free, 3-5 business days",
             availability="In stock (12)", fit=8.9),
        dict(name="Wingtip EDU Compute 3090", vendor="Wingtip Resellers", region="United States",
             url="https://wingtip.example/edu-compute-3090", price=2790,
             specs=["RTX 3090 24GB (refurb)", "Ryzen 9 5950X", "64GB DDR4", "2TB NVMe"],
             warranty="1-year refurb warranty", shipping="Free, 3-5 business days",
             availability="In stock (9)", fit=7.1),
        dict(name="Fabrikam DeepBox Pro", vendor="Fabrikam Business", region="Canada",
             url="https://fabrikam-business.example/deepbox-pro", price=4150,
             specs=["RTX 4090 24GB", "Threadripper 7960X", "64GB DDR5", "4TB NVMe", "Education pricing"],
             warranty="3-year on-site", shipping="$80, 5-7 business days",
             availability="In stock (4)", fit=9.6),
    ],
}


def _pick_catalog(query: str, ctx: CompanyContext) -> list[dict[str, Any]]:
    q = f"{query} {ctx.required_specs}".lower()
    if any(k in q for k in ("monitor", "display", "screen")) and "laptop" not in q:
        return _DEMO_CATALOGS["monitor"]
    if any(k in q for k in ("workstation", "gpu", "vram", "deep learning", "server")):
        return _DEMO_CATALOGS["workstation"]
    return _DEMO_CATALOGS["laptop"]


def score_products(ctx: CompanyContext, catalog: list[dict[str, Any]]) -> ProcurementAnalysis:
    """Deterministic ranking used by demo mode (mirrors the analyst's rubric)."""
    prices = [p["price"] for p in catalog]
    lo, hi = min(prices), max(prices)
    span = max(hi - lo, 1)
    regions = ctx.preferred_regions.lower()
    vendors = ctx.preferred_vendors.lower()
    weights = (0.60, 0.20, 0.20) if ctx.priority.lower().startswith("lowest") else (0.25, 0.35, 0.40)

    raw_value = [p["fit"] / p["price"] for p in catalog]
    v_lo, v_hi = min(raw_value), max(raw_value)
    v_span = max(v_hi - v_lo, 1e-9)

    ranked: list[RankedProduct] = []
    for p, rv in zip(catalog, raw_value):
        price_s = 4 + 6 * (hi - p["price"]) / span
        value_s = 4 + 6 * (rv - v_lo) / v_span
        overall = weights[0] * price_s + weights[1] * p["fit"] + weights[2] * value_s
        within = p["price"] <= ctx.budget_per_unit
        cons, pros = [], []
        if not within:
            overall -= 2.0
            cons.append(f"Over budget by {ctx.currency} {p['price'] - ctx.budget_per_unit:,.0f}/unit")
        if p["region"].lower() in regions or (vendors and p["vendor"].lower() in vendors):
            overall += 0.3
            pros.append(f"Ships from preferred region ({p['region']})")
        if "1-year" in p["warranty"].lower():
            overall -= 0.6
            cons.append("Only 1-year warranty as standard")
        elif "3-year" in p["warranty"].lower() or "5-year" in p["warranty"].lower():
            pros.append(p["warranty"])
        if "backorder" in p["availability"].lower() or "weeks" in p["availability"].lower():
            cons.append(f"Lead time: {p['availability']}")
        if p["fit"] >= 9:
            pros.append("Meets or exceeds every required spec")
        elif p["fit"] < 7:
            cons.append("Misses part of the required spec list")
        ranked.append(RankedProduct(
            name=p["name"], vendor=p["vendor"], url=p["url"], unit_price=float(p["price"]),
            currency=ctx.currency, specs=p["specs"], warranty=p["warranty"],
            shipping=p["shipping"], availability=p["availability"], rank=0,
            price_score=round(price_s, 1), spec_score=round(p["fit"], 1),
            value_score=round(value_s, 1), overall_score=round(max(min(overall, 10), 0), 1),
            total_cost=float(p["price"] * ctx.quantity), within_budget=within,
            pros=pros[:3], cons=cons[:3],
        ))
    ranked.sort(key=lambda r: r.overall_score, reverse=True)
    for i, r in enumerate(ranked, 1):
        r.rank = i
        r.verdict = (
            "Recommended — best overall fit for the brief" if i == 1 else
            "Runner-up — strong alternative" if i == 2 else
            "Over budget — exclude unless specs are mandatory" if not r.within_budget else
            "Viable but outranked"
        )
    top, second = ranked[0], ranked[1]
    delta = (second.unit_price or 0) - (top.unit_price or 0)
    tradeoff = (
        f"{second.name} is {ctx.currency} {abs(delta):,.0f}/unit "
        f"{'more' if delta > 0 else 'cheaper'} ({ctx.currency} {abs(delta) * ctx.quantity:,.0f} "
        f"across {ctx.quantity} units) with a spec score of {second.spec_score} vs "
        f"{top.spec_score}; {('the saving' if delta < 0 else 'the extra spec headroom')} "
        f"doesn't outweigh the recommended option under a '{ctx.priority}' priority."
    )
    w = weights
    return ProcurementAnalysis(
        ranked=ranked,
        recommended=top.name,
        runner_up_tradeoffs=tradeoff,
        methodology=(
            f"Overall = {int(w[0]*100)}% price + {int(w[1]*100)}% spec fit + "
            f"{int(w[2]*100)}% value ({ctx.priority}). −2.0 if over the per-unit "
            "budget, −0.6 for 1-year warranties, +0.3 for preferred regions."
        ),
    )


def _demo_narrative(ctx: CompanyContext, query: str, a: ProcurementAnalysis) -> ReportNarrative:
    top = a.ranked[0]
    total = top.total_cost or 0
    headroom = ctx.total_budget - total
    in_budget = sum(r.within_budget for r in a.ranked)
    return ReportNarrative(
        headline=f"Buy {ctx.quantity} × {top.name} from {top.vendor}",
        executive_summary=(
            f"The crew searched {len({r.vendor for r in a.ranked})} vendors and compared "
            f"{len(a.ranked)} products against {ctx.name}'s brief: “{query}”. "
            f"{in_budget} of {len(a.ranked)} options fit the {ctx.currency} "
            f"{ctx.budget_per_unit:,.0f} per-unit cap. {top.name} ranks first with an "
            f"overall score of {top.overall_score}/10, for a total of {ctx.currency} "
            f"{total:,.0f} — {ctx.currency} {abs(headroom):,.0f} "
            f"{'under' if headroom >= 0 else 'over'} the {ctx.currency} {ctx.total_budget:,.0f} budget."
        ),
        recommendation=(
            f"Approve a purchase order for {ctx.quantity} units of {top.name} at "
            f"{ctx.currency} {top.unit_price:,.0f} each from {top.vendor}. "
            f"Keep {a.ranked[1].name} as the fallback if stock or lead time changes."
        ),
        next_steps=[
            f"Request a volume quote from {top.vendor} for {ctx.quantity}+ units",
            "Confirm warranty terms in writing against the compliance list",
            "Lock delivery date and asset-tagging with IT before PO release",
        ],
        risks=[
            "Prices and stock levels change daily; re-check before signing",
            *(c for c in top.cons[:1]),
            "Volume discounts not yet negotiated — final cost may be lower",
        ][:3],
    )


def _run_demo(ctx: CompanyContext, query: str, emit: Emitter, speed: float = 1.0) -> CrewResult:
    t0 = time.time()
    pause = lambda s: time.sleep(s * speed)  # noqa: E731
    catalog = _pick_catalog(query, ctx)

    # 01 — search
    emit(ProgressEvent(0, "running", "Search Agent started", "system"))
    pause(0.5)
    emit(ProgressEvent(0, None, f"Planning searches for “{query}” within {ctx.currency} "
                       f"{ctx.budget_per_unit:,.0f}/unit and {ctx.preferred_regions}.", "thought"))
    queries = [query, f"{query.split(' under ')[0]} business edition buy", f"{ctx.required_specs.split(',')[0]} B2B reseller"]
    for q in queries:
        pause(0.55)
        emit(ProgressEvent(0, None, f'tavily.search("{q}")', "tool"))
    cands = []
    for p in catalog:
        pause(0.3)
        emit(ProgressEvent(0, None, p["url"], "url", payload={"title": p["name"], "url": p["url"]}))
        cands.append(CandidateProduct(title=p["name"], url=p["url"], vendor=p["vendor"],
                                      snippet=", ".join(p["specs"][:2])))
    candidates = CandidateList(search_queries=queries, candidates=cands)
    pause(0.4)
    emit(ProgressEvent(0, "done", f"Search Agent finished — {len(cands)} product pages from "
                       f"{len({c.vendor for c in cands})} vendors", "success"))

    # 02 — scrape
    emit(ProgressEvent(1, "running", "Scraper Agent started", "system"))
    pause(0.4)
    emit(ProgressEvent(1, None, "Extracting price, specs, warranty, shipping and stock from each page.", "thought"))
    products = []
    for p in catalog:
        pause(0.6)
        emit(ProgressEvent(1, None, f"scrapegraph.extract({p['url']})", "tool"))
        sp = ScrapedProduct(name=p["name"], vendor=p["vendor"], url=p["url"], unit_price=float(p["price"]),
                            currency=ctx.currency, specs=p["specs"], warranty=p["warranty"],
                            shipping=p["shipping"], availability=p["availability"])
        products.append(sp)
        pause(0.25)
        emit(ProgressEvent(1, None, f"structured product from {_domain(p['url'])}", "json",
                           payload=sp.model_dump(exclude={"currency"})))
    scraped = ScrapedCatalog(products=products)
    emit(ProgressEvent(1, "done", f"Scraper Agent finished — {len(products)} products structured", "success"))

    # 03 — analyse
    emit(ProgressEvent(2, "running", "Analyst Agent started", "system"))
    pause(0.5)
    emit(ProgressEvent(2, None, f"Weighting by priority “{ctx.priority}”; checking each unit price "
                       f"against {ctx.currency} {ctx.budget_per_unit:,.0f}.", "thought"))
    analysis = score_products(ctx, catalog)
    for r in analysis.ranked:
        pause(0.35)
        flag = "" if r.within_budget else "  · over budget"
        emit(ProgressEvent(2, None, f"#{r.rank}  {r.name} — overall {r.overall_score}/10 "
                           f"(price {r.price_score}, spec {r.spec_score}, value {r.value_score}){flag}", "info"))
    pause(0.3)
    emit(ProgressEvent(2, None, f"Runner-up trade-off: {analysis.runner_up_tradeoffs}", "thought"))
    emit(ProgressEvent(2, "done", f"Analyst Agent finished — recommends {analysis.recommended}", "success"))

    # 04 — report
    emit(ProgressEvent(3, "running", "Report Agent started", "system"))
    pause(0.5)
    emit(ProgressEvent(3, None, "Drafting executive summary, comparison table and recommendation.", "thought"))
    narrative = _demo_narrative(ctx, query, analysis)
    pause(0.6)
    report = render_report_html(ctx, query, analysis, narrative, scraped, mode="demo")
    REPORT_PATH.write_text(report, encoding="utf-8")
    emit(ProgressEvent(3, None, f"Saved {REPORT_PATH.name} ({len(report)/1024:.1f} KB)", "tool"))
    emit(ProgressEvent(3, "done", "Report Agent finished", "success"))

    return CrewResult("demo", ctx, query, candidates, scraped, analysis, narrative,
                      report, REPORT_PATH, time.time() - t0)


# --------------------------------------------------------------------------- #
#  Public entry point
# --------------------------------------------------------------------------- #
def run_procurement(
    ctx: CompanyContext,
    query: str,
    emit: Emitter = _noop,
    demo_mode: bool = False,
    fallback_to_demo: bool = True,
) -> CrewResult:
    """Run the 4-agent sequential crew. Blocks until finished."""
    query = (query or "").strip() or "15 developer laptops with 32GB RAM under $1,800 each"
    emit(ProgressEvent(None, None, f"Company context injected for {ctx.name} ({ctx.industry})", "system"))

    if not demo_mode:
        missing = missing_live_keys()
        if missing:
            emit(ProgressEvent(None, None, f"Missing {', '.join(missing)} — running in demo mode instead.", "error"))
            demo_mode = True

    if demo_mode:
        emit(ProgressEvent(None, None, "Demo mode: offline data, fictional vendors, illustrative prices.", "system"))
        return _run_demo(ctx, query, emit)

    emit(ProgressEvent(None, None, "Live mode: CrewAI Process.sequential with Tavily + ScrapeGraph.", "system"))
    try:
        return _run_live(ctx, query, emit)
    except Exception as exc:  # rate limits, auth, network...
        last_exc = exc
        emit(ProgressEvent(None, "error", f"Live run failed: {_clip(str(exc), 300)}", "error"))

    # Gemini free tier: a busy (503) or quota-limited (429) model -> retry on the lighter model once
    if _using_free_tier_llm() and _is_transient(last_exc):
        backup = os.getenv("LLM_FALLBACK_MODEL", GEMINI_BACKUP_MODEL)
        emit(ProgressEvent(None, None, f"Gemini is busy — waiting 5s, then retrying with {backup}.", "system"))
        time.sleep(5)
        try:
            return _run_live(ctx, query, emit, model=backup)
        except Exception as exc:
            last_exc = exc
            emit(ProgressEvent(None, "error", f"Retry failed: {_clip(str(exc), 300)}", "error"))

    if not fallback_to_demo:
        raise last_exc
    emit(ProgressEvent(None, None, "Switching to demo data so the report can still be produced.", "system"))
    return _run_demo(ctx, query, emit, speed=0.5)


# --------------------------------------------------------------------------- #
#  HTML report
# --------------------------------------------------------------------------- #
def _e(x: Any) -> str:
    return html.escape("" if x is None else str(x))


def _money(v: Optional[float], cur: str) -> str:
    return "—" if v is None else f"{cur} {v:,.0f}"


def _domain(url: str) -> str:
    m = re.match(r"https?://([^/]+)", url or "")
    return m.group(1) if m else url


def _is_boilerplate_thought(t: str) -> bool:
    t = (t or "").strip().lower()
    return not t or t.startswith("thought: you should always think") or t.startswith("you should always think")


def _clip(s: str, n: int) -> str:
    s = " ".join((s or "").split())
    return s if len(s) <= n else s[: n - 1] + "…"


def render_report_html(
    ctx: CompanyContext,
    query: str,
    analysis: ProcurementAnalysis,
    narrative: ReportNarrative,
    catalog: ScrapedCatalog,
    mode: str = "live",
) -> str:
    """Self-contained, print-friendly report (no external assets)."""
    cur = ctx.currency
    ranked = analysis.ranked
    top = ranked[0] if ranked else None
    generated = dt.datetime.now().strftime("%d %B %Y, %H:%M")
    total = top.total_cost if top else None
    headroom = (ctx.total_budget - total) if total is not None else None

    def badge(r: RankedProduct) -> str:
        if r.rank == 1:
            return '<span class="badge b1">#1 Recommended</span>'
        if r.rank == 2:
            return '<span class="badge b2">#2 Runner-up</span>'
        if not r.within_budget:
            return f'<span class="badge bx">#{r.rank} Over budget</span>'
        return f'<span class="badge bn">#{r.rank}</span>'

    def bar(v: float) -> str:
        pct = max(0, min(100, v * 10))
        return f'<div class="bar"><i style="width:{pct:.0f}%"></i></div><span class="num">{v:.1f}</span>'

    cols = "".join(
        f'<th class="{"rec" if r.rank == 1 else ""}">{badge(r)}<div class="pname" title="{_e(r.name)}">{_e(_clip(r.name, 80))}</div>'
        f'<div class="vendor">{_e(r.vendor)}</div></th>'
        for r in ranked
    )

    def row(label: str, cells: list[str]) -> str:
        tds = "".join(
            f'<td class="{"rec" if r.rank == 1 else ""}">{c}</td>' for r, c in zip(ranked, cells)
        )
        return f"<tr><th scope='row'>{label}</th>{tds}</tr>"

    rows = "".join([
        row("Unit price", [f"<strong>{_money(r.unit_price, cur)}</strong>" for r in ranked]),
        row(f"Total ({ctx.quantity} units)", [_money(r.total_cost, cur) for r in ranked]),
        row("Overall score", [bar(r.overall_score) for r in ranked]),
        row("Price score", [bar(r.price_score) for r in ranked]),
        row("Spec fit", [bar(r.spec_score) for r in ranked]),
        row("Value score", [bar(r.value_score) for r in ranked]),
        row("Key specs", ["<ul>" + "".join(f"<li>{_e(s)}</li>" for s in r.specs[:5]) + "</ul>" for r in ranked]),
        row("Warranty", [_e(r.warranty) or "—" for r in ranked]),
        row("Shipping", [_e(r.shipping) or "—" for r in ranked]),
        row("Availability", [_e(r.availability) or "—" for r in ranked]),
        row("Verdict", [f"<em>{_e(r.verdict)}</em>" for r in ranked]),
        row("Source", [f'<a href="{_e(r.url)}" target="_blank" rel="noopener">{_e(_domain(r.url))}</a>' for r in ranked]),
    ])

    def li(items: list[str]) -> str:
        return "".join(f"<li>{_e(i)}</li>" for i in items if i)

    pros_cons = "".join(
        f"""<div class="pc"><h4 title="{_e(r.name)}">{_e(_clip(r.name, 80))}</h4>
        <ul class="pros">{li(r.pros) or '<li>—</li>'}</ul>
        <ul class="cons">{li(r.cons) or '<li>—</li>'}</ul></div>"""
        for r in ranked[:3]
    )

    demo_banner = (
        '<div class="demo">Demo data — fictional vendors and illustrative prices. '
        "Run with API keys for live market data.</div>" if mode == "demo" else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Procurement Report — {_e(ctx.name)}</title>
<style>
  :root {{ --ink:#16161d; --muted:#5d6070; --line:#e4e2dc; --paper:#fbfaf7;
          --amber:#b45309; --amber-soft:#fdf1df; --steel:#2f5f93; --steel-soft:#e8f0f9;
          --good:#0f7a55; --bad:#a3322a; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--paper); color:var(--ink);
         font:15px/1.55 "Segoe UI", system-ui, -apple-system, Helvetica, Arial, sans-serif; }}
  .wrap {{ max-width:1080px; margin:0 auto; padding:48px 40px 64px; }}
  .demo {{ background:#fff7e6; border:1px solid #f1cf91; color:#7a4a07; padding:10px 14px;
          border-radius:8px; font-size:13px; margin-bottom:28px; }}
  header {{ display:flex; justify-content:space-between; align-items:flex-end; gap:24px;
           border-bottom:2px solid var(--ink); padding-bottom:20px; }}
  .mark {{ font-weight:700; letter-spacing:.08em; font-size:13px; }}
  .mark b {{ background:linear-gradient(90deg,var(--amber),var(--steel)); -webkit-background-clip:text;
            background-clip:text; color:transparent; }}
  h1 {{ font-size:30px; line-height:1.15; margin:10px 0 0; letter-spacing:-.01em; max-width:30ch; }}
  .meta {{ text-align:right; color:var(--muted); font-size:13px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:1px; background:var(--line);
          border:1px solid var(--line); border-radius:10px; overflow:hidden; margin:28px 0; }}
  .kpi {{ background:#fff; padding:16px 18px; }}
  .kpi span {{ display:block; color:var(--muted); font-size:12px; }}
  .kpi strong {{ font-size:20px; }}
  .kpi.good strong {{ color:var(--good); }} .kpi.bad strong {{ color:var(--bad); }}
  h2 {{ font-size:18px; margin:36px 0 12px; }}
  .summary {{ font-size:16px; max-width:72ch; }}
  .reco {{ border-left:4px solid var(--amber); background:var(--amber-soft); padding:16px 20px;
          border-radius:0 10px 10px 0; max-width:80ch; }}
  .tablewrap {{ overflow-x:auto; border:1px solid var(--line); border-radius:12px; background:#fff; }}
  table {{ border-collapse:collapse; width:100%; min-width:760px; font-size:13.5px; }}
  th, td {{ padding:11px 14px; border-bottom:1px solid var(--line); vertical-align:top; text-align:left; }}
  thead th {{ background:#f6f5f1; position:sticky; top:0; }}
  tbody th {{ color:var(--muted); font-weight:600; white-space:nowrap; width:130px; }}
  .rec {{ background:#fffaf1; }} thead th.rec {{ background:#fdf0dc; box-shadow:inset 0 3px 0 var(--amber); }}
  .pname {{ font-weight:700; margin-top:6px; }} .vendor {{ color:var(--muted); font-size:12px; }}
  ul {{ margin:0; padding-left:18px; }}
  .badge {{ display:inline-block; font-size:11px; font-weight:700; padding:3px 9px; border-radius:999px; }}
  .b1 {{ background:var(--amber); color:#fff; }} .b2 {{ background:var(--steel); color:#fff; }}
  .bx {{ background:#f6dedb; color:var(--bad); }} .bn {{ background:#ecebe6; color:var(--muted); }}
  .bar {{ display:inline-block; width:70px; height:6px; background:#ecebe6; border-radius:4px;
         vertical-align:middle; margin-right:8px; overflow:hidden; }}
  .bar i {{ display:block; height:100%; background:linear-gradient(90deg,var(--amber),var(--steel)); }}
  .num {{ font-variant-numeric:tabular-nums; font-weight:600; }}
  a {{ color:var(--steel); }}
  .grid3 {{ display:grid; grid-template-columns:repeat(3,1fr); gap:16px; }}
  .pc {{ background:#fff; border:1px solid var(--line); border-radius:10px; padding:14px 16px; }}
  .pc h4 {{ margin:0 0 8px; font-size:14px; }}
  .pros li::marker {{ content:"+  "; color:var(--good); font-weight:700; }}
  .cons li::marker {{ content:"–  "; color:var(--bad); font-weight:700; }}
  .two {{ display:grid; grid-template-columns:1fr 1fr; gap:24px; }}
  .ctx {{ background:var(--steel-soft); border-radius:10px; padding:16px 18px; font-size:13.5px; }}
  .ctx dt {{ color:var(--muted); font-size:12px; }} .ctx dd {{ margin:0 0 8px; }}
  footer {{ margin-top:44px; color:var(--muted); font-size:12px; border-top:1px solid var(--line); padding-top:14px; }}
  @media (max-width:760px) {{ .kpis,.grid3,.two {{ grid-template-columns:1fr; }} .wrap {{ padding:28px 18px; }}
     header {{ flex-direction:column; align-items:flex-start; }} .meta {{ text-align:left; }} }}
  @media print {{ body {{ background:#fff; }} .tablewrap {{ overflow:visible; }} a {{ color:inherit; }} }}
</style></head>
<body><div class="wrap">
{demo_banner}
<header>
  <div><div class="mark"><b>PROCURE</b> · Procurement report</div>
       <h1>{_e(narrative.headline)}</h1></div>
  <div class="meta">Prepared for <strong>{_e(ctx.name)}</strong><br>{_e(ctx.industry)}<br>{generated}</div>
</header>

<section class="kpis">
  <div class="kpi"><span>Recommended unit price</span><strong>{_money(top.unit_price if top else None, cur)}</strong></div>
  <div class="kpi"><span>Total for {ctx.quantity} units</span><strong>{_money(total, cur)}</strong></div>
  <div class="kpi"><span>Budget cap</span><strong>{_money(ctx.total_budget, cur)}</strong></div>
  <div class="kpi {'' if headroom is None else ('good' if headroom >= 0 else 'bad')}"><span>{'Budget headroom (price not found)' if headroom is None else ('Under budget by' if headroom >= 0 else 'Over budget by')}</span>
       <strong>{_money(abs(headroom) if headroom is not None else None, cur)}</strong></div>
</section>

<h2>Executive summary</h2>
<p class="summary">{_e(narrative.executive_summary)}</p>

<h2>Purchasing recommendation</h2>
<div class="reco"><strong>{_e(narrative.recommendation)}</strong>
  <p style="margin:8px 0 0;color:var(--muted)">Runner-up trade-off: {_e(analysis.runner_up_tradeoffs)}</p></div>

<h2>Side-by-side comparison</h2>
<div class="tablewrap"><table>
  <thead><tr><th></th>{cols}</tr></thead>
  <tbody>{rows}</tbody>
</table></div>

<h2>Strengths and gaps of the top three</h2>
<div class="grid3">{pros_cons}</div>

<div class="two">
  <div><h2>Next steps</h2><ol>{li(narrative.next_steps)}</ol>
       <h2>Risks</h2><ul>{li(narrative.risks)}</ul></div>
  <div><h2>Company context used</h2>
    <dl class="ctx">
      <dt>Request</dt><dd>{_e(query)}</dd>
      <dt>Required specs</dt><dd>{_e(ctx.required_specs)}</dd>
      <dt>Priority</dt><dd>{_e(ctx.priority)}</dd>
      <dt>Preferred regions / vendors</dt><dd>{_e(ctx.preferred_regions)}{(' · ' + _e(ctx.preferred_vendors)) if ctx.preferred_vendors else ''}</dd>
      <dt>Compliance &amp; quality</dt><dd>{_e(ctx.compliance)}</dd>
    </dl></div>
</div>

<h2>Scoring method</h2>
<p class="summary">{_e(analysis.methodology)}</p>

<footer>Generated by a 4-agent CrewAI sequential crew (Tavily search → ScrapeGraph extraction →
value analysis → report). {len(catalog.products)} products scraped. Verify prices with vendors before issuing a PO.</footer>
</div></body></html>"""


if __name__ == "__main__":  # quick CLI smoke test
    def _print(ev: ProgressEvent) -> None:
        print(f"[{ev.ts}] {ev.agent_index} {ev.status or '':8} {ev.kind:8} {ev.log_line}")

    ctx = context_from_preset("Enterprise Tech Startup")
    r = run_procurement(ctx, PRESETS["Enterprise Tech Startup"]["query"], _print, demo_mode=True)
    print(f"\nRecommended: {r.analysis.recommended}\nReport: {r.report_path}")
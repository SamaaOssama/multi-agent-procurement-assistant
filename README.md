# PROCURE — Multi-Agent Procurement Assistant

Four CrewAI agents run in sequence (`Process.sequential`) to source a purchase for a company:

1. **Search Agent:** Tavily web search for real product pages from several vendors
2. **Scraper Agent:** ScrapeGraph extracts price, specs, warranty, shipping and stock (Tavily Extract fallback)
3. **Analyst Agent:** ranks every product on price, spec fit and value against the company's budget and priority
4. **Report Agent:** writes the executive narrative for `procurement_report.html`

A Gradio studio streams each agent's progress and shows the finished report.

## Run

Requires Python 3.10–3.13 (CrewAI does not support 3.14 yet).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python app.py                   # http://127.0.0.1:7860
```

Without API keys the app runs in **demo mode** (offline data, fictional vendors).

## Live mode

Copy `.env.example` to `.env` and fill in:

| Key                                                                     | Where                       |
| ----------------------------------------------------------------------- | --------------------------- |
| `GEMINI_API_KEY` (free tier), or `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | aistudio.google.com/apikey  |
| `TAVILY_API_KEY`                                                        | app.tavily.com              |
| `SGAI_API_KEY`                                                          | dashboard.scrapegraphai.com |

Then untick **Demo mode** and run the crew.

## Guardrails

LLM agents can skip tools or invent data, so each step is checked in code:

- **Search:** the agent must call Tavily. Only URLs Tavily actually returned are kept, URLs copied with typos are repaired, and category/search pages and price trackers are dropped.
- **Scraping:** every candidate page is scraped for real, even if the agent skipped it. Products and prices are rebuilt from the tool output, never taken from the model. Names that don't match the listing and implausible prices are discarded, and missing prices are looked for in the page text.
- **Analysis:** every scraped product is ranked using the scraper's prices. Overall scores are recomputed from the rubric (−3 no price, −2 over budget, −1.5 out of stock, −1 price only from a search result, −1 used/refurbished), the list is re-ranked, and verdicts are rewritten from the final numbers.

If a live run fails (rate limit, bad key), the error is logged and the report is produced from demo data, labelled "Demo data".

> Prices change daily. Check every price on the source page before issuing a purchase order.

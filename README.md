# FlowWork

An AI agent that **learns a digital workflow by watching a human demonstrate it** — including **how to search** and **what to extract** — then executes the same job across new websites.

Main use case: **Job Search Automation**. You demonstrate searching for a role (e.g., *Python Developer*) on one site (e.g., Unstop) and highlighting fields like job title, salary/package, experience, and location. FlowWork learns a reusable `search_recipe` + extraction fields, then discovers search forms/URLs on new websites, extracts matching listings, verifies location & relevance, and presents unified cards/table + CSV export.

## 1. Setup

Requires Python 3.10+.

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium
copy .env.example .env
```

Open `.env` and set your `GEMINI_API_KEY` and `OLOSTEP_API_KEY` (`config.py` is the only file that reads `.env`).

## 2. One-Time Login (Persistent Browser Session)

FlowWork launches real Google Chrome (falling back to bundled Chromium) with a persistent profile at `data/browser_profile/` so your logins, cookies, and local storage are saved across demonstrations:

1. Start the app (`streamlit run app.py`) and open **Settings**.
2. Under **Browser Session**, click **Open browser to log in**.
3. Log in to your job sites (e.g., Unstop, Internshala, Naukri) in the opened Chrome window, then close it.
4. *(Optional)* To attach to an already-running Chrome instead, select **Attach to my running Chrome (CDP)** in **Settings** and launch Chrome with `--remote-debugging-port=9222`.
5. During **Execute Workflow**, check **Scrape with my logged-in browser (local Playwright)** if a site requires login; otherwise Olostep is used for public pages.

## 3. Run

```powershell
streamlit run app.py
```

Run it locally on your machine so the demonstration can open a real Chrome/Chromium browser window.

## 4. Demo Script (Job Search)

1. **Record Workflow** → Enter workflow name (e.g. *Python Developer Job Search*), goal, and start URL (`https://unstop.com/jobs`). Click **Start demonstration**.
2. In the browser that opens: search for **Python Developer**, optionally apply a location filter, open a job listing, and **highlight** the job title, company, location, experience, and salary. Click **Stop demonstration**.
3. Click **Learn workflow & search recipe**. Gemini infers the fields, rules, and `search_recipe` (domain, `search_url_template`, default params, UI fallback steps).
4. **Review Draft** → Inspect/edit the `search_recipe` and fields, then click **Approve & Save Workflow**.
5. **Execute Workflow** → Enter Role (`Python Developer`), Location (`Nagpur` or `Remote`), Experience, Results per site (`10`), select target websites, and click **Execute Workflow Across Websites**.
6. **Results** → Inspect the final search URLs used, browse interactive job cards or table, filter/sort, resolve any conflicts, click **Apply Now ↗**, or **Export CSV**.

## 4. Architecture

| Stage | Files | What happens |
|---|---|---|
| Observe | `observation/browser_observer.py`, `observer.js`, `event_logger.py` | Playwright records page visits, search inputs (never passwords), GET form submits, clicks, and highlighted text with heading/context. |
| Learn | `learning/workflow_learner.py`, `workflow_schema.py` | Gemini converts the event log into a structured workflow + reusable `search_recipe`. |
| Search Discovery | `execution/search_discovery.py` | Uses the learned `search_recipe` if the domain matches; for new domains, discovers search URLs via HTML `<form>` parsing, common patterns, Gemini URL inference, or headless Playwright fallback. |
| Execute & Paginate | `execution/workflow_executor.py`, `olostep_client.py` | Olostep (`/v1/scrapes` with `wait_before_scraping`, `markdown` + `html`) fetches results pages, follows pagination up to 3 pages, and extracts up to `N` matching listings. |
| Verify & Present | `verification/result_validator.py`, `app.py` | Checks role relevance, verifies location (dropping clear mismatches and flagging uncertain ones), detects duplicates/conflicts, and renders the dark SaaS dashboard. |

## 5. Tests

```powershell
python -m unittest discover -s tests -v
```

All tests use fake LLM/Olostep objects in `tests/` (no live keys or browser required).

## 6. Troubleshooting

- *Browser does not open*: run `playwright install chromium`.
- *Site blocked (403 / login wall)*: FlowWork never bypasses logins or CAPTCHAs; blocked sites are reported clearly in the results row while other sites continue.
- *Gemini model not found*: update `GEMINI_MODEL` in `.env`.

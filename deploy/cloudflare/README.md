# Static planner demo on Cloudflare Pages

The Streamlit planner rebuilt as one static page over JSON exported from the served model. `precompute.py`
scores every series through `freshcast.api.State` (the code behind `GET /forecast`, checked against it on three
series) and a what-if grid for the 200 busiest series (as `POST /whatif` computes it). Nothing runs at view time.

```bash
uv run --extra serve python deploy/cloudflare/precompute.py --out deploy/cloudflare/public/data
npx wrangler pages deploy deploy/cloudflare/public --project-name freshcast-planner --branch main
```

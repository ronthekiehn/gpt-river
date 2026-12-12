# GPT River

An interactive artwork that uses the original OpenAI GPT-2 small (124M) checkpoint. Add a word and watch it appear in the shared text and become part of GPT-2's next prompt.

[GitHub Pages](https://ronthekiehn.github.io/gpt-river/) keeps the existing offline river and lo-fi player until an API origin is configured.

## Run locally

From the repository root with Python 3.12:

```sh
python -m venv .venv
. .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
pip install -r requirements.txt
flask --app app run --no-reload
```

Visit http://127.0.0.1:5000 and choose **start the live river**. The first advance downloads the original GPT-2 checkpoint (about 500 MB). State defaults to `instance/river.json`; set `GPT_RIVER_STATE` to override it. Keep a single server process. For Gunicorn, use `gunicorn -w 1 --threads 4 -b 127.0.0.1:5000 app:app`.

```sh
python -m unittest discover -s tests -v
pip install playwright
PYTHONPATH=. python tests/browser_smoke.py
```

The Chromium test needs system Chromium (or set `CHROMIUM`). It loads the Pages entry URL with the local HTML and routes API calls to a local Flask instance with a deterministic model. It does not contact production.

## Modal CPU prototype

The [Modal WSGI wrapper](https://modal.com/docs/reference/modal.wsgi_app) uses one CPU container at most, with two requested cores, 2 GiB of memory, no GPU, one request at a time, zero minimum and buffer containers, 15-second idle scale-down, and a 45-second function timeout. The image stages only the pinned GPT-2 safetensors checkpoint and tokenizer. Loading and inference happen only when needed.

`GET /text` reads the latest snapshot. `POST /contribute` accepts a single word into a bounded queue. Only `POST /advance` samples, with at most 30 new tokens, a six-second global cooldown, and 600 attempts per UTC day. The daily counter is written before inference. The browser starts generation only after a click and stops after two minutes, on tab hide, or on an API error. API polling can still keep the container warm, and CORS is not authentication or a spending cap. Public promotion should only follow a review of measured CPU, memory, idle behavior, and acceptable spend. If a hard spend ceiling or abuse protection is required, add an authenticated or rate-limited gateway before public promotion.

The single writer atomically replaces a small state file and calls [Volume commit](https://modal.com/docs/guide/volumes) before acknowledging updates. A fresh container mounts the last committed snapshot, including pending words, text, sequence and limits. A killed inference can spend one reserved attempt without adding a segment. A failed commit can leave an ambiguous outcome, so do not automatically retry contributions. Never run two deployments or independent workers against the same state volume. Stop the old app before redeploying against its volume to avoid overlapping writers.

### Approved live smoke test

These commands create Modal resources and can incur charges. Run them only after Ron approves a specific workspace, test window, and budget. Use a workspace you already have access to and a Modal proxy token supplied out of band. Don't put it in the repository.

```sh
pip install modal==1.7.0
modal volume create --version 2 gpt-river-smoke-state
GPT_RIVER_MODAL_TEST=1 modal deploy modal_app.py
```

Use the HTTPS origin printed by Modal. With the token credentials already in the local shell, verify cold start, save a word, wait for the worker to reach zero in Modal's dashboard, then advance again and verify the queued word survived. Wait for zero once more and check the persisted sequence with `/text`.

```sh
export RIVER_URL=https://YOUR-SMOKE-URL.modal.run
river() { curl --fail-with-body -sS -H "Modal-Key: $MODAL_PROXY_KEY" -H "Modal-Secret: $MODAL_PROXY_SECRET" "$@"; }
river "$RIVER_URL/text"
river -H 'Content-Type: application/json' -d '{"word":"pebble"}' "$RIVER_URL/contribute"
# Wait for zero containers in the dashboard before advancing.
river -H 'Content-Type: application/json' -d '{}' "$RIVER_URL/advance"
# Wait for zero again, then confirm the same sequence and highlighted marker in the JSON.
river "$RIVER_URL/text"
modal app stop gpt-river-smoke
modal volume delete gpt-river-smoke-state
```

Use [Modal pricing](https://modal.com/pricing) and the workspace's usage view to compare actual cost against the approved budget. The proxy-auth smoke endpoint deliberately isn't usable from the public Pages JavaScript. Never give browser JavaScript a proxy token.

### Production cutover and rollback

After separate production approval, create the production volume with `modal volume create --version 2 gpt-river-state`, unset `GPT_RIVER_MODAL_TEST`, and run `modal deploy modal_app.py`. Check `/text`, one contribution and one advance on that endpoint. Set `API_BASE` in the repository-root `index.html` to that exact HTTPS origin (no trailing slash), then publish through the existing Pages workflow. Verify the actual Pages URL, word highlight, and portfolio link. Leave the fallback in place. For immediate rollback, stop the Modal app with `modal app stop gpt-river` and restore `API_BASE` to the empty string in Pages. Keep the volume if you want to resume the same river later.

Lo-fi beats provided by [Lofi Girl](https://www.youtube.com/watch?v=jfKfPfyJRdk).

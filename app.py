"""Request-driven GPT-2 river. Only POST /advance runs inference."""
import json
import os
from pathlib import Path
import random
import re
from datetime import datetime, timezone
from threading import Lock
import time

from flask import Flask, jsonify, render_template, request

SEED = "Once upon a time..."
MODEL = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
INTERVAL = 6
QUEUE_LIMIT = 8
DAILY_LIMIT = 600
PAGES_ORIGINS = frozenset({"https://gptriver.ronkiehn.dev", "https://ronthekiehn.github.io"})


class GPT2:
    def __init__(self):
        self.model = None

    def __call__(self, context):
        import torch
        from transformers import GPT2LMHeadModel, GPT2TokenizerFast

        if self.model is None:
            torch.set_num_threads(2)
            source = os.environ.get("GPT_RIVER_MODEL_DIR", MODEL)
            options = {"local_files_only": True} if source != MODEL else {"revision": REVISION}
            self.tokenizer = GPT2TokenizerFast.from_pretrained(source, **options)
            self.tokenizer.truncation_side = "left"
            self.model = GPT2LMHeadModel.from_pretrained(
                source, use_safetensors=True, **options
            ).eval()
        inputs = self.tokenizer(context, return_tensors="pt", truncation=True, max_length=512)
        with torch.inference_mode():
            result = self.model.generate(
                **inputs, max_new_tokens=30, do_sample=True, temperature=0.7,
                top_p=0.9, top_k=40, no_repeat_ngram_size=2,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(
            result[0, inputs.input_ids.shape[1]:], skip_special_tokens=True
        )


def create_app(path, generate=None, commit=None, clock=time.time, *, read_only=False, reload_state=None):
    app = Flask(__name__, static_folder=None if read_only else "static")
    app.config["MAX_CONTENT_LENGTH"] = 1024
    path = Path(path)
    if not read_only and generate is None:
        generate = GPT2()
    lock = Lock()
    api_routes = {"/text"} if read_only else {"/text", "/advance", "/contribute"}

    def load():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return dict(text=SEED, sequence=0, new_text="", pending=[],
                        last_attempt=0, day="", attempts=0, last_word=0)

    def save(state):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as output:
            json.dump(state, output)
            output.flush()
            os.fsync(output.fileno())
        tmp.replace(path)
        if commit is not None:
            commit()

    def snapshot(state):
        return {key: state[key] for key in ("text", "sequence", "new_text")}

    @app.before_request
    def reject_other_origins():
        origin = request.headers.get("Origin")
        if (request.path in api_routes and origin and origin not in PAGES_ORIGINS
                and origin != request.host_url.rstrip("/")):
            return jsonify(message="Origin not allowed"), 403

    @app.after_request
    def api_headers(response):
        if request.path in api_routes:
            response.headers["Cache-Control"] = "no-store"
            response.vary.add("Origin")
            origin = request.headers.get("Origin")
            if origin in PAGES_ORIGINS:
                response.headers["Access-Control-Allow-Origin"] = origin
                response.headers["Access-Control-Allow-Methods"] = (
                    "GET, OPTIONS" if read_only else "GET, POST, OPTIONS"
                )
                response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        return response

    @app.get("/text")
    def get_text():
        with lock:
            if reload_state is not None:
                reload_state()
            return jsonify(snapshot(load()))

    if read_only:
        return app

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.post("/advance")
    def advance():
        if not request.is_json:
            return jsonify(message="Expected JSON"), 415
        if request.get_json(silent=True) != {}:
            return jsonify(message="Expected an empty JSON object"), 400
        if not lock.acquire(blocking=False):
            return jsonify(message="River is busy"), 429
        try:
            state = load()
            now = clock()
            day = datetime.fromtimestamp(now, tz=timezone.utc).date().isoformat()
            if state["day"] != day:
                state.update(day=day, attempts=0)
            if state["attempts"] >= DAILY_LIMIT:
                return jsonify(message="The river has reached its daily generation limit"), 429
            if now - state["last_attempt"] < INTERVAL:
                return jsonify(snapshot(state))
            # Reserve the attempt before inference, including failed or interrupted calls.
            state.update(last_attempt=now, attempts=state["attempts"] + 1)
            save(state)
            context = state["text"][-2000:].replace("[[", "").replace("]]", "")
            raw = generate(context or SEED)
            clean = "".join(c for c in raw if c.isascii() and (c.isalnum() or c in " .,!?-"))
            words = (clean.strip()[:80] or "...").split()
            for word in state["pending"]:
                words.insert(random.randrange(len(words) + 1), f"[[{word}]]")
            delta = " " + " ".join(words)
            state.update(text=(state["text"] + delta)[-3500:], new_text=delta,
                         sequence=state["sequence"] + 1, pending=[])
            save(state)
            return jsonify(snapshot(state))
        except Exception:
            app.logger.exception("River generation or persistence failed")
            return jsonify(message="The river is temporarily unavailable"), 503
        finally:
            lock.release()

    @app.errorhandler(413)
    def oversized(_error):
        return jsonify(success=False, message="Request too large"), 413

    @app.post("/contribute")
    def contribute():
        data = request.get_json(silent=True)
        word = data.get("word") if isinstance(data, dict) else None
        if not isinstance(word, str) or not re.fullmatch(r"[A-Za-z0-9'-]{1,15}", word.strip()):
            return jsonify(success=False, message="Enter one word, up to 15 characters"), 400
        if not lock.acquire(blocking=False):
            return jsonify(success=False, message="River is busy. Try again soon"), 429
        try:
            state = load()
            now = clock()
            if now - state["last_word"] < 4 or len(state["pending"]) >= QUEUE_LIMIT:
                return jsonify(success=False, message="Please wait for the next river update"), 429
            state["pending"].append(word.strip())
            state["last_word"] = now
            save(state)
            return jsonify(success=True)
        except Exception:
            app.logger.exception("Could not persist contribution")
            return jsonify(success=False, message="The river is temporarily unavailable"), 503
        finally:
            lock.release()

    return app


app = create_app(os.environ.get("GPT_RIVER_STATE", "instance/river.json"))

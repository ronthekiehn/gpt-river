"""Chromium smoke for the Pages entry URL shape and cross-origin Flask API.

Run with an environment that has Flask and Playwright, plus system Chromium.
No Modal calls and no external requests. The browser origin and paths match Pages,
while network requests to the test API are sent to an ephemeral local server.
"""
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

from app import create_app

PAGES_URLS = ("https://gptriver.ronkiehn.dev/", "https://ronthekiehn.github.io/gpt-river/")
HTML = Path("index.html").read_text()


def smoke(pages_url):
    with TemporaryDirectory() as tmp:
        app = create_app(Path(tmp) / "river.json", lambda _context: "The water ran slowly.")
        server = make_server("127.0.0.1", 0, app)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        api = f"http://127.0.0.1:{server.server_port}"
        preview_api = "https://river-preview.test"
        preview_reader = "https://river-snapshot.test"
        reader = make_server("127.0.0.1", 0, create_app(Path(tmp) / "river.json", read_only=True))
        reader_thread = Thread(target=reader.serve_forever, daemon=True)
        reader_thread.start()
        traffic = []
        configured = False

        def html(api):
            html = re.sub(r"const API_BASE = '[^']*';", f"const API_BASE = '{api}';", HTML)
            return re.sub(r"const SNAPSHOT_BASE = [^;]*;", f"const SNAPSHOT_BASE = '{preview_reader}';", html)

        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    executable_path=os.environ.get("CHROMIUM", "/usr/bin/chromium"),
                    args=["--no-proxy-server", "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost"],
                )
                page = browser.new_page()

                def route(request_route):
                    url = request_route.request.url
                    if url == pages_url:
                        request_route.fulfill(content_type="text/html", body=html(preview_api if configured else ""))
                    elif url.startswith(preview_reader + "/"):
                        path = url[len(preview_reader):]
                        traffic.append(("reader", path))
                        response = request_route.fetch(url=f"http://127.0.0.1:{reader.server_port}" + path)
                        request_route.fulfill(response=response)
                    elif url.startswith(preview_api + "/"):
                        traffic.append(("writer", url[len(preview_api):]))
                        response = request_route.fetch(url=api + url[len(preview_api):])
                        request_route.fulfill(response=response)
                    else:
                        request_route.abort()

                page.route("**/*", route)
                page.goto(pages_url)
                assert "currently down" in page.locator("#static-content").inner_text()
                assert page.locator('a[href="https://ronkiehn.dev"]').is_visible()
                assert not page.locator("#watch-river").is_visible()

                configured = True
                page.reload()
                page.wait_for_function("document.querySelector('#static-content').innerText.includes('Once upon')")
                page.locator("#word-input").fill("pebble")
                page.locator("#contribute-btn").click()
                page.get_by_text("your word is on its way!").wait_for()
                page.locator("#static-content .user-contribution").filter(has_text="pebble").wait_for()
                assert traffic[0] == ("reader", "/text"), traffic
                assert ("writer", "/advance") in traffic, traffic
                assert ("writer", "/text") not in traffic, traffic
                assert not page.locator("#watch-river").count()
                assert page.locator('a[href="https://ronkiehn.dev"]').is_visible()
                browser.close()
        finally:
            reader.shutdown()
            reader_thread.join()
            reader.server_close()
            server.shutdown()
            thread.join()
            server.server_close()


if __name__ == "__main__":
    for pages_url in PAGES_URLS:
        smoke(pages_url)
        print(f"{pages_url} fallback, portfolio link, CORS and highlighted insertion passed")

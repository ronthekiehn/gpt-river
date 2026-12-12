"""Replay measured production delays in Chrome without calling Modal."""
import os
from pathlib import Path

from playwright.sync_api import sync_playwright


def smoke():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("CHROMIUM", "/usr/bin/chromium"))
        page = browser.new_page()
        page.route("**/*", lambda route: route.abort())
        page.add_init_script("""
            window.samples = [];
            window.calls = [];
            const story = "A little water flows downstream. ".repeat(110);
            let sequence = 0;
            window.fetch = async url => {
                const advance = url.endsWith('/advance');
                if (advance) calls.push(performance.now());
                const wait = advance ? [23000, 5920, 5120, 5430][sequence] ?? 5430 : 4600;
                await new Promise(done => setTimeout(done, wait));
                const delta = " flowing water".repeat(6);
                if (advance) sequence++;
                return Response.json({sequence, text: story + delta.repeat(sequence), new_text: delta});
            };
            document.addEventListener('DOMContentLoaded', () => {
                new MutationObserver(() => samples.push(performance.now())).observe(
                    document.querySelector('#static-content'), {childList:true});
            });
        """)
        url = "https://gptriver.ronkiehn.dev/"
        page.route(url, lambda route: route.fulfill(content_type="text/html", body=Path("index.html").read_text()))
        page.goto(url)
        assert page.locator(".river-loader").is_visible()
        page.locator(".river-loader").wait_for(state="detached")
        assert page.evaluate("fullText.length === 2050 && pending.length > 0")
        page.wait_for_function("calls.length >= 5", timeout=60000)
        times = page.evaluate("samples.concat(performance.now())")
        longest = max(b - a for a, b in zip(times, times[1:]))
        print(f"{len(times)-1} updates, longest gap {longest:.0f} ms")
        assert longest < 500
        assert page.locator("#river-status").count() == 0
        browser.close()


if __name__ == "__main__":
    smoke()

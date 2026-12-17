"""Offline Chrome checks for river motion and speaker controls."""
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "https://gptriver.ronkiehn.dev/"


def check_motion(page, width):
    page.set_viewport_size({"width": width, "height": 900})
    page.evaluate("""() => {
        // Slide a highlighted word out of the window as another one enters.
        const middle = ' river, water and reeds. '.repeat(100).slice(0, MAX_CHARS - 7);
        const story = '[[willow]]' + middle + ' [[brook]]' + ' downstream'.repeat(40);
        const plain = story.replaceAll('[[', '').replaceAll(']]', '');
        showSnapshot({text: story.slice(0, MAX_CHARS + 4), sequence: 1});
        showSnapshot({text: story, sequence: 2, new_text: story.slice(MAX_CHARS + 4)});
        const bounds = document.querySelector('.river-container').getBoundingClientRect();
        let previous = new Map();
        for (let step = 1; step <= 80; step++) {
            clearTimeout(typingTimer);
            updateDisplayedText();
            if (staticContentElement.textContent !== plain.slice(step, step + MAX_CHARS)) {
                throw Error('Skipped a character or exposed markup at step ' + step);
            }
            if (step === 3 && staticContentElement.querySelector('.user-contribution')?.textContent !== 'low') {
                throw Error('Lost highlighting at the edge');
            }
            const current = new Map();
            let index = step;
            for (const node of staticContentElement.childNodes) {
                if (node.nodeType === Node.ELEMENT_NODE) {
                    const box = node.getClientRects()[0];
                    if (box.top >= bounds.bottom) break;
                    const last = previous.get(index);
                    if (last && (box.top > last.top || (box.top === last.top && box.left >= last.left))) {
                        throw Error('Word stalled or reversed at step ' + step);
                    }
                    current.set(index, box);
                }
                index += node.textContent.length;
            }
            if (current.size < 10) throw Error('River is empty');
            previous = current;
            typeNext();
        }
        clearTimeout(typingTimer);
    }""")


def check_player(page):
    button = page.locator('#muteButton')
    button.click()  # The iframe API has not loaded yet.
    page.evaluate("""() => {
        window.YT = {
            PlayerState: {PLAYING: 1, ENDED: 0},
            Player: class {
                constructor(id, {events}) {
                    this.events = events;
                    this.muted = true;
                    events.onReady({target: this});
                }
                getPlayerState() { return this.state; }
                playVideo() { this.state = 1; this.events.onStateChange({data: 1}); }
                mute() { this.muted = true; }
                unMute() { this.muted = false; }
            }
        };
        onYouTubeIframeAPIReady();
    }""")
    assert page.evaluate("player.state === 1 && !player.muted")
    assert button.locator('.lucide-volume-2').is_visible()
    button.click()
    assert page.evaluate("player.muted")
    assert button.locator('.lucide-volume-x').is_visible()
    button.click()
    assert page.evaluate("!player.muted")
    assert button.locator('.lucide-volume-2').is_visible()
    page.evaluate("player.events.onError()")
    assert button.locator('.lucide-volume-x').is_visible()


if __name__ == '__main__':
    with sync_playwright() as pw:
        chrome = os.getenv('CHROMIUM')
        browser = pw.chromium.launch(executable_path=chrome) if chrome else pw.chromium.launch(channel='chrome')
        for width in (1440, 390):
            page = browser.new_page()
            page.route('**/*', lambda route: route.abort())
            page.route(URL, lambda route: route.fulfill(path=Path('index.html')))
            page.add_init_script("window.fetch = () => new Promise(() => {});")
            page.goto(URL)
            check_motion(page, width)
            check_player(page)
            page.close()
            print(f'{width}px motion, highlighting and speaker controls passed')
        browser.close()

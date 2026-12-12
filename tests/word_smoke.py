"""Two-tab contribution test with the live HTML and isolated synthetic responses."""
from pathlib import Path
from playwright.sync_api import sync_playwright

URL = 'https://gptriver.ronkiehn.dev/'


def check():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome')
        context = browser.new_context()
        attempts = []
        words = []
        def route(r):
            url = r.request.url
            if url == URL:
                return r.fulfill(body=Path('index.html').read_text(), content_type='text/html')
            args = dict(headers={'Access-Control-Allow-Origin': URL.rstrip('/')})
            if url.endswith('/contribute'):
                word = r.request.post_data_json['word']
                attempts.append(word)
                if word == 'reed' and attempts.count(word) == 1:
                    return r.fulfill(status=429, json={'message':'Please wait for the next river update'}, **args)
                if word == 'drift':
                    return r.fulfill(status=503, json={'message':'Unavailable'}, **args)
                words.append(word)
                return r.fulfill(json={'success':True}, **args)
            if url.endswith(('/text','/advance')):
                text = 'water ' + ' '.join('[['+w+']]' for w in words)
                return r.fulfill(json=dict(text=text,sequence=len(words),new_text=' [['+words[-1]+']]' if words else ''), **args)
            r.abort()
        context.route('**/*',route)
        pages = [context.new_page(),context.new_page()]
        for p in pages:
            p.goto(URL)
            p.wait_for_function('currentSequence >= 0')
            field, button = p.locator('#word-input'), p.locator('#contribute-btn')
            assert button.is_hidden()
            field.fill('rain')
            assert button.is_visible()
            field.fill(' ')
            assert button.is_hidden()
        for p, word in zip(pages,['fern','reed']):
            field = p.locator('#word-input')
            field.fill(word)
            if word == 'fern':
                p.locator('#contribute-btn').click()
            else:
                field.press('Enter')
            assert p.locator('#contribute-btn').is_hidden()
        for p in pages:
            p.wait_for_function("document.querySelector('#word-input').value === ''")
            assert p.locator('#contribute-btn').is_hidden()
            for word in words:
                p.locator('.user-contribution').filter(has_text=word).wait_for(timeout=15000)
        assert words == ['fern','reed'] and attempts.count('reed') == 2
        field.fill('drift')
        field.press('Enter')
        p.wait_for_function("!document.querySelector('#word-input').disabled")
        assert field.input_value() == 'drift' and not p.locator('#message').inner_text()
        assert attempts.count('drift') == 1
        browser.close()
        print('Both tabs showed both contributions. Empty Send hidden, 429 retried, 503 preserved input.')


if __name__ == '__main__':
    check()

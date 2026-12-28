"""Optional browser smoke test. Run after building the site."""
from pathlib import Path
from shutil import which
from playwright.sync_api import sync_playwright

with sync_playwright() as playwright:
    browser = playwright.chromium.launch(executable_path=which('chromium'))
    for width in (1366, 375):
        page = browser.new_page(viewport={'width':width, 'height':900}, offline=True)
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.set_content(Path(__file__).with_name('index.html').read_text(encoding='utf8'))
        assert not errors, errors
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        assert page.locator('tbody tr').count() == 29
        assert '-53.56%' in page.locator('#metrics').inner_text()
        page.get_by_text('近1年', exact=True).click()
        assert '-53.56%' not in page.locator('#metrics').inner_text()
        page.locator('select').select_option(index=3)
        assert page.locator('tbody tr').count() == 1
        page.locator('tbody button').first.click()
        assert '未评级' in page.locator('dialog').inner_text()
        page.keyboard.press('Escape')
        page.locator('select').select_option(index=0)
        page.locator('input').fill('510300')
        assert page.locator('tbody tr').count() == 1
        with page.expect_download() as download:
            page.locator('#export').click()
        assert '510300' in download.value.path().read_text(encoding='utf-8-sig')
        assert not errors, errors
        page.close()
    browser.close()

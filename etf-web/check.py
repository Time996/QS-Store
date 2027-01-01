"""Optional browser smoke test. Run after building the site."""
import json
from pathlib import Path
from shutil import which
import sys
from playwright.sync_api import sync_playwright

if '--source' in sys.argv:
    from build import render
    html = render()
else:
    html = Path(__file__).with_name('index.html').read_text(encoding='utf8')
snapshot, _ = json.JSONDecoder().raw_decode(html.split('const data=', 1)[1])
curve = snapshot['curve']
full = f"{curve[-1][1]/curve[0][1]-1:.2%}"
total = len(snapshot['market'])
unrated = sum(r['composite'] is None for r in snapshot['rows'])

with sync_playwright() as playwright:
    browser = playwright.chromium.launch(executable_path=which('chromium'))
    for width in (1366, 375):
        page = browser.new_page(viewport={'width':width, 'height':900}, offline=True)
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.set_content(html)
        assert not errors, errors
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        assert page.locator('#pool tbody tr').count() == len(snapshot['rows'])
        assert page.locator('#metrics b').first.inner_text() == full
        page.get_by_text('近1年', exact=True).click()
        assert page.locator('#metrics b').first.inner_text() != full
        page.locator('#pool select').select_option(index=3)
        assert page.locator('#pool tbody tr').count() == unrated > 0
        page.locator('#pool tbody button').first.click()
        assert '未评级' in page.locator('dialog').inner_text()
        page.keyboard.press('Escape')
        page.locator('#pool select').select_option(index=0)
        page.locator('#pool input').fill('510300')
        assert page.locator('#pool tbody tr').count() == 1
        with page.expect_download() as download:
            page.locator('#export').click()
        assert '510300' in download.value.path().read_text(encoding='utf-8-sig')
        assert not errors, errors
        page.set_default_timeout(3500)
        page.locator('#nav-research').click()
        assert page.locator('#results tbody tr').count() == 5
        assert page.locator('#sensitivity tbody tr').count() == 7
        page.locator('#fee').select_option('15')
        page.locator('#fundQuery').fill('510300')
        assert page.locator('#funds tbody tr').count() == 1
        page.locator('#rightFund').select_option('510300')
        assert page.locator('#stocks tbody tr').count() == 10
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        page.locator('#nav-scan').click()
        assert page.locator('#marketGrid tbody tr').count() == 25
        assert f'{total} / {total}' in page.locator('#found').inner_text()
        page.locator('#marketGrid .pager button').last.click()
        page.locator('#heat button').first.click()
        assert '芯片电子' in page.locator('#topic').inner_text()
        page.locator('#reset').click()
        page.locator('#query').fill('510300，159928')
        assert page.locator('#marketGrid tbody tr').count() == 2
        page.locator('#add').click()
        page.locator('#compare').click()
        assert '40.00%' in page.locator('#mixGrid').inner_text()
        page.locator('#reserve').fill('101')
        assert page.locator('#save').is_disabled()
        page.locator('#reserve').fill('0')
        page.locator('#weights').select_option(index=1)
        assert not page.locator('#save').is_disabled()
        page.locator('#nav-lab').click()
        if 'factor_batches' in snapshot:
            batches = snapshot['factor_batches']
            assert page.locator('#icBatch option').count() == len(batches)
            assert batches[0]['end'] == snapshot['date']
            for i, batch in enumerate(batches):
                page.locator('#icBatch').select_option(index=i)
                assert batch['end'] in page.locator('#icBatch option:checked').inner_text()
                assert int(page.locator('#ics b').first.inner_text()) == len(batch['rows'])
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            alpha = next(i for i, batch in enumerate(batches) if any(
                r['family'] == 'Alpha158' for r in batch['rows']))
            page.locator('#icBatch').select_option(index=alpha)
        page.locator('#family').select_option(label='Alpha158')
        assert '158 条' in page.locator('#factorGrid .pager').inner_text()
        page.locator('#nav-review').click()
        assert f"{snapshot['audit']['trades']} 笔" in page.locator('#subtotal').inner_text()
        page.locator('#side').select_option(index=2)
        assert '买入' not in page.locator('#ledger').inner_text()
        page.locator('#nav-overview').click()
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        assert not errors, errors
        page.close()
    browser.close()

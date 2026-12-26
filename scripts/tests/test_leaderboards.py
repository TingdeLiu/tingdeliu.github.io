import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import leaderboards as L  # noqa: E402


def board(rows, group=None, metrics=('SR', 'SPL')):
    cols = ['model', 'year'] + (['benchmark'] if group else []) + ['paradigm', 'base', *metrics, 'code']
    return {'id': 't', 'columns': cols, 'metrics': list(metrics), 'group': group, 'rows': rows}


class LeaderboardTests(unittest.TestCase):
    def test_leaderboard_heading_ids_match_across_languages(self):
        def heading_ids(path):
            page = (L.ROOT / path).read_text(encoding='utf-8')
            ids = re.findall(r'^#+ .+\n\{: id="([^"]+)"\}', page, re.M)
            self.assertEqual(len(ids), len(re.findall(r'^#+ ', page, re.M)), path)
            self.assertEqual(len(ids), len(set(ids)), path)
            return ids

        zh, en, _ = L.PAGES['leaderboard']
        self.assertEqual(heading_ids(zh), heading_ids(en))

    def test_primary_metric_controls_ranking_without_sr(self):
        for metric in ('GP', 'NSR'):
            b = board([{'model': 'A', metric: '8', 'flag': 'subset'},
                       {'model': 'B', metric: '3'}], metrics=(metric,))
            b['primary'] = metric
            at, _ = L.insert_row(b, {'model': 'C', metric: '5.5'})
            self.assertEqual(at, 1)
            self.assertEqual(L.best_row(b)['model'], 'C')
            self.assertEqual(L.bold_cells(b), {(1, metric)})

    def test_comparison_sections_keep_their_own_links(self):
        anchors = L.paper_anchors()
        for slug in ('sedualvln', 'slow4fast-vln', 'vln-cache'):
            self.assertEqual(anchors[slug], 'main')
        self.assertEqual(anchors['supernav'], 'agentic')
        self.assertNotIn('odyssey', anchors)

    def test_pages_match_data(self):
        self.assertEqual(L.regenerate_all(check=True), [],
                         'run python scripts/leaderboards.py to regenerate the tables')

    def test_every_board_is_on_the_leaderboard_page_and_one_paper_page(self):
        for lang in ('zh', 'en'):
            hub = (L.ROOT / L.PAGES['leaderboard'][0 if lang == 'zh' else 1]).read_text(encoding='utf-8')
            papers = ''.join((L.ROOT / L.PAGES[k][0 if lang == 'zh' else 1]).read_text(encoding='utf-8')
                             for k in ('main', 'objectnav'))
            for bid in L.ORDER:
                self.assertEqual(hub.count(f'<!-- leaderboard:{bid} '), 1, (lang, bid))
                self.assertEqual(papers.count(f'<!-- leaderboard:{bid} '), 1, (lang, bid))

    def test_bold_skips_flagged_rows_and_marks_ties(self):
        b = board([{'model': 'A', 'SR': '90', 'SPL': '50', 'flag': '100 条子集'},
                   {'model': 'B', 'SR': '80', 'SPL': '60'},
                   {'model': 'C', 'SR': '80', 'SPL': '55'}])
        self.assertEqual(L.bold_cells(b), {(1, 'SR'), (2, 'SR'), (1, 'SPL')})

    def test_bold_is_per_group_and_needs_two_values(self):
        b = board([{'model': 'A', 'benchmark': 'X', 'SR': '50', 'SPL': '–'},
                   {'model': 'B', 'benchmark': 'X', 'SR': '40', 'SPL': '30'},
                   {'model': 'C', 'benchmark': 'Y', 'SR': '99', 'SPL': '99'}], group='benchmark')
        self.assertEqual(L.bold_cells(b), {(0, 'SR')})

    def test_zero_best_and_lower_is_better(self):
        b = board([{'model': 'A', 'SR': '0.0', 'NE': '3.5'},
                   {'model': 'B', 'SR': '0.0', 'NE': '1.2'}], metrics=('SR', 'NE'))
        self.assertEqual(L.bold_cells(b), {(1, 'NE')})

    def test_insert_row_keeps_sr_order_inside_group(self):
        b = board([{'model': 'A', 'benchmark': 'X', 'SR': '70'},
                   {'model': 'B', 'benchmark': 'X', 'SR': '50'},
                   {'model': 'C', 'benchmark': 'Y', 'SR': '90'}], group='benchmark')
        at, note = L.insert_row(b, {'model': 'D', 'benchmark': 'X', 'SR': '60'})
        self.assertEqual((at, note), (1, ''))
        at, note = L.insert_row(b, {'model': 'E', 'benchmark': 'Z', 'SR': '10'})
        self.assertEqual(at, 4)
        self.assertIn('Z', note)

    def test_links_follow_the_page_that_holds_the_paper(self):
        anchors = {'navx': 'agentic'}
        self.assertEqual(L.href('navx', 'zh', 'agentic', anchors), '#navx')
        self.assertEqual(L.href('navx', 'en', 'main', anchors), '/en/Agentic-Navigation-Papers/#navx')
        with self.assertRaises(ValueError):
            L.href('missing', 'zh', 'main', anchors)

    def test_metric_directions_match_page_script(self):
        js = (L.ROOT / 'assets' / 'js' / 'leaderboard.js').read_text(encoding='utf-8')
        m = re.search(r"var METRICS = \{([^}]*)\}", js)
        pairs = dict(re.findall(r"'?([\w-]+)'?: '(max|min)'", m.group(1)))
        self.assertEqual(pairs, L.METRICS)

    def test_english_cells(self):
        row = {'model': 'X (单目)', 'link': 'https://example.com', 'api': True, 'flag': '100 条子集、特权向导'}
        cell = L.model_cell(row, 'en', 'leaderboard', {})
        self.assertTrue(cell.startswith('[X (monocular)](https://example.com) <span class="lb-api"'))
        self.assertIn('<span class="lb-flag">100-episode subset; privileged guide</span>', cell)
        with self.assertRaises(ValueError):
            L.translate('X (新奇设定)', 'model')


if __name__ == '__main__':
    unittest.main()

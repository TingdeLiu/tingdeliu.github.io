#!/usr/bin/env python3
"""具身导航排行榜的唯一数据源与生成器。

数据：_data/leaderboards/<id>.json，一个基准一张表，中英文共用同一份数字。
输出：各页里由标记包住的区块

    <!-- leaderboard:<id> ... -->
    ……表格与表注……
    <!-- /leaderboard:<id> -->

区块出现在三类页面：排行榜汇总页 /VLN-Leaderboard/、指令跟随篇 /VLN-Papers/、
目标导航篇 /VLN-Papers-Extended/，每页都有中英两版。区块内容只能由本脚本生成，
手改会在 CI 的 --check 里报错。

    python scripts/leaderboards.py            # 按数据重写所有区块
    python scripts/leaderboards.py --check    # 只检查，区块与数据不一致时退出码 1

行里的 link 写论文锚点（如 robostral-navigate）时，脚本自己去三篇精读页里找它在哪篇，
同页渲染成 #锚点，跨页渲染成 /页面/#锚点，所以调篇（move_paper.py）后重新生成即可。
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / '_data' / 'leaderboards'

PAGES = {
    'main': ('_posts/research/2026-01-05-VLN-Papers-InstructionFollowing.md',
             '_translations/en/research/VLN-Papers.md', '/VLN-Papers/'),
    'objectnav': ('_posts/research/2026-01-06-VLN-Papers-ObjectNav.md',
                  '_translations/en/research/VLN-Papers-Extended.md', '/VLN-Papers-Extended/'),
    'agentic': ('_posts/research/2026-11-07-VLN-Papers-AgenticNav.md',
                '_translations/en/research/Agentic-Navigation-Papers.md', '/Agentic-Navigation-Papers/'),
    'leaderboard': ('_posts/research/2026-12-01-VLN-Leaderboard.md',
                    '_translations/en/research/VLN-Leaderboard.md', '/VLN-Leaderboard/'),
}
PAPER_PAGES = ('main', 'objectnav', 'agentic')
LEADERBOARD_URL = PAGES['leaderboard'][2]

# 表格顺序即编号顺序：①–③ 指令跟随、④–⑧ 目标导航、⑨ 长程多阶段、⑩ 物理真实仿真、⑪ 具身视觉追踪、⑫ 空中导航、⑬ 社交导航、⑭–⑮ 离散路线、⑯–⑰ 对话与需求、⑱–⑲ 空中导航、⑳ 多模态终身导航
ORDER = ['r2r-ce', 'rxr-ce', 'r2r-reverie', 'objectnav', 'hm3d-ovon',
         'image-goal', 'point-goal', 'multimodal-goal', 'lhpr-vln', 'vln-pe', 'evt-bench', 'openuav', 'social-nav',
         'r4r', 'rxr', 'cvdn', 'ddn', 'aerialvln', 'openfly', 'goat-bench']
CIRCLED = '①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳'

COLUMN_LABELS = {
    'model': ('模型', 'Model'), 'year': ('年份', 'Year'), 'benchmark': ('基准', 'Benchmark'),
    'paradigm': ('范式', 'Paradigm'), 'base': ('基模', 'Base model'),
    'setting': ('评测设置', 'Evaluation setting'), 'code': ('开源', 'Open source'),
    'train': ('训练来源', 'Training source'),
}
# TR 追踪率、CR 碰撞率（EVT-Bench）；FR 摔倒率、StR 卡住率（VLN-PE）；PSC 个人空间遵守率、H-Coll 行人碰撞率（社交导航）
METRICS = {'SR': 'max', 'SPL': 'max', 'NE': 'min', 'OSR': 'max',
           'ISR': 'max', 'CSR': 'max', 'CGT': 'max',
           'TR': 'max', 'CR': 'min', 'FR': 'min', 'StR': 'min',
           'PSC': 'max', 'H-Coll': 'min',
           'CLS': 'max', 'nDTW': 'max', 'SDTW': 'max', 'GP': 'max',
           'NSR': 'max', 'NSPL': 'max', 'SSR': 'max'}
MISSING = '–'

API_BADGE = {
    'zh': '<span class="lb-api" title="推理时调用 GPT / Gemini / Claude 等闭源大模型的 API">闭源 API</span>',
    'en': '<span class="lb-api" title="Calls a closed model such as GPT, Gemini or Claude through an API at inference time">Closed API</span>',
}
PARADIGM_EN = {'训练': 'Trained', '免训练': 'Training-free', MISSING: MISSING}
CODE_WORD = {'zh': {'yes': '是', 'no': '否'}, 'en': {'yes': 'Yes', 'no': 'No'}}

# 中文 → 英文的常用片段（模型名括号里的输入配置、灰显原因、基准写法）。
# 行里没写 *_en 字段时按这张表逐段替换；替换后仍含中文就报错，提示补 *_en。
TERMS = [
    ('单目标 STT', 'Single-target STT'), ('干扰 DT', 'Distracted DT'), ('歧义 AT', 'Ambiguity AT'),
    ('VLN-CE 零样本迁移', 'Zero-shot from VLN-CE'), ('VLN-PE 训练', 'Trained on VLN-PE'),
    ('VLN-CE 预训练 + VLN-PE 微调', 'VLN-CE, then VLN-PE fine-tuning'),
    ('已知行人位置与速度', 'oracle pedestrian positions and velocities'),
    ('前视 + 下视', 'front + down views'), ('五视角', 'five views'),
    ('单目，按需三视角', 'monocular, three views on demand'),
    ('四视角 · Astra', 'four views · Astra'), ('四视角 · Opus 5', 'four views · Opus 5'),
    ('单目 · ultra', 'monocular · ultra'), ('单目 · medium', 'monocular · medium'),
    ('180° FOV', '180° FOV'),
    ('单目', 'monocular'), ('全景', 'panoramic'), ('多目', 'multi-view'),
    ('四视角', 'four views'), ('三相机', 'three cameras'), ('三视角', 'three views'),
    ('条子集', '-episode subset'), ('条序列', 'sequences'), ('特权向导', 'privileged guide'),
    ('协议差异', 'protocol differences'), ('面向目标停止', 'stop facing the goal'),
    ('报告中的 Agent 对照', 'agent comparison in the report'),
    ('额外深度 / 地图 / 寻路接口', 'extra depth / map / pathfinding interfaces'),
    ('预算', 'budget'), ('子任务', 'subtasks'), ('汇总', 'Aggregate'), ('步', 'steps'),
    ('未注明版本', 'version unspecified'), ('六任务模拟', 'six-task simulation'),
    ('先验探索帧', 'prior exploration frames'),
    ('、', '; '), ('，', ', '), ('（', ' ('), ('）', ')'),
]
CJK = re.compile(r'[　-〿㐀-鿿＀-￯]')


def translate(text, what):
    out = text
    for zh, en in TERMS:
        out = out.replace(zh, en)
    out = re.sub(r'(\d) -episode', r'\1-episode', out)
    out = re.sub(r'\s+\)', ')', re.sub(r'\(\s+', '(', out)).strip()
    if CJK.search(out):
        raise ValueError(f'{what}「{text}」没有英文写法：在行里补 *_en 字段，或往 TERMS 加一条')
    return out


# ---------------------------------------------------------------- data

def board_path(board_id):
    return DATA_DIR / f'{board_id}.json'


def load_board(board_id):
    return json.loads(board_path(board_id).read_text(encoding='utf-8'))


def load_boards():
    boards = {b: load_board(b) for b in ORDER}
    extra = sorted(p.stem for p in DATA_DIR.glob('*.json') if p.stem not in boards)
    if extra:
        raise SystemExit(f'_data/leaderboards 里有未登记的表 {extra}，请加进 ORDER')
    return boards


def dump_board(board):
    """一行一条记录的 JSON，便于 diff 和手工改。"""
    head = {k: v for k, v in board.items() if k != 'rows'}
    lines = ['{']
    for k, v in head.items():
        lines.append(f'  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False, indent=2)},'
                     .replace('\n', '\n  '))
    lines.append('  "rows": [')
    rows = [json.dumps(r, ensure_ascii=False) for r in board['rows']]
    lines.append(',\n'.join('    ' + r for r in rows))
    lines.append('  ]')
    lines.append('}')
    return '\n'.join(lines) + '\n'


def save_board(board):
    board_path(board['id']).write_text(dump_board(board), encoding='utf-8', newline='\n')


# ---------------------------------------------------------------- anchors

PAPER_HEADING = re.compile(r'^(?:## \d+\. .+|### .+ \(20\d{2}\))\n\{: id="([^"]+)"\}', re.M)


def paper_anchors():
    """索引独立精读和带年份的对比小节，跳过迁移占位。"""
    where = {}
    for key in PAPER_PAGES:
        text = (ROOT / PAGES[key][0]).read_text(encoding='utf-8')
        for anchor in PAPER_HEADING.findall(text.replace('\r\n', '\n')):
            where.setdefault(anchor, key)
    return where


def page_url(key, lang):
    url = PAGES[key][2]
    return '/en' + url if lang == 'en' else url


def href(link, lang, host, anchors):
    if not link:
        return None
    if re.match(r'https?://', link) or link.startswith('/'):
        return link
    page = anchors.get(link)
    if page is None:
        raise ValueError(f'找不到论文锚点 #{link}：三篇精读页里没有 `{{: id="{link}"}}` 的论文标题')
    return f'#{link}' if page == host else f'{page_url(page, lang)}#{link}'


# ---------------------------------------------------------------- rendering

def text_field(row, key, lang):
    value = row.get(key)
    if value in (None, ''):
        return ''
    if lang == 'zh':
        return value
    return row.get(f'{key}_en') or translate(value, key)


def model_cell(row, lang, host, anchors):
    name = text_field(row, 'model', lang)
    target = href(row.get('link'), lang, host, anchors)
    cell = f'[{name}]({target})' if target else name
    if row.get('api'):
        cell += ' ' + API_BADGE[lang]
    flag = text_field(row, 'flag', lang)
    if flag:
        cell += f' <span class="lb-flag">{flag}</span>'
    suffix = text_field(row, 'suffix', lang)
    if suffix:
        cell += suffix if suffix.startswith('<') else ' ' + suffix
    return cell


def code_cell(value, lang):
    if not value or value == MISSING:
        return MISSING
    if value.startswith('http'):
        return f'[{CODE_WORD[lang]["yes"]}]({value})'
    return CODE_WORD[lang]['yes' if value == '是' else 'no']


def num(value):
    try:
        return float(str(value).strip().lstrip('≈~≥≤'))
    except ValueError:
        return None


def bold_cells(board):
    """加粗规则（与 assets/js/leaderboard.js 一致）：同一基准 / 评测设置内、不带灰显标记的行、
    至少两个数值时取最优，并列都加粗；越大越好的指标最优值为 0 时不加粗。"""
    group_key = board.get('group')
    groups = {}
    for i, row in enumerate(board['rows']):
        if row.get('flag'):
            continue
        groups.setdefault(row.get(group_key, '') if group_key else '', []).append(i)
    bold = set()
    for members in groups.values():
        for m in board['metrics']:
            vals = [(i, num(board['rows'][i].get(m, MISSING))) for i in members]
            vals = [(i, v) for i, v in vals if v is not None]
            if len(vals) < 2:
                continue
            best = (min if METRICS[m] == 'min' else max)(v for _, v in vals)
            if METRICS[m] == 'max' and best == 0:
                continue
            bold.update((i, m) for i, v in vals if v == best)
    return bold


def header(board, lang):
    labels = board.get('labels_en', {}) if lang == 'en' else {}
    cells = []
    for col in board['columns']:
        if col in METRICS:
            cells.append(f'{col} {"↓" if METRICS[col] == "min" else "↑"}')
        else:
            cells.append(labels.get(col) or COLUMN_LABELS[col][0 if lang == 'zh' else 1])
    return cells


def render_table(board, lang, host, anchors):
    cols = board['columns']
    head = header(board, lang)
    out = ['| ' + ' | '.join(head) + ' |',
           '|' + '|'.join(':-----' if c == 'model' else ':----:' for c in cols) + '|']
    bold = bold_cells(board)
    for i, row in enumerate(board['rows']):
        cells = []
        for col in cols:
            if col == 'model':
                v = model_cell(row, lang, host, anchors)
            elif col == 'code':
                v = code_cell(row.get('code'), lang)
            elif col == 'paradigm':
                p = row.get('paradigm') or MISSING
                v = p if lang == 'zh' else PARADIGM_EN[p]
            elif col in METRICS:
                v = str(row.get(col, MISSING))
                if (i, col) in bold:
                    v = f'**{v}**'
            elif col == 'year':
                v = str(row.get('year', MISSING))
            else:
                v = text_field(row, col, lang) or MISSING
            cells.append(v)
        out.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)


def board_title(board, lang):
    return f'{CIRCLED[ORDER.index(board["id"])]} {board["title"][lang]}'


def render_board(board, lang, host, anchors):
    parts = []
    intro = board['intro'][lang].strip()
    if intro:
        parts.append(intro)
    parts.append(render_table(board, lang, host, anchors))
    notes = board['notes'][lang].strip()
    if notes:
        parts.append(notes)
    return '\n\n'.join(parts)


def best_row(board):
    """非灰显行里 主指标最高的一行（并列取先出现的）；分组表只看第一组。"""
    group_key = board.get('group')
    metric = board.get('primary', 'SR')
    rows = [r for r in board['rows'] if not r.get('flag') and num(r.get(metric, MISSING)) is not None]
    if group_key and rows:
        first = rows[0].get(group_key)
        rows = [r for r in rows if r.get(group_key) == first]
    return max(rows, key=lambda r: num(r[metric]), default=None)


def render_summary(boards, lang, anchors):
    """汇总页顶部的「各榜速览」。"""
    zh = lang == 'zh'
    out = ['| 榜单 | 任务 | 收录 | 领先方法（非灰色行） | 最佳成绩 |' if zh else
           '| Leaderboard | Task | Entries | Leading method (non-gray rows) | Best score |',
           '|:-----|:-----|:----:|:-----|:----:|']
    for bid in ORDER:
        b = boards[bid]
        top = best_row(b)
        scope = ''
        if top is not None and b.get('group'):
            scope = f' · {text_field(top, b["group"], lang)}'
        name = model_cell({**top, 'api': False, 'flag': '', 'suffix': ''}, lang, 'leaderboard', anchors) if top else MISSING
        metric = b.get('primary', 'SR')
        score = f'{metric} {top[metric]}' if top else MISSING
        out.append(f'| [{board_title(b, lang)}](#{bid}) | {b["task"][lang]} | {len(b["rows"])} | {name}{scope} | {score} |')
    return '\n'.join(out)


CROSS = [('r2r-ce', None, 'R2R-CE'), ('rxr-ce', None, 'RxR-CE'),
         ('objectnav', 'HM3D-v2', 'ObjectNav HM3D-v2'), ('hm3d-ovon', None, 'HM3D-OVON')]


def render_cross(boards, lang, anchors):
    """同一模型在几个主流基准上的 SR：只取非灰色行，至少出现在两个基准上的模型。"""
    seen = {}
    for bid, bench, _ in CROSS:
        for r in boards[bid]['rows']:
            if r.get('flag') or (bench and r.get('benchmark') != bench) or num(r.get('SR', MISSING)) is None:
                continue
            key = (r['model'], r.get('base', MISSING))
            entry = seen.setdefault(key, {'row': r, 'sr': {}})
            prev = entry['sr'].get(bid)
            if prev is None or num(r['SR']) > num(prev):
                entry['sr'][bid] = r['SR']
    rows = [e for e in seen.values() if len(e['sr']) >= 2]
    rows.sort(key=lambda e: (-len(e['sr']), -max(num(v) for v in e['sr'].values())))
    zh = lang == 'zh'
    out = ['| ' + ' | '.join(['方法' if zh else 'Method', '基模' if zh else 'Base model']
                             + [f'{label} SR' for *_, label in CROSS]) + ' |',
           '|:-----|:----:|' + ':----:|' * len(CROSS)]
    for e in rows:
        r = e['row']
        name = model_cell({**r, 'api': False, 'flag': '', 'suffix': ''}, lang, 'leaderboard', anchors)
        out.append('| ' + ' | '.join([name, r.get('base') or MISSING]
                                     + [e['sr'].get(bid, MISSING) for bid, *_ in CROSS]) + ' |')
    return '\n'.join(out)


# ---------------------------------------------------------------- regions

REGION = re.compile(r'(<!-- leaderboard:(?P<id>[\w-]+) [^\n]*-->\n)(?P<body>.*?)(\n<!-- /leaderboard:(?P=id) -->)', re.S)


def marker(region_id):
    source = ('_data/leaderboards/*.json' if region_id in ('summary', 'cross')
              else f'_data/leaderboards/{region_id}.json')
    return f'<!-- leaderboard:{region_id} generated from {source} by scripts/leaderboards.py; do not edit -->'


def render_region(region_id, boards, lang, host, anchors):
    if region_id == 'summary':
        return render_summary(boards, lang, anchors)
    if region_id == 'cross':
        return render_cross(boards, lang, anchors)
    if region_id not in boards:
        raise ValueError(f'未知的排行榜区块 {region_id}')
    return render_board(boards[region_id], lang, host, anchors)


def regenerate(text, boards, lang, host, anchors):
    def sub(m):
        rid = m.group('id')
        body = '\n' + render_region(rid, boards, lang, host, anchors) + '\n'
        return marker(rid) + '\n' + body + m.group(4)
    return REGION.sub(sub, text)


def page_files():
    for host, (zh, en, _) in PAGES.items():
        for lang, rel in (('zh', zh), ('en', en)):
            path = ROOT / rel
            if path.exists():
                yield host, lang, path


def run(check=False):
    stale = regenerate_all(check)
    if check:
        if stale:
            print('排行榜区块与 _data/leaderboards 不一致（运行 python scripts/leaderboards.py 重新生成）：')
            for p in stale:
                print(f'  {p.relative_to(ROOT).as_posix()}')
            return 1
        boards = load_boards()
        print(f'排行榜区块与数据一致（{len(boards)} 张表，{sum(len(b["rows"]) for b in boards.values())} 行）')
        return 0
    print('已重新生成：' + ('、'.join(p.relative_to(ROOT).as_posix() for p in stale) if stale else '无变化'))
    return 0


def regenerate_all(check=False):
    """重写（check=True 时只比较）所有页面里的区块，返回内容有变化的文件路径。"""
    boards = load_boards()
    anchors = paper_anchors()
    stale, used = [], set()
    for host, lang, path in page_files():
        raw = path.read_bytes().decode('utf-8')
        nl = '\r\n' if '\r\n' in raw else '\n'
        text = raw.replace('\r\n', '\n')
        used.update(m.group('id') for m in REGION.finditer(text))
        new = regenerate(text, boards, lang, host, anchors)
        if new != text:
            stale.append(path)
            if not check:
                path.write_bytes(new.replace('\n', nl).encode('utf-8'))
    missing = [b for b in ORDER if b not in used]
    if missing:
        print(f'⚠ 这些表没有出现在任何页面里：{missing}')
    return stale


# ---------------------------------------------------------------- insertion (供 vln-paper-insert 调用)

def insert_row(board, row):
    """按现有约定放进表里：有分组列的表插到同组内按主指标降序的位置（新组放表尾），
    否则整表按主指标降序；主指标缺失时放到组尾。返回 (下标, 提示)。"""
    rows = board['rows']
    group_key = board.get('group')
    note = ''
    candidates = list(range(len(rows)))
    if group_key:
        if not row.get(group_key):
            raise ValueError(f'表 {board["id"]} 按「{group_key}」分组，新行必须给 {group_key}')
        candidates = [i for i in candidates if rows[i].get(group_key) == row[group_key]]
        if not candidates:
            note = f'新增分组「{row[group_key]}」放在表尾，确认它不是已有分组的另一种写法'
    at = (candidates[-1] + 1) if candidates else len(rows)
    metric = board.get('primary', 'SR')
    new_score = num(row.get(metric, MISSING))
    if new_score is not None:
        for i in candidates:
            score = num(rows[i].get(metric, MISSING))
            if score is None or score < new_score:
                at = i
                break
    rows.insert(at, row)
    return at, note


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--check', action='store_true', help='只检查，不写文件')
    sys.exit(run(check=ap.parse_args().check))

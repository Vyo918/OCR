"""Select and compute grounded facts for a question, without a model."""
from dataclasses import dataclass
from difflib import SequenceMatcher
import json
from pathlib import Path
import re

from . import calc, facts, index


def _fold(s):
    return index.fold(index.norm(s or '')).replace(' ', '').lower()

PIPE_TERMS = ('管', '連通', '聯通', '連接')
SIZE_ATTRS = frozenset({'effective_volume', 'plan_volume', 'tank_dims'})
PUMP_NAME = re.compile(r'[\u4e00-\u9fff]+泵[A-Za-z]?')


@dataclass(frozen=True)
class Query:
    text: str
    family: str | None
    equipment: str | None
    indexes: tuple
    attrs: frozenset
    intent: str
    pump: str | None
    hard: tuple
    soft: tuple
    pipe: bool
    scope: str | None = None


def parse(question):
    q = _fold(question)
    glossary = json.loads(Path(__file__).with_name('glossary.json').read_text(encoding='utf-8'))
    candidates = [(len(_fold(f)), f) for f in facts.FAMILIES if _fold(f) in q]
    for group in glossary:
        family = next((f for f in facts.FAMILIES if f in group), None)
        if family:
            candidates.extend((len(_fold(term)), family) for term in group if _fold(term) in q and len(term) >= 2)
    family = max(candidates, default=(0, None))[1]
    if '泵' in q and family and _fold(family) not in q:
        family = None
    equip = [(len(_fold(e)), e) for e in facts.EQUIPMENT if _fold(e) in q]
    if '泵' in q:
        equip.append((1, '泵浦'))
    equipment = max(equip, default=(0, None))[1]
    indexes = re.findall(r'(\d)\s*[-+－]\s*(\d)', q)
    indexes = [a + '-' + b for a, b in indexes]
    if not indexes and family:
        m = re.search(re.escape(_fold(family)) + r'\((\d)\)', q)
        if m:
            indexes.append('(' + m.group(1) + ')')
    if not indexes and family:
        m = re.search(r'第(\d+|[一二三四五六七八九]?十[一二三四五六七八九]?|[一二三四五六七八九])组', q)
        if m:
            number = m.group(1)
            if not number.isdigit():
                digits = '一二三四五六七八九'
                if '十' in number:
                    before, after = number.split('十', 1)
                    number = str((digits.index(before) + 1 if before else 1) * 10 + (digits.index(after) + 1 if after else 0))
                else:
                    number = str(digits.index(number) + 1)
            indexes.append(f'({number})')
    indexes += [x.upper() for x in re.findall(r'泵(?:浦)?([a-z])', q)]
    terms = [(len(_fold(term)), attr) for attr, names in facts.ATTRS.items() for term in names if _fold(term) in q]
    attrs = {a for n, a in terms if n == max((x[0] for x in terms), default=0)}
    if '水深' in q:
        attrs.update(('effective_depth', 'label_depth'))
    if '容积' in q or '体积' in q:
        attrs.update(('effective_volume', 'plan_volume'))
        if '所需' in q or '需要' in q:
            attrs.add('required_volume')
        if '污泥' in q:
            attrs.add('sludge_volume')
    if '尺寸' in q or 'plannedsize' in q:
        attrs.add('tank_dims')
    if indexes and '平面图' in q and ('容积' in q or '体积' in q or '尺寸' in q or 'plannedsize' in q or '约多少' in q):
        attrs.update(('tank_dims', 'effective_volume'))
    if re.search(r'几[槽台只支组座个套]|多少[槽台只支组]|数量|共有|总共|一共|共几|总数', q):
        intent = 'count'
    elif re.search(r'合计|总计|加总|相加|总和|两区', q):
        intent = 'sum'
    elif re.search(r'哪.*[较最][大小多少高低]', q):
        intent = 'compare'
    elif re.search(r'是否一致|一致|相符|逐项相加', q):
        intent = 'check'
    else:
        intent = 'lookup'
    if '逐项相加' in q or '一致' in q or '相符' in q:
        intent = 'check'
    pump = None
    m = re.search(r'([\u4e00-\u9fff]+泵)', q)
    if m:
        pump = m.group(1)
        for prefix in ('的', '与', '和'):
            pump = pump.split(prefix)[-1]
    hard_text = q.replace('污水处理', '')
    hard = tuple(x for x in ('消防', '雨水', '滞洪', '污水') if x in hard_text)
    scope = None if '计算书' in q else re.search(r'槽\((\d+)\)|\((\d+)\)流程平面图', q)
    return Query(q, family, equipment, tuple(indexes), frozenset(attrs), intent, pump, hard,
                 tuple(_fold(x) for x in facts.SOFT_QUALIFIERS if _fold(x) in q), any(_fold(x) in q for x in PIPE_TERMS),
                 next((g for g in scope.groups() if g), None) if scope else None)


def _common(a, b):
    return max((len(a[i:j]) for i in range(len(a)) for j in range(i + 1, len(a) + 1) if a[i:j] in b), default=0)


def _overlap(entity, text):
    """Characters of the entity that the question shares in runs, e.g. entity 甲乙丙 in question 甲乙的丙丁 scores 2."""
    return sum(b.size for b in SequenceMatcher(None, _fold(entity), text, autojunk=False).get_matching_blocks())


def _family_count(query):
    return query.intent == 'count' and bool(query.family) and not query.equipment


def _sized(query):
    """體積/尺寸 asked with a family count: keep each tank's own size and volume rows, not only the count rows."""
    return _family_count(query) and bool(query.attrs & SIZE_ATTRS)


LEGEND_ATTRS = frozenset({'qty', 'length'})
LEGEND_TERMS = ('材质', '材料', '数量', '长度')


def _legend_rows(rows, query):
    """Legend qty/length rows for count, material or quantity questions. Name shares 2+ characters with the question; a size number in both must agree (60cm vs 75cm). Only the names sharing the most characters with the question are kept, so a generic word does not pull in other items."""
    if _family_count(query) or query.pipe or (query.intent != 'count' and not any(t in query.text for t in LEGEND_TERMS)):
        return []
    q_nums = set(re.findall(r'\d+(?:\.\d+)?', query.text))
    picked = []
    for r in rows:
        if r.get('source') != 'legend' or r.get('attr') not in LEGEND_ATTRS:
            continue
        entity = _fold(r.get('entity', ''))
        name = re.sub(r'\d+(?:\.\d+)?\s*(?:cm|mm|m)?', '', entity)
        e_nums = set(re.findall(r'\d+(?:\.\d+)?', entity))
        score = _common(name, query.text)
        if score >= 2 and (not q_nums or not e_nums or q_nums & e_nums):
            picked.append((score, r))
    best = max((score for score, _ in picked), default=0)
    return [r for score, r in picked if score == best]


def select(rows, query):
    by_id = {r.get('id'): r for r in rows}
    def member_family(r):
        members = r.get('extra', {}).get('members', [])
        return any(_fold(query.family) in _fold(by_id.get(x, {}).get('entity', '')) for x in members)
    def family_matches(r):
        if not query.family:
            return True
        entity = _fold(r.get('entity', ''))
        # Prefer explicit entity names over a parser's fuzzy family classification.
        named = [f for f in facts.FAMILIES if _fold(f) in entity]
        volume = r if r.get('source') == 'plan_volume' else next((v for v in rows if r.get('source') == 'check' and v.get('source') == 'plan_volume' and v.get('doc') == r.get('doc') and v.get('entity') == r.get('entity')), None)
        return (query.family in named if named else r.get('family') == query.family) or bool(volume and member_family(volume))
    if not query.family and not query.equipment and not query.pump and not (query.attrs & {'persons', 'sewage_flow', 'design_flow', 'water_quality'}):
        return _legend_rows(rows, query)
    selected = [r for r in rows if family_matches(r)]
    if query.family and query.equipment:
        selected = [r for r in selected if _fold(query.family) in _fold(r.get('entity', '') + r.get('section', ''))]
    if query.equipment:
        selected = [r for r in selected if _fold(query.equipment) in _fold(r.get('equipment') or r.get('entity')) or (query.equipment == '泵浦' and '泵' in _fold(r.get('entity'))) or (query.family and query.intent == 'check' and r.get('source') == 'calc' and r.get('attr') in query.attrs)]
    if query.hard:
        selected = [r for r in selected if all(h in _fold(r.get('entity', '') + r.get('section', '')) or (h == '滞洪' and query.pump) for h in query.hard)]
    if query.pump and not query.family:
        scores = {}
        for r in selected:
            m = re.search(r'[\u4e00-\u9fff]+泵', _fold(r.get('entity', '')))
            if m:
                name = m.group()
                score = _common(query.pump, name)
                if score >= 2 and score >= .6 * min(len(query.pump), len(name)):
                    scores[id(r)] = score
        best = max(scores.values(), default=0)
        selected = [r for r in selected if scores.get(id(r), 0) == best and best]
    if query.indexes:
        selected = [r for r in selected if str(r.get('index') or '').upper() in query.indexes]
    family_count = _family_count(query)
    sized = _sized(query)
    if query.attrs and not sized:
        selected = [r for r in selected if r.get('attr') in query.attrs]
    elif query.intent == 'count' and query.equipment:
        selected = [r for r in selected if r.get('attr') == 'qty']
    if family_count:
        selected = [r for r in selected if r.get('attr') in ('tank_dims', 'label_depth')
                    or (sized and r.get('attr') == 'effective_volume' and r.get('source') in ('calc', 'plan_dims'))]
        # Series includes other named tanks, but not unrelated series.
        selected += [r for r in rows if r not in selected and r.get('source') == 'plan_label' and r.get('attr') == 'label_depth' and str(r.get('index') or '').startswith('1-') and query.family == '初沉池']
    selected = [r for r in selected if r.get('source') != 'check' or not r.get('extra', {}).get('consistent', True) or query.intent == 'check']
    order = {s: i for i, s in enumerate(('calc', 'legend', 'pump_table', 'plan_label', 'plan_dims', 'plan_volume', 'check'))}
    preferred = next((a for a in ('required_volume', 'sludge_volume') if a in query.attrs), None)
    selected.sort(key=lambda r: (bool(preferred) and r.get('attr') != preferred,
                                 (('設計' in r.get('label', '') or r.get('label', '').startswith('設')),
                                  '实际' not in _fold(r.get('label', ''))) if '实际' in query.text else (False, False),
                                 -sum(x in _fold(r.get('entity', '')) for x in query.soft),
                                 -_overlap(r.get('entity', ''), query.text), sized and r.get('attr') == 'label_depth',
                                 order.get(r.get('source'), 99)))
    return selected[:24]


def _dims(r):
    """Size text of a tank_dims row: calc sheet L, W, H, D (m) with volume, or plan geometry length/width/depth with volume; None if neither."""
    extra = r.get('extra', {})
    if r.get('attr') != 'tank_dims':
        return None
    if all(k in extra for k in ('L', 'W', 'H', 'D', 'volume')):
        return (f'長 {calc.fmt(extra["L"] * 100)} cm、寬 {calc.fmt(extra["W"] * 100)} cm、池高 {calc.fmt(extra["H"] * 100)} cm、'
                f'有效水深 {calc.fmt(extra["D"] * 100)} cm（有效容積 L×W×D = {extra["volume"]:.2f} m3）')
    if all(k in extra for k in ('length_m', 'width_m', 'depth_m', 'volume_m3')):
        return (f'長 {calc.fmt(extra["length_m"])} m、寬 {calc.fmt(extra["width_m"])} m、水深 {calc.fmt(extra["depth_m"])} m'
                f'（平面實測，容積 L×W×D = {calc.fmt(extra["volume_m3"])} m3）')
    return None


def _v(r):
    value = r.get('value')
    if value is None:
        return _dims(r) or ''
    extra = r.get('extra', {})
    if r.get('attr') == 'power' and extra.get('phase') in (1, 3) and extra.get('frequency') is not None:
        phase = '單相' if extra['phase'] == 1 else '三相'
        return f'{phase} {calc.fmt(value)}V {extra["frequency"]}Hz'
    return (r.get('op') or '') + (calc.fmt(value) if isinstance(value, (int, float)) else str(value or '')) + (' ' + r['unit'] if r.get('unit') else '')


def _renderable(r):
    """A row whose printed value renders non-empty; a valueless row with no size text is skipped."""
    return bool(_v(r))


def _by_index(rows):
    """First row per index, sorted by index."""
    first = {}
    for r in rows:
        first.setdefault(str(r['index']), r)
    return [first[k] for k in sorted(first)]


def _sized_rows(rows):
    """Calc-sheet tank_dims rows and plan-measured effective_volume rows, one per index."""
    calc = _by_index(r for r in rows if r.get('source') == 'calc' and r.get('attr') == 'tank_dims' and r.get('index'))
    measured = _by_index(r for r in rows if r.get('source') == 'plan_dims' and r.get('attr') == 'effective_volume'
                         and r.get('index') and isinstance(r.get('value'), (int, float)))
    return calc, measured


def _sized_lines(rows, labels):
    """Per-tank volumes from calc tank_dims and plan-measured effective_volume rows, reconciled to the labels-by-name count."""
    calc, measured = _sized_rows(rows)
    calc_vols = [f'{r["index"]} {r["extra"]["volume"]:.2f} m3 [calc sheet, {r["id"]}]' for r in calc if isinstance(r.get('extra', {}).get('volume'), (int, float))]
    plan_vols = [f'{r["index"]} {r["value"]:.2f} m3 [plan measurement, {r["id"]}]' for r in measured]
    lines = []
    vols = calc_vols + plan_vols
    if vols:
        lines.append(f'per-tank volumes ({len(calc) + len(measured)} different tanks, each sized once): {"; ".join(vols)}')
    if calc or measured:
        if len(calc) + len(measured) == labels:
            lines.append(f'sized tanks: {labels} different tanks = {len(calc)} sized on the calc sheet + {len(measured)} sized by plan measurement; not design vs actual: list all {labels} with their volumes')
        else:
            lines.append(f'calc sheet sizes {len(calc)} tanks, plan measurement sizes {len(measured)}, labels by name {labels}: report each source')
    return lines


DIRECT_EXCLUDE = ('計算', '设计', '設計', '平面', '實測', '实测', '計算書')


def _m(v):
    return f'{v:g}'


def _direct(rows, query):
    """The whole answer to a sized family count the drawings reconcile: calc-sheet and plan-measured tanks together are the plan labels by name. None when the question is scoped to one source or one index, or the counts disagree."""
    if not _sized(query) or query.pipe or query.indexes or query.scope or any(_fold(t) in query.text for t in DIRECT_EXCLUDE):
        return None
    calc_rows, measured = _sized_rows(rows)
    labels = sorted({str(r['index']) for r in rows if r.get('source') == 'plan_label' and r.get('family') == query.family and r.get('index')})
    covered = [str(r['index']) for r in measured]
    if not calc_rows or not measured or len(calc_rows) + len(measured) != len(labels) or not set(covered) <= set(labels):
        return None
    if not all(isinstance(r.get('extra', {}).get('volume'), (int, float)) for r in calc_rows):
        return None
    geometry = {str(r['index']): r.get('extra', {}) for r in rows if r.get('source') == 'plan_dims' and r.get('attr') == 'tank_dims' and r.get('index')}
    lines = []
    for r in calc_rows:
        e = r['extra']
        size = f'（長 {_m(e["L"])} m × 寬 {_m(e["W"])} m × 有效水深 {_m(e["D"])} m）' if all(k in e for k in ('L', 'W', 'D')) else ''
        lines.append(f'- 計算書 {r["index"]}：{e["volume"]:.2f} m³{size}[{r["id"]}]')
    for r in measured:
        g = geometry.get(str(r['index']), {})
        size = f'（平面實測 長 {_m(g["length_m"])} m × 寬 {_m(g["width_m"])} m × 水深 {_m(g["depth_m"])} m）' if all(k in g for k in ('length_m', 'width_m', 'depth_m')) else ''
        lines.append(f'- {query.family}({r["index"]})：{r["value"]:.2f} m³{size}[{r["id"]}]')
    n = len(calc_rows)
    measured_text = '、'.join(f'({i})' for i in covered)
    uncovered = '、'.join(f'({i})' for i in labels if i not in covered)
    head = f'{query.family}共 {n + len(measured)} 槽，各槽有效容積：'
    parts = [f'計算書 {n} 槽依計算書尺寸']
    if measured_text:
        parts.append(f'{measured_text} 依平面圖實測尺寸')
    if uncovered:
        parts.append(f'{uncovered} 在平面圖上未標尺寸，以計算書 {n} 槽的尺寸為準')
    tail = '；'.join(parts) + '。'
    return '\n'.join([head, *lines, tail])


def _lookup_direct(rows, query):
    """Answer only a single, explicitly named item and attribute."""
    if query.intent != 'lookup' or query.pipe or len(query.indexes) > 1:
        return None
    attrs = {
        'hp': r'(?:马力|hp)',
        'power': r'(?:电源|电压)',
        'bore': r'口径',
        'flow': r'流量',
        'head': r'扬程',
        'air': r'(?:风量|出风量)',
        'retention_time': r'(?:水力)?停留时间',
        'effective_volume': r'(?:有效)?(?:容积|体积|容量)',
        'effective_depth': r'(?:有效)?水深',
        'label_depth': r'(?:有效)?水深',
        'tank_dims': r'(?:规划)?尺寸',
        'design_flow': r'设计水量',
    }
    sources = {'calc': '計算書', 'legend': '圖例', 'pump_table': '設備表',
               'plan_label': '平面圖', 'plan_dims': '平面圖'}
    candidates = [r for r in rows if r.get('attr') in attrs and r.get('source') in sources]
    if not candidates:
        return None
    # Exact entity spelling and a complete question shape prevent fuzzy selection
    # from turning a related item or a multi-attribute question into an answer.
    matched = []
    for r in candidates:
        entity = _fold(r.get('entity'))
        if not entity:
            continue
        idx = str(r.get('index') or '')
        entity_pattern = re.escape(entity)
        if idx and _fold(idx) not in entity:
            folded_idx = _fold(idx)
            if folded_idx.startswith('(') and folded_idx.endswith(')'):
                number = re.escape(folded_idx[1:-1])
                entity_pattern = (r'(?:第' + number + r'组' + entity_pattern + '|'
                                  + entity_pattern + r'(?:' + re.escape(folded_idx) + r'|第' + number + r'组)?)')
            else:
                entity_pattern += re.escape(folded_idx)
        attribute = attrs[r['attr']]
        qualifier = r'(实际|设计)?'
        pattern = (r'(?:(计算书|图例|平面图|设备表)(?:中|上|的)?)?'
                   + entity_pattern + r'(?:的|每台的?|规格)?' + qualifier + attribute
                   + r'(?:规格)?(?:是|为)?(?:多少|为何|什么)\??')
        m = re.fullmatch(pattern, query.text)
        if not m:
            continue
        source, qualified = m.groups()
        if source and source != _fold(sources[r['source']]):
            continue
        if qualified and qualified not in _fold(r.get('label')):
            continue
        matched.append(r)
    if not matched or len({(_fold(r.get('entity')), str(r.get('index') or '')) for r in matched}) != 1:
        return None
    if len({(r['attr'], _v(r)) for r in matched}) != 1 or not _v(matched[0]):
        return None
    # Do not hide contradictory rows just because their source or label differs.
    item = _fold(matched[0].get('entity'))
    comparable = [r for r in candidates if _fold(r.get('entity')) == item
                  and r.get('attr') == matched[0]['attr']
                  and str(r.get('index') or '') == str(matched[0].get('index') or '')]
    if len({_v(r) for r in comparable}) != 1:
        return None
    r = matched[0]
    citations = '、'.join(f'[{x["id"]}]' for x in matched)
    source = '、'.join(dict.fromkeys(sources[x['source']] for x in matched))
    value = _v(r)
    if r['attr'] == 'tank_dims':
        value = value.split('（有效容積', 1)[0]
    entity = r['entity']
    idx = str(r.get('index') or '')
    if idx and _fold(idx) not in _fold(entity):
        entity += idx
    label = {'hp': '馬力', 'power': '電源', 'flow': '流量', 'head': '揚程'}.get(r['attr'], r.get('label') or r['attr'])
    label = re.sub(r'^(?:[A-Za-z]|\d+)\s*[.、．]\s*', '', label)
    return f'{entity}的{label}為 {value} {citations}（{source}）。'


def _sum_direct(query, computed):
    if not (re.search(r'相加|加总|合计|总计|总和', query.text)
            and re.search(r'一致|相符|符合|相同|吻合|等于|是否相等', query.text)):
        return None
    pattern = re.compile(r'^\w+ (?:persons|qty): ([\d.+]+) = ([\d.]+) \((F\d+(?:, F\d+)*)\); printed ([\d.]+) \((F\d+)\)$')
    matches = [m for line in computed if (m := pattern.fullmatch(line))]
    if len(matches) != 1:
        return None
    expr, total, ids, printed, printed_id = matches[0].groups()
    verdict = '一致' if float(total) == float(printed) else '不一致'
    citations = ' '.join(f'[{ident}]' for ident in ids.split(', '))
    return f'{verdict}：逐項相加 {expr} = {total} {citations}；表列總數 {printed} [{printed_id}]。'


def compute(rows, query, all_rows=None):
    lines = []
    if query.intent == 'count' and query.family and not query.equipment and not query.pipe:
        plans = [r for r in (all_rows if all_rows is not None else rows)
                 if r.get('source') == 'plan_volume' and query.scope
                 and re.search(r'槽\(' + re.escape(query.scope) + r'\)', _fold(r.get('section', '')))]
        if plans:
            by_id = {r.get('id'): r for r in (all_rows if all_rows is not None else rows)}
            for plan in plans:
                members = [by_id[x] for x in plan.get('extra', {}).get('members', []) if x in by_id]
                named = sorted({str(r['index']) for r in members if r.get('family') == query.family and r.get('index')})
                others = sorted({r['entity'] for r in members if r.get('family') != query.family and r.get('entity')})
                lines.append(f'plan {plan["section"]} labels by name: {len(named)} [{", ".join(named)}]')
                if others:
                    lines.append(f'other members: {", ".join(others)}')
            return lines[:8]
        tanks = sorted({str(r['index']) for r in rows if r.get('source') == 'calc' and r.get('attr') == 'tank_dims' and r.get('index')})
        named = sorted({str(r['index']) for r in rows if r.get('source') == 'plan_label' and r.get('family') == query.family and r.get('index')})
        series = sorted({str(r['index']) for r in rows if r.get('source') == 'plan_label' and r.get('index')})
        if _sized(query):
            lines += _sized_lines(rows, len(named))
        for name, items in [('calc tanks', tanks), ('labels by name', named), ('label numbering series', series)]:
            if items:
                lines.append(f'{name}: {len(items)} [{", ".join(items)}]')
    if query.intent in ('sum', 'count', 'check'):
        groups = {}
        for r in rows:
            if r.get('source') != 'check' and r.get('attr') in ('qty', 'persons') and isinstance(r.get('value'), (int, float)):
                groups.setdefault((r['source'], r['attr'], r.get('unit')), []).append(r)
        for (source, attr, unit), group in groups.items():
            parts = [r for r in group if r.get('entity')] if attr == 'persons' else group
            total = next((r for r in group if not r.get('entity') and r.get('unit') == 'person'), None) if attr == 'persons' else None
            if len(parts) > 1:
                expr = '+'.join(calc.fmt(r['value']) for r in parts)
                line = f'{source} {attr}: {expr} = {calc.fmt(calc.evaluate(expr))} ({", ".join(r["id"] for r in parts)})'
                if total:
                    line += f'; printed {calc.fmt(total["value"])} ({total["id"]})'
                lines.append(line)
    if query.intent == 'compare':
        for source in dict.fromkeys(r.get('source') for r in rows):
            group = [r for r in rows if r.get('source') == source and isinstance(r.get('value_si'), (int, float))]
            if len(group) > 1:
                group.sort(key=lambda r: r['value_si'], reverse=True)
                lines.append(source + ': ' + ' > '.join(f'{r["entity"]} {_v(r)} ({r["id"]})' for r in group))
    for r in rows:
        extra = r.get('extra', {})
        if r.get('source') == 'check' and query.intent == 'check':
            lines.append(f'{r["id"]}: {extra.get("expr")} = {calc.fmt(extra["computed"])}; printed {calc.fmt(extra["printed"])} ({"consistent" if extra.get("consistent") else "differs"})')
    if len(query.indexes) == 1:
        for r in rows:
            if r.get('source') == 'plan_dims' and r.get('attr') == 'effective_volume' and isinstance(r.get('value'), (int, float)):
                lines.append(f'measured plan volume for {r["entity"]}: {calc.fmt(r["value"])} m3 ({r["id"]})')
    groups = {}
    for r in rows:
        if r.get('source') not in ('check', 'plan_dims') and isinstance(r.get('value_si'), (int, float)):
            groups.setdefault((r.get('ekey'), r.get('attr'), r.get('unit_si')), []).append(r)
    for (_, attr, _), group in groups.items():
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                if a.get('source') == b.get('source'):
                    continue
                x, y = a['value_si'], b['value_si']
                if abs(x-y) > (.1 if attr == 'bore' else .005) * max(abs(x), abs(y)):
                    lines.append(f'{a["entity"]} {a.get("label")}: {_v(a)} ({a["source"]}, {a["id"]}) vs {_v(b)} ({b["source"]}, {b["id"]}): the drawings give two values')
    return lines[:8]


def _name_match(question, selected, rows):
    """Question pump name that the drawing spells shorter (OCR dropped a char): the drawing name is a contiguous part of it, at most 2 chars shorter, and the unique longest such name."""
    names = {}
    for r in rows:
        key = _fold(r.get('ekey') or r.get('entity'))
        if '泵' in key:
            names.setdefault(key, r.get('entity'))
    chosen = {_fold(r.get('ekey') or r.get('entity')) for r in selected}
    lines = []
    for piece in re.split(r'[的与與和]', re.sub(r'\s+', '', question or '')):
        m = PUMP_NAME.search(piece)
        if not m:
            continue
        term = _fold(m.group())
        if term in names:
            continue
        near = [k for k in names if 3 <= len(k) < len(term) <= len(k) + 2 and k in term]
        longest = max((len(k) for k in near), default=0)
        best = [k for k in near if len(k) == longest]
        if len(best) == 1 and best[0] in chosen:
            lines.append(f'name match: question 「{m.group()}」 = drawing 「{names[best[0]]}」 '
                         f'(question name is {len(term) - len(best[0])} char(s) longer; drawing name likely OCR-dropped); '
                         'no other equipment name matches better')
    return lines


def context(question, rows):
    query = parse(question)
    selected = select(rows, query)
    if not selected:
        return None
    computed = (_name_match(question, selected, rows) + compute(selected, query, rows))[:8]
    shown = [r for r in selected if _renderable(r)]
    if not shown and not computed:
        return None
    lines = ['Fact rows parsed by code from the OCR text (values as printed; [Fnnn] row id, then source chunk id):']
    for r in shown:
        chunks = ', '.join(s['chunk'] for s in r.get('src', []))
        entity = r.get('entity', '')
        idx = str(r.get('index') or '')
        if idx and idx not in entity:
            entity += ' ' + idx
        lines.append(f'[{r["id"]}] {entity} | {r.get("label", "")} = {_v(r)} | {r.get("source", "")}: {r.get("section", "")} | {chunks} | printed: {r.get("text", "")}')
    if computed:
        lines.append('Computed by code from these rows (exact):')
        lines.extend('- ' + line for line in computed)
    return {'rows': shown, 'computed': computed, 'text': '\n'.join(lines),
            'direct': _sum_direct(query, computed) or _direct(selected, query) or _lookup_direct(selected, query)}

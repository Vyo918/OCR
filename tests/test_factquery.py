import os
import unittest
from unittest import mock

from docsearch import config, factquery
from docsearch.search import Engine


def row(i, entity, attr, value, source='calc', family=None, index=None, unit='', **extra):
    return dict(id=f'F{i:03}', doc='drawing', source=source, section='', entity=entity,
                family=family, equipment='泵浦' if '泵' in entity else None,
                index=index, ekey=entity, attr=attr, label=attr, op=None,
                value=value, unit=unit, value_si=value, unit_si=unit,
                text='printed', src=[dict(chunk=f'drawing#{i}', bbox=[])], extra=extra)


class FactQueryTests(unittest.TestCase):
    def test_required_volume_precedes_adopted_volume(self):
        for entity, required, adopted in (('接觸曝氣池', 226.67, 280.33),
                                         ('污泥貯留池', 41.3, 71.41)):
            rows = [row(1, entity, 'effective_volume', adopted, unit='m3'),
                    row(2, entity, 'required_volume', required, unit='m3')]
            for qualifier in ('所需', '需要', '計算所需'):
                with self.subTest(entity=entity, qualifier=qualifier):
                    result = factquery.context(f'{entity}{qualifier}容積是多少？', rows)
                    self.assertEqual([r['value'] for r in result['rows']], [required, adopted])
            result = factquery.context(f'{entity}容積是多少？', rows)
            self.assertEqual([r['value'] for r in result['rows']], [adopted])

    def test_actual_volume_loading_precedes_design_limit(self):
        rows = [row(1, '接觸曝氣池', 'volume_loading', 0.3, unit='kg/m3.d'),
                row(2, '接觸曝氣池', 'effective_volume', 280.33, unit='m3'),
                row(3, '接觸曝氣池', 'volume_loading', 0.24, unit='kg/m3.d'),
                row(4, '接觸曝氣池', 'volume_loading', 0.4, unit='kg/m3.d')]
        rows[0]['label'] = '設BOD容積負荷'
        rows[2]['label'] = '實際容積負荷'
        rows[3]['label'] = '設計容積負荷'
        query = factquery.parse('接觸曝氣池的實際容積負荷為何？')
        self.assertIn('volume_loading', query.attrs)
        selected = factquery.select(rows, query)
        self.assertEqual([(r['value'], r['unit']) for r in selected],
                         [(0.24, 'kg/m3.d'), (280.33, 'm3'),
                          (0.3, 'kg/m3.d'), (0.4, 'kg/m3.d')])

    def test_sludge_volume_and_actual_retention_time(self):
        rows = [row(1, '終沉池', 'effective_volume', 59.45, unit='m3'),
                row(2, '終沉池', 'sludge_volume', 4.13, unit='m3/d'),
                row(3, '初沉池', 'retention_time', 12, unit='hr'),
                row(4, '初沉池', 'retention_time', 13.1, unit='hr')]
        rows[2]['label'] = '設計水力停留時間'
        rows[3]['label'] = '停留時間'
        result = factquery.context('終沉池污泥體積是多少？', rows)
        self.assertEqual(result['rows'][0]['value'], 4.13)
        result = factquery.context('初沉池實際停留時間是多少？', rows)
        self.assertEqual(result['rows'][0]['value'], 13.1)

    def test_index_and_fallback(self):
        rows = [row(1, '初沉池', 'effective_depth', 3.2, family='初沉池', index='(1)', unit='m'),
                row(2, '初沉池(1-5)', 'label_depth', 1.85, 'plan_label', '初沉池', '1-5', 'm')]
        result = factquery.context('初沉池(1-5)的有效水深是多少？', rows)
        self.assertEqual([r['id'] for r in result['rows']], ['F002'])
        self.assertIn('drawing#2', result['text'])
        self.assertIsNone(factquery.context('消防泵浦幾HP?', rows))
        self.assertIsNone(factquery.context('筏基混凝土強度?', rows))

    def test_pump_comparison_and_conflict(self):
        rows = [row(1, '污水泵B', 'hp', 2, 'pump_table', index='B', unit='HP'),
                row(2, '污水泵C', 'hp', 5, 'pump_table', index='C', unit='HP'),
                row(3, '污水泵B', 'hp', 1, 'plan_label', index='B', unit='HP'),
                row(4, '污水泵C', 'hp', 5, 'plan_label', index='C', unit='HP')]
        result = factquery.context('污水泵 B 與污水泵 C 哪一種馬力較大？', rows)
        self.assertEqual(len(result['rows']), 4)
        text = '\n'.join(result['computed'])
        self.assertIn('pump_table', text)
        self.assertIn('plan_label', text)
        self.assertIn('F001', text)
        self.assertIn('F003', text)

    def test_person_check(self):
        rows = [row(i, name, 'persons', val, unit='person') for i, (name, val) in enumerate(
            [('店鋪', 82), ('圖書館', 62), ('關懷據點', 5), ('日間照護', 96), ('幼兒園', 17), ('集合住宅', 1338)], 1)]
        rows.append(row(7, '', 'persons', 1552, unit='person'))
        result = factquery.context('計算書列出的各用途使用人數逐項相加是否一致？', rows)
        self.assertIn('1600', '\n'.join(result['computed']))
        self.assertIn('1552', '\n'.join(result['computed']))

    def test_person_sum_check_direct_and_unrelated_question(self):
        rows = [row(1, '商店', 'persons', 20, unit='person'),
                row(2, '辦公室', 'persons', 30, unit='person'),
                row(3, '', 'persons', 49, unit='person')]
        question = '各用途人數相加是否等於表列總人數？'
        direct = factquery.context(question, rows)['direct']
        self.assertIn('不一致', direct)
        self.assertIn('20+30 = 50', direct)
        self.assertIn('49', direct)
        for ident in ('F001', 'F002', 'F003'):
            self.assertIn(ident, direct)
        rows[2]['value'] = 50
        direct = factquery.context(question, rows)['direct']
        self.assertIn('一致', direct)
        self.assertNotIn('不一致', direct)
        self.assertIsNone(factquery.context('表列總人數是多少？', rows)['direct'])

    def test_soft_qualifier(self):
        rows = [row(1, '接觸曝氣池細氣泡散氣盤', 'qty', 76, 'legend', '接觸曝氣池', unit='count')]
        self.assertEqual(factquery.context('接觸曝氣池所配置的總粗氣泡散氣盤數量是多少？', rows)['rows'][0]['value'], 76)

    def test_pump_name_does_not_match_unit_synonym(self):
        rows = [row(1, '洪放流泵', 'head', 17, 'pump_table', unit='m'),
                row(2, '放流池泵浦', 'head', 18, 'calc', '放流池', unit='m')]
        result = factquery.context('潛洪放流泵的揚程要求是多少？', rows)
        self.assertEqual([r['id'] for r in result['rows']], ['F001'])

    def test_name_match_line_for_ocr_dropped_prefix(self):
        rows = [row(1, '洪放流泵', 'head', 17, 'pump_table', unit='m')]
        computed = factquery.context('潛洪放流泵的揚程要求是多少？', rows)['computed']
        self.assertEqual(computed, ['name match: question 「潛洪放流泵」 = drawing 「洪放流泵」 (question name is 1 char(s) longer; drawing name likely OCR-dropped); no other equipment name matches better'])

    def test_name_match_line_with_index_letter(self):
        rows = [row(1, '放流泵A', 'head', 7, 'pump_table', index='A', unit='m')]
        computed = factquery.context('沉水放流泵A的揚程要求是多少？', rows)['computed']
        self.assertEqual(len(computed), 1)
        self.assertTrue(computed[0].startswith('name match: question 「沉水放流泵A」 = drawing 「放流泵A」'))

    def test_no_name_match_line_when_names_match_exactly(self):
        rows = [row(1, '洪放流泵', 'head', 17, 'pump_table', unit='m')]
        self.assertEqual(factquery.context('洪放流泵的揚程要求是多少？', rows)['computed'], [])

    def test_no_name_match_line_on_tie(self):
        rows = [row(1, '水放流泵A', 'head', 7, 'pump_table', index='A', unit='m'),
                row(2, '沉水放流泵', 'head', 9, 'pump_table', index='A', unit='m')]
        self.assertFalse([c for c in factquery.context('沉水放流泵A的揚程要求是多少？', rows)['computed'] if c.startswith('name match')])

    def test_no_name_match_line_when_question_name_is_too_long(self):
        rows = [row(1, '放流泵A', 'head', 7, 'pump_table', index='A', unit='m')]
        self.assertFalse([c for c in factquery.context('沉水北放流泵A的揚程要求是多少？', rows)['computed'] if c.startswith('name match')])

    def test_volume_members_and_no_cross_source_sum(self):
        rows = [row(1, '初沉池(1-1)', 'label_depth', 3.5, 'plan_label', '初沉池', '1-1', 'm'),
                row(2, '初沉池', 'effective_volume', 223.12, family='初沉池', unit='m3'),
                row(3, '處理槽', 'plan_volume', 239.5, 'plan_volume', unit='m3', members=['F001'])]
        result = factquery.context('兩區初沉池依圖面列出的容積合計約多少？', rows)
        self.assertEqual([r['id'] for r in result['rows']], ['F002', 'F003'])
        self.assertEqual(result['computed'], [])

    def test_pool_plan_volume_and_scoped_family_count(self):
        rows = [row(i, f'初沉池(2-{i})', 'label_depth', 2, 'plan_label', '初沉池', f'2-{i}', 'm')
                for i in range(1, 4)]
        rows.append(row(4, '抽水池(2-4)', 'label_depth', 2, 'plan_label', '抽水池', '2-4', 'm'))
        rows.append(row(5, '抽水池(2-4)', 'effective_volume', 24, 'plan_dims', '抽水池', '2-4', 'm3'))
        plan = row(6, '處理槽', 'plan_volume', 96, 'plan_volume',
                   members=['F001', 'F002', 'F003', 'F004'])
        plan['section'] = '污水處理槽(2)平面圖'
        rows.append(plan)
        result = factquery.context('抽水池(2-4)平面圖尺寸及有效容積？', rows)
        self.assertEqual([r['id'] for r in result['rows']], ['F005'])
        self.assertIn('measured plan volume for 抽水池(2-4): 24 m3 (F005)', result['computed'])
        count = factquery.context('污水處理槽(2)平面圖初沉池共有幾槽？', rows)
        self.assertIn('plan 污水處理槽(2)平面圖 labels by name: 3 [2-1, 2-2, 2-3]', count['computed'])

    def test_family_count_distinguishes_numbering_and_names(self):
        rows = [row(i, '初沉池', 'tank_dims', None, family='初沉池', index=f'({i})') for i in range(1, 4)]
        rows += [row(i+3, f'初沉池(1-{i})', 'label_depth', 1.85, 'plan_label', '初沉池', f'1-{i}', 'm') for i in range(1, 7)]
        rows.append(row(10, '抽水池(1-7)', 'label_depth', 1.85, 'plan_label', '抽水池', '1-7', 'm'))
        result = factquery.context('初沉池共幾槽？', rows)
        self.assertEqual(len(result['computed']), 3)
        self.assertIn('3 [', result['computed'][0])
        self.assertIn('6 [', result['computed'][1])
        self.assertIn('7 [', result['computed'][2])

    def test_lookup_ranks_entity_named_in_question(self):
        rows = [row(i, '調整池', 'water_quality', float(i), family='調整池', unit='mg/L') for i in range(1, 31)]
        rows.append(row(31, '調整池填料', 'qty', 14490, 'legend', '調整池', unit='m'))
        result = factquery.context('調整池填料長度是多少?', rows)
        self.assertIn('F031', [r['id'] for r in result['rows']])

    def test_pipe_question_gets_no_tank_counts(self):
        rows = [row(1, '調整池', 'tank_dims', None, family='調整池', index='(1)'),
                row(2, '調整池', 'tank_dims', None, family='調整池', index='(2)'),
                row(3, '調整池(2-1)', 'label_depth', 3.5, 'plan_label', '調整池', '2-1', 'm')]
        self.assertEqual(factquery.context('調整池至沉砂池的連通管幾支?', rows)['computed'], [])
        self.assertIn('calc tanks: 2', '\n'.join(factquery.context('調整池共幾槽?', rows)['computed']))

    def test_fact_line_shows_group_index_and_tank_dims_in_cm(self):
        rows = [row(1, '調整池', 'tank_dims', None, family='調整池', index='(1)', L=7.9, W=4.675, H=3.5, D=3.15, volume=116.34),
                row(2, '調整池', 'tank_dims', None, family='調整池', index='(2)'),
                row(3, '調整池', 'effective_depth', 3.15, family='調整池', index='(1)', unit='m')]
        text = factquery.context('調整池(1)的設計尺寸和有效水深是多少？', rows)['text']
        self.assertIn('[F001] 調整池 (1) | tank_dims = 長 790 cm、寬 467.5 cm、池高 350 cm、有效水深 315 cm（有效容積 L×W×D = 116.34 m3） | ', text)
        self.assertIsNone(factquery.context('調整池(2)的設計尺寸是多少？', rows))
        self.assertIn('[F003] 調整池 (1) | effective_depth = 3.15 m | ', text)
        pump = [row(4, '污水泵B', 'hp', 2, 'pump_table', index='B', unit='HP')]
        self.assertIn('[F004] 污水泵B | hp = 2 HP | ', factquery.context('污水泵B的馬力是多少？', pump)['text'])

    def volume_rows(self):
        rows = [row(i, '初沉池', 'tank_dims', None, family='初沉池', index=f'({i})', L=7.9, W=3.52, H=3.2, D=2.9, volume=80.61) for i in range(1, 4)]
        for i, index, depth, volume in [(4, '1-4', 1.85, 51.4448), (6, '1-5', 2.457, 68.325125), (8, '1-6', 1.85, 51.4448)]:
            dims = dict(length_m=7.9, width_m=3.52, depth_m=depth, volume_m3=volume)
            rows.append(row(i, f'初沉池({index})', 'tank_dims', None, 'plan_dims', '初沉池', index, 'm', **dims))
            rows.append(row(i + 1, f'初沉池({index})', 'effective_volume', volume, 'plan_dims', '初沉池', index, 'm3', **dims))
        rows += [row(10 + n, f'初沉池(1-{n})', 'label_depth', 1.85, 'plan_label', '初沉池', f'1-{n}', 'm') for n in range(1, 7)]
        return rows

    def test_mixed_count_and_volume_keeps_per_tank_size_rows(self):
        result = factquery.context('初沉池幾槽?體積各多少?', self.volume_rows())
        kinds = {(r['source'], r['attr']) for r in result['rows']}
        self.assertLessEqual({('calc', 'tank_dims'), ('plan_dims', 'tank_dims'), ('plan_dims', 'effective_volume')}, kinds)
        self.assertIn('51.44', result['text'])
        self.assertIn('68.33', result['text'])
        self.assertNotIn('=  |', result['text'])

    def test_per_tank_volumes_reconcile_to_labels_by_name(self):
        computed = factquery.context('初沉池幾槽?體積各多少?', self.volume_rows())['computed']
        self.assertEqual(computed[0], 'per-tank volumes (6 different tanks, each sized once): (1) 80.61 m3 [calc sheet, F001]; (2) 80.61 m3 [calc sheet, F002]; '
                                      '(3) 80.61 m3 [calc sheet, F003]; 1-4 51.44 m3 [plan measurement, F005]; 1-5 68.33 m3 [plan measurement, F007]; '
                                      '1-6 51.44 m3 [plan measurement, F009]')
        self.assertEqual(computed[1], 'sized tanks: 6 different tanks = 3 sized on the calc sheet + 3 sized by plan measurement; '
                                      'not design vs actual: list all 6 with their volumes')
        self.assertEqual(computed[2:], ['calc tanks: 3 [(1), (2), (3)]', 'labels by name: 6 [1-1, 1-2, 1-3, 1-4, 1-5, 1-6]',
                                        'label numbering series: 6 [1-1, 1-2, 1-3, 1-4, 1-5, 1-6]'])

    def test_sized_mismatch_reports_each_source(self):
        rows = [r for r in self.volume_rows() if not (r['source'] == 'plan_label' and r['index'] == '1-6')]
        computed = factquery.context('初沉池幾槽?體積各多少?', rows)['computed']
        self.assertEqual(computed[1], 'calc sheet sizes 3 tanks, plan measurement sizes 3, labels by name 5: report each source')

    def test_pure_count_computed_lines_unchanged(self):
        computed = factquery.context('初沉池共幾槽？', self.volume_rows())['computed']
        self.assertEqual(computed, ['calc tanks: 3 [(1), (2), (3)]', 'labels by name: 6 [1-1, 1-2, 1-3, 1-4, 1-5, 1-6]',
                                    'label numbering series: 6 [1-1, 1-2, 1-3, 1-4, 1-5, 1-6]'])

    def test_pure_count_selects_count_rows_only(self):
        rows = self.volume_rows()
        result = factquery.context('初沉池共幾槽？', rows)
        self.assertEqual(sorted(r['id'] for r in result['rows']), sorted(r['id'] for r in rows if r['attr'] in ('tank_dims', 'label_depth')))

    def test_plan_tank_dims_renders_size_and_volume(self):
        dims = next(r for r in self.volume_rows() if r['id'] == 'F004')
        text = factquery._v(dims)
        self.assertIn('長 7.9 m', text)
        self.assertIn('51.44 m3', text)

    def test_size_rows_survive_the_row_cap(self):
        rows = self.volume_rows() + [row(100 + n, f'初沉池(1-{n})', 'label_depth', 1.85, 'plan_label', '初沉池', f'1-{n}', 'm') for n in range(7, 40)]
        result = factquery.context('初沉池幾槽?體積各多少?', rows)
        self.assertEqual(len(result['rows']), 24)
        self.assertLessEqual({f'F{i:03}' for i in range(1, 10)}, {r['id'] for r in result['rows']})


CHUNK = {"id": "D#0", "doc": "D", "kind": "block", "bbox": [0, 0, 20, 10], "body": "初沉池 3 槽", "text": "初沉池 3 槽", "section": ""}
DIRECT_TEXT = ('初沉池共 6 槽，各槽有效容積：\n'
               '- 計算書 (1)：80.61 m³（長 7.9 m × 寬 3.52 m × 有效水深 2.9 m）[F001]\n'
               '- 計算書 (2)：80.61 m³（長 7.9 m × 寬 3.52 m × 有效水深 2.9 m）[F002]\n'
               '- 計算書 (3)：80.61 m³（長 7.9 m × 寬 3.52 m × 有效水深 2.9 m）[F003]\n'
               '- 初沉池(1-4)：51.44 m³（平面實測 長 7.9 m × 寬 3.52 m × 水深 1.85 m）[F005]\n'
               '- 初沉池(1-5)：68.33 m³（平面實測 長 7.9 m × 寬 3.52 m × 水深 2.457 m）[F007]\n'
               '- 初沉池(1-6)：51.44 m³（平面實測 長 7.9 m × 寬 3.52 m × 水深 1.85 m）[F009]\n'
               '計算書 3 槽依計算書尺寸；(1-4)、(1-5)、(1-6) 依平面圖實測尺寸；(1-1)、(1-2)、(1-3) 在平面圖上未標尺寸，以計算書 3 槽的尺寸為準。')



class SingleLookupTests(unittest.TestCase):
    def test_single_named_pump_value_is_direct(self):
        rows = [row(1, '污水泵B', 'hp', 2, 'pump_table', index='B', unit='HP')]
        answer = factquery.context('污水泵B的馬力是多少？', rows)['direct']
        self.assertIsNotNone(answer)
        for part in ('2', 'HP', '[F001]', '設備表'):
            self.assertIn(part, answer)

    def test_power_preserves_phase_and_frequency(self):
        rows = [row(1, '污水泵B', 'power', 220, 'pump_table', index='B',
                    unit='V', phase=1, frequency=60)]
        answer = factquery.context('污水泵B的電源是多少？', rows)['direct']
        self.assertIn('單相 220V 60Hz', answer)
        self.assertNotIn('泵BB', answer)

    def test_multiple_indexed_items_are_not_one_item(self):
        rows = [row(1, '初沉池', 'tank_dims', None, family='初沉池', index='(1)',
                    L=2, W=3, H=4, D=3, volume=18),
                row(2, '初沉池', 'tank_dims', None, family='初沉池', index='(2)',
                    L=2, W=3, H=4, D=3, volume=18)]
        self.assertIsNone(factquery.context('初沉池的尺寸是多少？', rows)['direct'])

    def test_ambiguous_lookups_fall_back(self):
        base = row(1, '污水泵B', 'hp', 2, 'pump_table', index='B', unit='HP')
        other = row(2, '污水泵B', 'hp', 3, 'plan_label', index='B', unit='HP')
        cases = [
            ('污水泵B的馬力是多少？', [base, other]),
            ('污水泵B的實際馬力是多少？', [base]),
            ('污水泵B的設計馬力是多少？', [base]),
            ('污水泵B的馬力合計是多少？', [base]),
            ('污水泵B的馬力是否較大？', [base]),
            ('污水處理泵B的馬力是多少？', [base]),
            ('計算書中污水泵B的馬力是多少？', [base]),
        ]
        for question, rows in cases:
            with self.subTest(question=question):
                result = factquery.context(question, rows)
                self.assertTrue(result is None or result['direct'] is None)

class DirectAnswerTests(unittest.TestCase):
    def test_consistent_sized_count_gives_direct_answer(self):
        self.assertEqual(factquery.context('初沉池幾槽?體積各多少?', FactQueryTests.volume_rows(None))['direct'], DIRECT_TEXT)

    def test_no_direct_answer_when_scoped_or_not_sized(self):
        rows = FactQueryTests.volume_rows(None)
        for question in ('初沉池計算書幾槽體積多少?', '初沉池平面圖幾槽體積多少?', '初沉池設計幾槽體積多少?', '初沉池共幾槽？'):
            with self.subTest(question=question):
                self.assertIsNone(factquery.context(question, rows)['direct'])

    def test_no_direct_answer_when_counts_disagree(self):
        rows = [r for r in FactQueryTests.volume_rows(None) if not (r['source'] == 'plan_label' and r['index'] == '1-6')]
        self.assertIsNone(factquery.context('初沉池幾槽?體積各多少?', rows)['direct'])


class DirectAnswerEngineTests(unittest.TestCase):
    def engine(self):
        e = Engine.__new__(Engine)
        e.chunks = [CHUNK]
        e.outlines = {"D": ["outline"]}
        return e

    def prepared(self, question):
        fx = factquery.context(question, FactQueryTests.volume_rows(None))
        return {"queries": [], "cand": [0], "best": [0], "ev": [CHUNK], "fx": fx}

    def test_direct_answer_skips_llm(self):
        e = self.engine()
        question = '初沉池幾槽?體積各多少?'
        with mock.patch.dict(os.environ, {"DOCSEARCH_ABSENT_GUARD": "0", "DOCSEARCH_DIRECT_ANSWER": "1"}), \
                mock.patch.object(config, "REREAD", "0"), mock.patch.object(config, "VERIFY", False), \
                mock.patch.object(e, "prepare", return_value=self.prepared(question)), \
                mock.patch.object(e, "chat", side_effect=RuntimeError("LLM must not run")) as chat:
            result = e.answer(question)
        self.assertEqual(chat.call_count, 0)
        self.assertEqual(result["answer"], DIRECT_TEXT)
        self.assertTrue(result["direct"])
        self.assertEqual(result["reasoning"], "")
        self.assertEqual(result["llm"], config.LLM_ID)
        self.assertIn("facts", result)
        self.assertIn("computed", result)

    def test_switch_off_calls_llm(self):
        e = self.engine()
        question = '初沉池幾槽?體積各多少?'
        with mock.patch.dict(os.environ, {"DOCSEARCH_ABSENT_GUARD": "0", "DOCSEARCH_DIRECT_ANSWER": "0"}), \
                mock.patch.object(config, "REREAD", "0"), mock.patch.object(config, "VERIFY", False), \
                mock.patch.object(e, "prepare", return_value=self.prepared(question)), \
                mock.patch.object(e, "chat", return_value=("初沉池有6槽 [F001]", "")) as chat:
            result = e.answer(question)
        self.assertEqual(chat.call_count, 1)
        self.assertNotIn("direct", result)

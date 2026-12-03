import os
import unittest
from unittest.mock import patch

from docsearch import config, factquery
from docsearch.search import Engine


class PromptCompactionTests(unittest.TestCase):
    def setUp(self):
        self.engine = object.__new__(Engine)
        self.engine.outlines = {'D': ['outline']}
        self.chunks = [
            {'id': 'D#1', 'kind': 'block', 'text': 'shared line\nshared 24V\nunique 123'},
            {'id': 'D#2', 'kind': 'block', 'text': 'shared line\nshared 24V\nunique 456'},
        ]
        self.row = {'id': 'F001', 'entity': '調整池', 'family': '調整池',
                    'attr': 'effective_volume', 'label': '有效容積', 'value': 24,
                    'unit': 'm3', 'source': 'calc', 'text': 'shared 24V',
                    'src': [{'chunk': 'D#1'}]}

    def test_compacts_repeated_lines_and_fact_printed_text(self):
        fx = factquery.context('調整池有效容積', [self.row])
        with patch.dict(os.environ, {'DOCSEARCH_COMPACT': '1'}), patch.object(config, 'CONTEXT_MODE', 'chunks'):
            user = self.engine.build_prompt('question', self.chunks, fx)[1]
        self.assertEqual(user.count('shared line'), 1)
        self.assertEqual(user.count('shared 24V'), 1)
        for text in ('D#1', 'D#2', 'unique 123', 'unique 456', '[F001]', '24 m3'):
            self.assertIn(text, user)
        self.assertIn('D#1', user.split('<chunk id="D#2"')[1].split('</chunk>')[0])
        self.assertTrue(user.startswith('Document outline:\n## D\noutline\n\nEvidence chunks:'))

    def test_disabled_is_exact_original(self):
        fx = factquery.context('調整池有效容積', [self.row])
        with patch.dict(os.environ, {'DOCSEARCH_COMPACT': '0'}), patch.object(config, 'CONTEXT_MODE', 'chunks'):
            user = self.engine.build_prompt('question', self.chunks, fx)[1]
        self.assertEqual(user, 'Document outline:\n## D\noutline\n\nEvidence chunks:\n'
                         '<chunk id="D#1" kind="block">\nshared line\nshared 24V\nunique 123\n</chunk>\n\n'
                         '<chunk id="D#2" kind="block">\nshared line\nshared 24V\nunique 456\n</chunk>\n\n'
                         + fx['text'] + '\n\nQuestion: question')

    def test_does_not_remove_printed_substrings_or_duplicate_lines_in_same_chunk(self):
        self.chunks[0]['text'] = 'prefix shared 24V suffix\nrepeat\nrepeat'
        self.chunks[1]['text'] = 'other 987'
        fx = factquery.context('調整池有效容積', [self.row])
        with patch.dict(os.environ, {'DOCSEARCH_COMPACT': '1'}), patch.object(config, 'CONTEXT_MODE', 'chunks'):
            user = self.engine.build_prompt('question', self.chunks, fx)[1]
        self.assertIn('printed: shared 24V', user)
        self.assertEqual(user.splitlines().count('repeat'), 2)


if __name__ == '__main__':
    unittest.main()

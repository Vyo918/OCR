import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from docsearch.web import create_app


class WebDisplayTests(unittest.TestCase):
    def test_collection_reuse_and_answer_are_exposed_for_display(self):
        image = io.BytesIO()
        Image.new('RGB', (2, 2)).save(image, format='PNG')
        with tempfile.TemporaryDirectory() as temp:
            app = create_app(Path(temp))
            jobs = []
            with patch.object(app.state.web, 'enqueue', side_effect=jobs.append), TestClient(app, base_url='http://127.0.0.1') as client:
                token = client.get('/api/session').json()['csrf_token']
                headers = {'X-CSRF-Token': token}
                response = client.post('/api/collections', files={'files': ('drawing.png', image.getvalue(), 'image/png')}, headers=headers)
                cid = response.json()['id']
                jobs[-1]['start']()
                jobs[-1]['finish']({'ready': True, 'reused': True})
                self.assertTrue(client.get(f'/api/collections/{cid}').json()['reused'])
                response = client.post(f'/api/collections/{cid}/questions', json={'question': 'What?'}, headers=headers)
                jid = response.json()['id']
                jobs[-1]['start']()
                jobs[-1]['finish']({'answer': 'Evidence 00#1.\nchunk ids used: 00#1', 'queries': [], 'evidence': []})
                result = client.get(f'/api/collections/{cid}/questions/{jid}').json()['result']
                self.assertEqual(result['answer'], 'Evidence 00#1.')

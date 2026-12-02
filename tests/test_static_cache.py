import unittest

from fastapi.testclient import TestClient

from docsearch.web import create_app


class StaticCacheTests(unittest.TestCase):
    def test_index_and_static_revalidate(self):
        client = TestClient(create_app(), base_url="http://localhost")
        for path in ("/", "/static/app.js", "/static/progress.js"):
            with self.subTest(path=path):
                response = client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["cache-control"], "no-cache")
                self.assertEqual(response.headers["x-content-type-options"], "nosniff")
                self.assertIn("content-security-policy", response.headers)
                if path.startswith("/static/"):
                    cached = client.get(path, headers={"If-None-Match": response.headers["etag"]})
                    self.assertEqual(cached.status_code, 304)
                    self.assertEqual(cached.headers["cache-control"], "no-cache")

    def test_private_paths_remain_no_store(self):
        client = TestClient(create_app(), base_url="http://localhost")
        for path in ("/api/missing", "/images/missing"):
            with self.subTest(path=path):
                self.assertEqual(client.get(path).headers["cache-control"], "no-store")


if __name__ == "__main__":
    unittest.main()

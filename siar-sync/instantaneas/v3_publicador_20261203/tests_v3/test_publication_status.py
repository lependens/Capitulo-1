import json
import os
from unittest.mock import patch
from tests_v3.test_publish_bulk_regression import BulkPublishTests
from siar_sync_v3 import publish_v3, web_v3

class PublicationStatusTests(BulkPublishTests):
    def status(self):
        return json.loads((self.root/'ledger/publication_status.json').read_text())
    def test_phases_and_success(self):
        self.prepare(2)
        def push(token,relative_paths):
            self.assertEqual(self.status()['phase'],'subiendo')
            return self.push(token,relative_paths)
        self.perform(push)
        self.assertEqual(self.status()['phase'],'completada')
        with patch.object(web_v3,'ROOT',self.root):
            value=web_v3.publication_status()
        self.assertEqual(value['phase'],'completada')
        self.assertEqual(value['pending'],0)
    def test_error_and_pending_are_visible(self):
        self.prepare(2)
        with self.assertRaises(RuntimeError): self.perform(lambda *a,**kw:(False,'failed'))
        self.assertEqual(self.status()['phase'],'error')
        with patch.object(web_v3,'ROOT',self.root): value=web_v3.publication_status()
        self.assertEqual(value['pending'],4)
    def test_dead_process_is_interrupted(self):
        self.prepare(1)
        (self.root/'ledger/publication_status.json').write_text(json.dumps({'phase':'subiendo','pid':99999999}))
        with patch.object(web_v3,'ROOT',self.root): value=web_v3.publication_status()
        self.assertEqual(value['phase'],'interrumpida')
        self.assertEqual(value['pending'],2)

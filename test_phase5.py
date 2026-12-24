import unittest,os,json
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import requests
import observability as obs
import data_analysis_ollama as app
from test_security import USERS,AUTH_ENV
from llm_fallback import FallbackTransport


class TelemetryTests(unittest.TestCase):
    def test_admin(self):
        with patch.dict(os.environ,AUTH_ENV):
            for name,status in [('alice',403),('admin',200)]:
                r=app.app.test_client().get('/agent/metrics',headers={'Authorization':'Bearer '+USERS[name]['token']})
                self.assertEqual(r.status_code,status)
                if status==200:self.assertIn('p95_ms',r.json)

    def test_attribution(self):
        @obs.measured
        def fake(n):
            obs.provider(dict(success=False,total_tokens=n,secret='private-value'))
            obs.decision('tool','statistics_tool')
            return SimpleNamespace(status='failed',task_id=str(n),errors=['private-value'])
        with ThreadPoolExecutor(4) as pool:list(pool.map(fake,range(12)))
        rows=obs.snapshot()['recent'][-12:]
        for r in rows:
            self.assertEqual(r['tokens'],int(r['task_id']))
            self.assertEqual(r['provider_errors'],1)
            self.assertNotIn('private-value',json.dumps(r))

    def test_exception(self):
        with self.assertRaises(ValueError):obs.measured(int)('bad')
        self.assertEqual(obs.snapshot()['recent'][-1]['status'],'exception')

    def test_transport_cap(self):
        with patch.dict(os.environ,{},clear=True),patch('requests.post',side_effect=requests.Timeout()) as call:
            FallbackTransport('fake','model',60)._call('fixture')
            self.assertLessEqual(call.call_args.kwargs['timeout'][1],3)


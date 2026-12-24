"""Fault injection, concurrency and explicit budget enforcement regressions."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import math
import os
from threading import BoundedSemaphore, Event, Thread
import time
import unittest
from unittest.mock import Mock, patch

import pandas as pd
import requests

import data_analysis_ollama as app
from llm_fallback import FallbackTransport
import runtime_limits as limits
from test_fallback import response
from test_security import AUTH_ENV, USERS


OK={'candidates':[{'content':{'parts':[{'text':'OK'}]}}]}


class ProviderReliabilityTests(unittest.TestCase):
    def setUp(self):
        environment=patch.dict(os.environ,{'GEMINI_API_KEYS':'two','GROQ_API_KEYS':'three','GROQ_API_KEY':'','LLM_REQUEST_INTERVAL_SECONDS':'0'},clear=True)
        environment.start(); self.addCleanup(environment.stop)

    def client(self): return FallbackTransport('one','models/test',.1)

    @patch('llm_fallback.requests.post')
    def test_timeout_then_server_error_then_groq_success(self,post):
        post.side_effect=[requests.Timeout('secret'),response(503),response(200,{'choices':[{'message':{'content':'Recovered'}}]})]
        client=self.client()
        self.assertEqual(client._call('test'),('Recovered',None))
        self.assertEqual(post.call_count,3)
        self.assertEqual([e['provider'] for e in client.events],['gemini','gemini','groq'])

    @patch('llm_fallback.requests.post')
    def test_cooldown_retries_only_when_eligible(self,post):
        client=self.client(); client.slots=client.slots[:1]
        post.side_effect=[response(429,retry='1'),response(200,OK)]
        with patch('llm_fallback.time.monotonic',return_value=100):
            self.assertIsNotNone(client._call('first')[1])
            self.assertIsNotNone(client._call('still cooling')[1])
        self.assertEqual(post.call_count,1)
        with patch('llm_fallback.time.monotonic',return_value=102):
            self.assertEqual(client._call('recovered'),('OK',None))
        self.assertEqual(post.call_count,2)

    @patch('llm_fallback.requests.post')
    def test_attempt_limit_is_shared_across_fallback_slots(self,post):
        client=self.client(); client.max_attempts=2
        post.side_effect=requests.ConnectionError('secret')
        self.assertIn('attempt limit',client._call('test')[1])
        self.assertEqual(post.call_count,2)

    @patch('llm_fallback.requests.post')
    def test_deadline_stops_fallback_after_slow_attempt(self,post):
        clock=[100.]
        def slow(*args,**kwargs):
            clock[0]+=2
            raise requests.Timeout()
        post.side_effect=slow
        client=self.client(); client.call_deadline=1
        with patch('llm_fallback.time.monotonic',side_effect=lambda:clock[0]):
            self.assertIn('deadline',client._call('test')[1])
        self.assertEqual(post.call_count,1)
        self.assertLessEqual(post.call_args.kwargs['timeout'][1],1)

    @patch('llm_fallback.requests.post')
    def test_slow_gemini_keys_leave_time_for_groq(self, post):
        clock = [100.0]

        def provider(url, *, timeout, **kwargs):
            if 'generativelanguage.googleapis.com' in url:
                clock[0] += sum(timeout)
                raise requests.ReadTimeout()
            return response(200, {'choices': [{'message': {'content': 'Recovered'}}]})

        client = FallbackTransport('one', 'models/test', 60)
        client.call_deadline = 20
        post.side_effect = provider
        with patch('llm_fallback.time.monotonic', side_effect=lambda: clock[0]):
            self.assertEqual(client._call('test'), ('Recovered', None))
        self.assertEqual([event['provider'] for event in client.events], ['gemini', 'groq'])
        self.assertEqual(clock[0], 105.0)
        self.assertGreater(post.call_args.kwargs['timeout'][1], 0)

    @patch('llm_fallback.requests.post')
    def test_streaming_body_is_size_limited_and_closed(self,post):
        client=self.client(); client.slots=client.slots[:1]; client.max_response_bytes=1024
        raw=response(200); raw.iter_content.return_value=[b'x'*1025]; post.return_value=raw
        self.assertIsNotNone(client._call('test')[1])
        raw.close.assert_called_once()
        self.assertEqual(client.events[-1]['error_type'],'ValueError')

    @patch('llm_fallback.requests.post')
    def test_slow_body_checks_monotonic_deadline_and_closes(self,post):
        clock=[0.]
        def chunks(*args,**kwargs):
            for item in [b'{',b'}']:
                clock[0]+=.6
                yield item
        raw=response(200); raw.iter_content.side_effect=chunks; post.return_value=raw
        client=self.client(); client.call_deadline=1
        client.slots = client.slots[:1]
        with patch('llm_fallback.time.monotonic',side_effect=lambda:clock[0]):
            self.assertIn('deadline',client._call('test')[1])
        raw.close.assert_called_once()

    @patch('llm_fallback.requests.post')
    def test_malformed_provider_payloads_fail_over_without_exception_leaks(self,post):
        for payload in [None,[],{'candidates':[]},{'candidates':[None]}, {'candidates':[{'content':{'parts':[{'text':{}}]}}]}]:
            with self.subTest(payload=payload):
                client=self.client()
                post.side_effect=[response(200,payload),response(200,OK)]
                self.assertEqual(client._call('test'),('OK',None))

    @patch('llm_fallback.requests.post')
    def test_retry_after_is_finite_and_clamped(self,post):
        for retry in ['NaN','inf','-2','999999','invalid']:
            with self.subTest(retry=retry):
                client=self.client(); client.slots=client.slots[:1]
                post.return_value=response(429,retry=retry)
                with patch('llm_fallback.time.monotonic',return_value=100): client._call('test')
                self.assertTrue(101<=client.slots[0]['ready_at']<=400)

    @patch('llm_fallback.requests.post')
    def test_pacing_cannot_sleep_past_deadline(self,post):
        client=self.client(); client.call_deadline=.1; client.request_interval=10; client.last_request=time.monotonic()
        with patch('llm_fallback.time.sleep') as sleep:
            self.assertIn('deadline',client._call('test')[1])
        sleep.assert_not_called(); post.assert_not_called()

    def test_transport_lock_wait_has_a_bound(self):
        client=self.client(); client.lock_timeout=.02
        held=Event(); release=Event()
        def holder():
            with client.lock:
                held.set(); release.wait(2)
        thread=Thread(target=holder); thread.start()
        try:
            self.assertTrue(held.wait(1)); started=time.perf_counter()
            self.assertIn('busy',client._call('test')[1])
            self.assertLess(time.perf_counter()-started,.5)
        finally: release.set(); thread.join(1)

    @patch('llm_fallback.requests.post')
    def test_slow_network_call_does_not_block_another_request(self, post):
        first_entered = Event()
        release_first = Event()

        def provider(url, *, json, **kwargs):
            if json['contents'][0]['parts'][0]['text'] == 'first':
                first_entered.set()
                if not release_first.wait(5):
                    raise AssertionError('First request was never released')
            return response(200, OK)

        post.side_effect = provider
        client = self.client()
        client.lock_timeout = .05
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(client._call, 'first')
            try:
                self.assertTrue(first_entered.wait(2))
                second = pool.submit(client._call, 'second')
                self.assertEqual(second.result(timeout=2), ('OK', None))
            finally:
                release_first.set()
            self.assertEqual(first.result(timeout=2), ('OK', None))
        self.assertEqual(client.request_count, 2)

    @patch('llm_fallback.requests.post')
    def test_telemetry_retention_is_bounded(self,post):
        client=self.client(); client.event_limit=3
        post.side_effect=[response(200,OK) for _ in range(8)]
        for _ in range(8): self.assertEqual(client._call('test'),('OK',None))
        self.assertEqual(len(client.events),3)
        self.assertEqual(client.request_count,8)

    def test_invalid_numeric_configuration_is_rejected(self):
        for variable,value in [('LLM_REQUEST_INTERVAL_SECONDS','NaN'),('LLM_MAX_ATTEMPTS','0'),('LLM_CALL_DEADLINE_SECONDS','-1')]:
            with self.subTest(variable=variable),patch.dict(os.environ,{variable:value}),self.assertRaises(ValueError):
                self.client()


class ApplicationReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.df=pd.DataFrame({'Amount':[10,20,30],'Region':['A','B','A']})
        self.addCleanup(app.TASK_STORE.clear)
        self.addCleanup(app.TASK_BYTES.clear)

    def test_cold_cache_load_is_single_flight(self):
        def load(): time.sleep(.03); return self.df,None
        with patch.object(app,'df_global',None),patch.object(app,'connect_and_fetch_data',side_effect=load) as connect,patch.object(app,'set_devanagari_font_preference'):
            with ThreadPoolExecutor(max_workers=6) as pool:
                results=list(pool.map(lambda _:app.ensure_data_loaded(),range(6)))
            self.assertEqual(connect.call_count,1)
            self.assertTrue(all(result[0] is self.df for result in results))

    def test_failed_refresh_retains_previous_snapshot(self):
        with patch.object(app,'df_global',self.df),patch.object(app,'connect_and_fetch_data',return_value=(None,'Database unavailable.')):
            self.assertIsNone(app.ensure_data_loaded(force_reload=True)[0])
            self.assertIs(app.ensure_data_loaded()[0],self.df)

    def test_row_column_and_memory_budgets_reject_before_computation(self):
        for name,value,df in [('MAX_DATASET_ROWS',2,self.df),('MAX_DATASET_COLUMNS',1,self.df),
                              ('MAX_DATASET_BYTES',1000,pd.DataFrame({'Text':['x'*5000]}))]:
            with self.subTest(limit=name),patch.object(limits,name,value),self.assertRaises(limits.ResourceLimitError):
                app.run_agent('Count rows',df)

    def test_group_limit_rejects_without_silent_truncation(self):
        with patch('insightbot_analysis.MAX_RESULT_GROUPS',1):
            result=app.statistics_tool(app.AgentState('limit','test'),{'operation':'count_rows','group_by':'Region'},self.df)
        self.assertFalse(result.success)
        self.assertIn('group limit',result.error)

    def test_sql_chunk_loader_stops_at_budget(self):
        generated=[]
        def chunks():
            for i in range(10): generated.append(i); yield self.df
        with patch.object(app.pd,'read_sql',return_value=chunks()),patch.object(app,'MAX_DATASET_ROWS',4),self.assertRaises(limits.ResourceLimitError):
            app.read_sql_bounded('SELECT * FROM dbo.AnalyticsRecords',Mock())
        self.assertEqual(generated,[0,1])

    def test_trace_count_byte_budgets_and_chart_payload_pruning(self):
        with patch.object(app,'TASK_RETENTION_LIMIT',2):
            for i in range(5): app.store_state(app.AgentState(str(i),'test'))
        self.assertEqual(len(app.TASK_STORE),2)
        state=app.AgentState('big','test'); state.observations=[{'data':'x'*5000}]
        with patch.object(app,'MAX_TRACE_BYTES',1000): app.store_state(state)
        self.assertTrue(app.TASK_STORE['big']['trace_truncated'])
        state=app.AgentState('chart','test'); state.tool_results=[{'charts':['data:image/png;base64,AAAA']}]
        app.store_state(state)
        self.assertEqual(app.TASK_STORE['chart']['tool_results'][0]['charts'],[])
        self.assertEqual(state.tool_results[0]['charts'],['data:image/png;base64,AAAA'])
        with patch.object(app,'MAX_TRACE_STORE_BYTES',1500):
            for i in range(10): app.store_state(app.AgentState(str(i),'test'))
            self.assertLessEqual(sum(app.TASK_BYTES.values()),1500)

    def test_concurrent_calculations_have_unique_isolated_tasks(self):
        with ThreadPoolExecutor(max_workers=8) as pool:
            states=list(pool.map(lambda i:app.run_agent('Sum Amount',pd.DataFrame({'Amount':[i,i+1]})),range(20)))
        self.assertEqual(len({s.task_id for s in states}),20)
        self.assertEqual([next(r['data']['value'] for r in s.tool_results if r['tool_name']=='statistics_tool') for s in states],[2*i+1 for i in range(20)])

    def test_concurrent_charts_are_distinct_and_figures_are_closed(self):
        with ThreadPoolExecutor(max_workers=3) as pool:
            results=list(pool.map(lambda i:app.visualization_tool(app.AgentState(str(i),'Chart'),
                {'data':[{'x':'A','y':i+1},{'x':'B','y':8-i}],'x':'x','y':'y','title':f'Chart {i}'},self.df),range(3)))
        self.assertTrue(all(result.success for result in results))
        self.assertEqual(len({result.charts[0] for result in results}),3)
        self.assertEqual(app.plt.get_fignums(),[])

    def test_chart_limits_and_invalid_pies_return_clear_failures(self):
        for args in [{'data':[{'x':'A','y':0}],'chart_type':'pie'},
                     {'data':[{'x':'A','y':-1}],'chart_type':'pie'},
                     {'data':[{'x':'A','y':float('nan')}]},
                     {'data':[{'x':'A','y':1}]*101}, {'data':[{'x':'A'*257,'y':1}]}]:
            with self.subTest(args=str(args)[:80]):
                result=app.visualization_tool(app.AgentState('chart','Chart'),{'x':'x','y':'y',**args},self.df)
                self.assertFalse(result.success)

    def test_plot_failure_releases_lock_and_closes_figure(self):
        args={'data':[{'x':'A','y':1}],'x':'x','y':'y'}
        with patch('matplotlib.figure.Figure.savefig',side_effect=ValueError('invalid')):
            self.assertFalse(app.visualization_tool(app.AgentState('chart','Chart'),args,self.df).success)
        self.assertEqual(app.plt.get_fignums(),[])
        self.assertTrue(app.visualization_tool(app.AgentState('chart','Chart'),args,self.df).success)

    def test_cooperative_deadline_rejects_over_budget_result(self):
        original=app.TOOLS['statistics_tool']
        def slow(state,args,df): time.sleep(.03); return original.handler(state,args,df)
        with patch.dict(app.TOOLS,{'statistics_tool':replace(original,handler=slow)}),patch.object(app,'AGENT_DEADLINE_SECONDS',.01):
            state=app.run_agent('Sum Amount',self.df)
        self.assertEqual(state.status,'failed')
        self.assertIn('time budget',state.final_answer)

    def test_api_overload_returns_503_and_capacity_is_released(self):
        entered=Event(); release=Event(); original=app.run_agent
        def slow(*args): entered.set(); release.wait(2); return original(*args)
        headers={'Authorization':'Bearer '+USERS['alice']['token']}
        def send():
            return app.app.test_client().post('/analyze',headers=headers,json={'question':'Sum Amount'})
        with patch.dict(os.environ,AUTH_ENV),patch.object(app,'analysis_slots',BoundedSemaphore(1)),patch.object(app,'ensure_data_loaded',return_value=(self.df,None)),patch.object(app,'run_agent',side_effect=slow):
            with ThreadPoolExecutor(max_workers=1) as pool:
                future=pool.submit(send)
                try:
                    self.assertTrue(entered.wait(1)); result=send()
                    self.assertEqual(result.status_code,503)
                    self.assertEqual(result.headers['Retry-After'],'1')
                finally: release.set()
                self.assertEqual(future.result().status_code,200)
            self.assertEqual(send().status_code,200)

    def test_api_exception_does_not_leak_capacity(self):
        headers={'Authorization':'Bearer '+USERS['alice']['token']}
        with patch.dict(os.environ,AUTH_ENV),patch.object(app,'analysis_slots',BoundedSemaphore(1)),patch.object(app,'ensure_data_loaded',return_value=(self.df,None)):
            with patch.object(app,'run_agent',side_effect=RuntimeError('failure')):
                self.assertEqual(app.app.test_client().post('/analyze',headers=headers,json={'question':'Sum Amount'}).status_code,500)
            self.assertEqual(app.app.test_client().post('/analyze',headers=headers,json={'question':'Sum Amount'}).status_code,200)


if __name__=='__main__': unittest.main()

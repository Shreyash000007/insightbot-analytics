import os
import tempfile
import time
import unittest
import threading
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import data_analysis_ollama as app
from context_store import PersistentMemory
from insight_dialog import direct_metric
from test_security import USERS, AUTH_ENV


class PhaseFour(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path=Path(folder.name)/'context.db'
        self.df=pd.DataFrame(dict(Cost=[1,2,9],Team=['A','B','A'],Year=[2023,2024,2024]))

    def test_restart_and_isolation(self):
        m=PersistentMemory(self.path)
        key=m.save('a',self.df,{'pending':{'field':'Cost'}})
        new=PersistentMemory(self.path)
        self.assertEqual(new.read('a',self.df.copy(),key)['pending']['field'],'Cost')
        with self.assertRaises(LookupError):new.read('b',self.df,key)
        with self.assertRaises(LookupError):new.read('a',self.df.assign(Cost=[1,2,10]),key)
        self.assertNotIn(key.encode(),self.path.read_bytes())

    def test_expiry_and_capacity(self):
        m=PersistentMemory(self.path,limit=1)
        old=m.save('a',self.df,{})
        new=m.save('a',self.df,{})
        with self.assertRaises(LookupError):m.read('a',self.df,old)
        with patch('context_store.time.time',return_value=time.time()+901):
            with self.assertRaises(LookupError):m.read('a',self.df,new)

    def test_concurrent_storage(self):
        m=PersistentMemory(self.path)
        def pair(i):
            key=m.save('user',self.df,{'plan':i})
            return m.read('user',self.df,key)['plan']
        with ThreadPoolExecutor(8) as pool:self.assertEqual(list(pool.map(pair,range(24))),list(range(24)))

    def test_api_resume(self):
        with patch.dict(os.environ,AUTH_ENV),patch.object(app,'ensure_data_loaded',return_value=(self.df,None)),patch.object(app,'conversations',PersistentMemory(self.path)):
            headers={'Authorization':'Bearer '+USERS['alice']['token']}
            client=app.app.test_client()
            for question in ['Cost by Team','sum','for 2024']:
                app.conversations=PersistentMemory(self.path)
                r=client.post('/analyze',headers=headers,json={'question':question})
                self.assertEqual(r.status_code,200)
                headers['X-Insight-Context']=r.json['context']
            self.assertEqual(r.json['tool_results'][-1]['data']['analysis_result']['answer'],{'A':9,'B':2})

    def test_short_queue(self):
        slots=threading.BoundedSemaphore(1)
        slots.acquire()
        with patch.object(app,'analysis_slots',slots):
            timer=threading.Timer(.04,slots.release)
            timer.start()
            self.assertTrue(app.acquire_analysis())
            timer.join()
            slots.release()

    def test_queue_full(self):
        with patch.object(app,'analysis_slots',threading.Semaphore(0)),patch.object(app,'admission_waiters',threading.Semaphore(0)):
            self.assertFalse(app.acquire_analysis())

    def test_routing(self):
        for q,expected in [('Average of Cost above 1',5.5),('How many costs were above 2',None),
                           ('How many Cost were below 2.5',2),('Which Cost was the lowest',1),
                           ('Average Cost during 2024',5.5),('What are the Cost totals in each Team',{'A':10,'B':2}),
                           ('Average Cost during 2024 for A',None),('Max Cost in 2024 or 2025',None)]:
            spec=direct_metric(q,self.df)
            if expected is None:self.assertIsNone(spec)
            else:self.assertEqual(app.execute_analysis(spec,self.df)['analysis_result']['answer'],expected)


    def test_implicit_category(self):
        q='Find the combined Cost for A in 2024'
        plan=direct_metric(q,self.df)
        self.assertEqual(app.execute_analysis(plan,self.df)['analysis_result']['answer'],9)
        self.assertIsNone(direct_metric(q,self.df.assign(Other=['A','X','Y'])))
        self.assertIsNone(direct_metric('Total Cost for Z',self.df))
        self.assertIsNone(direct_metric(q,self.df.drop(columns=['Year'])))
        self.assertEqual(direct_metric('How many rows belong to A',self.df)['operation'],'count_rows')

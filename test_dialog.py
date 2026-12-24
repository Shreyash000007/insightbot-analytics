import os
import unittest
from unittest.mock import patch,MagicMock
import pandas as pd
import data_analysis_ollama as app
from test_security import USERS,AUTH_ENV
from insight_dialog import Memory
from insight_sql import compile_query,verified_sql
from insightbot_analysis import execute_analysis


class DialogTests(unittest.TestCase):
    def setUp(self):
        self.df=pd.DataFrame(dict(Revenue=[10,20,35],Region=['East','West','East'],Year=[2024,2025,2025]))
        self.client=app.app.test_client()
        for m in [patch.dict(os.environ,{**AUTH_ENV,'INSIGHTBOT_ANALYTICS_SQL':'sqlite'}),
                  patch.object(app,'ensure_data_loaded',side_effect=lambda:(self.df,None)),
                  patch.object(app,'conversations',Memory()),
                  patch.object(app.llm_client,'_call',side_effect=AssertionError('unexpected model call'))]:
            m.start()
            self.addCleanup(m.stop)

    def ask(self,q,key=None,user='alice',code=200):
        h={'Authorization':'Bearer '+USERS[user]['token']}
        if key: h['X-Insight-Context']=key
        r=self.client.post('/analyze',headers=h,json={'question':q})
        self.assertEqual(r.status_code,code,str(r.json)[:250])
        return r.json

    def answer(self,r):
        return next(t['data']['analysis_result']['answer'] for t in r['tool_results'] if t['tool_name']=='statistics_tool')

    def test_even_share(self):
        q='If all Revenue were split evenly across transactions, how much per transaction?'
        result=self.ask(q)
        self.assertAlmostEqual(self.answer(result),65/3)
        self.assertEqual(self.answer(self.ask('by Region',result['context'])),{'East':22.5,'West':20})
        self.assertAlmostEqual(self.answer(self.ask('SQL: Revenue divided equally among rows')),65/3)

    def test_no_guessed_share(self):
        from insight_dialog import direct_metric
        for request in ('Revenue split evenly among customers','Revenue divided equally among rows in 2024',
                        'Revenue split evenly among transactions, how much per record',
                        'Revenue and Tax split equally among rows'):
            self.assertIsNone(direct_metric(request,self.df))
        q='Revenue split evenly among transactions'
        self.assertIsNone(direct_metric(q,self.df.assign(Transactions=[1,2,3])))
        self.assertIsNone(direct_metric(q,self.df.assign(Revenue=[1,None,3])))

    def test_metric_variants(self):
        from insight_dialog import direct_metric
        self.assertEqual(self.answer(self.ask('What was the largest single Revenue?')),35)
        self.assertEqual(self.answer(self.ask('Revenue totals for each Region')),{'East':45,'West':20})
        self.assertEqual(self.answer(self.ask('Combined value of Revenue below 30')),30)
        self.assertIsNone(direct_metric('highest Revenue',self.df.assign(Revenues=[1,2,3])))
        self.assertIsNone(direct_metric('largest Revenue by Missing',self.df))

    def test_population_and_period(self):
        self.assertEqual(self.answer(self.ask('What was the average Revenue in the East Region?')),22.5)
        self.assertEqual(self.answer(self.ask('Split the 2025 Revenue total by Region')),{'East':35,'West':20})
        self.assertEqual(self.answer(self.ask('How many records exceeded 15 in Revenue?')),2)
        self.assertEqual(self.answer(self.ask('Add up the Revenue made in the West Region')),20)

    def test_year_replace_and_branch(self):
        first=self.ask('Sum Revenue by Region where Year = 2024')
        second=self.ask('what about 2025?',first['context'])
        self.assertEqual(self.answer(second),{'East':35,'West':20})
        self.assertEqual(self.answer(self.ask('now average',first['context'])),{'East':10})

    def test_filter_and_group(self):
        k=self.ask('Sum Revenue')['context']
        k=self.ask('where Region = "East"',k)['context']
        self.assertEqual(self.answer(self.ask('by Year',k)),{'2024':10,'2025':35})

    def test_ask_operation(self):
        r=self.ask('Revenue by Region')
        self.assertEqual(r['status'],'waiting_for_user')
        self.assertEqual(self.answer(self.ask('sum',r['context'])),{'East':45,'West':20})

    def test_ask_metric(self):
        r=self.ask('average by Region')
        self.assertEqual(self.answer(self.ask('Revenue',r['context'])),{'East':22.5,'West':20})

    def test_isolation(self):
        k=self.ask('Sum Revenue')['context']
        self.ask('by Year',k,'bob',409)

    def test_reload(self):
        k=self.ask('Sum Revenue')['context']
        self.df=self.df.copy()
        self.ask('by Year',k,code=409)

    def test_expiry(self):
        m=Memory(ttl=0)
        with self.assertRaises(LookupError): m.read('x',self.df,m.save('x',self.df,{}))

    def test_new_independent_question(self):
        k=self.ask('Sum Revenue where Year = 2024')['context']
        self.assertEqual(self.answer(self.ask('Max Revenue',k)),35)

    def test_chart(self):
        r=self.ask('Sum Revenue by Region')
        self.assertTrue(self.ask('show a bar chart',r['context'])['charts'])

    def test_chart_clarifies_group(self):
        k=self.ask('Sum Revenue')['context']
        r=self.ask('plot it',k)
        self.assertEqual(r['status'],'waiting_for_user')
        self.assertTrue(self.ask('Region',r['context'])['charts'])

    def test_single_group_total(self):
        spec=dict(operation='sum',group_by='Region',value_column='Revenue',
                  filters=[dict(column='Region',operator='eq',value='East')])
        with patch.object(app.llm_client,'build_analysis',return_value=(spec,None)):
            state=app.AgentState('sum','What was East revenue in total?')
            self.assertEqual(app.structured_analysis_tool(state,{},self.df).data['value'],45)
            state=app.AgentState('group','Revenue by Region in total for East')
            self.assertEqual(app.structured_analysis_tool(state,{},self.df).data['analysis_result']['answer'],{'East':45})

    def test_query_and_followup(self):
        r=self.ask('SQL: Sum Revenue by Region')
        r=self.ask('SQL: for 2025',r['context'])
        self.assertTrue(r['sql']['verified'])
        self.assertNotIn('2025',r['sql']['statement'])
        self.assertEqual(self.answer(r),{'East':35,'West':20})

    def test_sql_aggregates(self):
        for q,val in [('Sum Revenue',65),('Count rows',3),('Count Revenue',3),('Min Revenue',10),
                      ('Max Revenue',35),('Average Revenue where Region = "east"',22.5)]:
            with self.subTest(q=q):
                result=self.ask('SQL: '+q)
                self.assertEqual(self.answer(result),val)
                self.assertEqual(result['sql']['engine'],'sqlite')

    def test_sql_shape(self):
        spec=dict(operation='mean',value_column='Revenue',filters=[dict(column='Region',operator='eq',value="O'Brien")])
        statement,params=compile_query(spec,self.df.columns,server=True)
        self.assertIn('AVG(CAST([Revenue] AS float))',statement)
        self.assertIn('[dbo].[AnalyticsRecords]',statement)
        self.assertNotIn("O'Brien",statement)
        self.assertEqual(params,("O'Brien",))

    def test_reject_unknown(self):
        for change in [dict(operation='other'),dict(value_column='Missing'),dict(query='anything')]:
            with self.assertRaises(ValueError):
                compile_query({**dict(operation='sum',value_column='Revenue'),**change},self.df.columns)

    def test_disagreement(self):
        c=MagicMock()
        c.cursor.return_value.fetchmany.return_value=[(999,)]
        data=execute_analysis(dict(operation='sum',value_column='Revenue'),self.df)
        with self.assertRaises(ValueError): verified_sql(data,self.df,lambda:c)

    def test_no_context(self):
        self.assertEqual(self.ask('by Region')['status'],'waiting_for_user')

    def test_relative_year(self):
        k=self.ask('Sum Revenue where Year = 2025')['context']
        self.assertEqual(self.answer(self.ask('the previous year',k)),10)

    def test_group_count(self):
        self.assertEqual(self.answer(self.ask('Number of orders per Region')),{'East':2,'West':1})


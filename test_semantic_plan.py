import unittest
from unittest.mock import patch
import pandas as pd
import data_analysis_ollama as app
from semantic_plan import issue


class SemanticTests(unittest.TestCase):
    def test_singleton_group(self):
        from semantic_plan import normalize_group
        spec=dict(operation='count_rows',group_by=['City'])
        self.assertEqual(normalize_group(spec)['group_by'],'City')
        spec['group_by'].append('Year')
        self.assertEqual(issue('Count per City and Year',normalize_group(spec),self.df),'unsupported')

    def setUp(self):
        self.df=pd.DataFrame(dict(Price=[3,8,9],City=['A','B','A'],Year=[2024,2025,2025]))

    def test_wrong_operation_repaired_before_execution(self):
        plans=[({'operation':op,'value_column':'Price'},None) for op in ('sum','mean')]
        with patch.object(app.llm_client,'build_analysis',side_effect=plans) as client, patch.object(app,'execute_analysis',wraps=app.execute_analysis) as execute:
            state=app.run_agent('Give me the average Price please',self.df)
            self.assertEqual(client.call_count,2)
            self.assertEqual(execute.call_count,1)
            self.assertAlmostEqual(state.tool_results[-1]['data']['value'],20/3)

    def test_conflict_stops(self):
        with patch.object(app.llm_client,'build_analysis',return_value=({'operation':'count_rows'},None)) as client:
            state=app.run_agent('How many orders exceeded 7 in Price?',self.df)
            self.assertEqual(client.call_count,2)
            self.assertEqual(state.status,'failed')

    def test_group(self):
        self.assertTrue(issue('Total Price per City',dict(operation='sum',value_column='Price'),self.df))

    def test_year(self):
        self.assertTrue(issue('Total Price in 2024',dict(operation='sum',value_column='Price'),self.df))

    def test_missing_category(self):
        self.assertTrue(issue('Average Price where City is "A"',dict(operation='mean',value_column='Price'),self.df))

    def test_wrong_threshold_column(self):
        spec=dict(operation='count_rows',filters=[dict(column='Year',operator='gt',value=5)])
        self.assertTrue(issue('Count rows with Price above 5',spec,self.df))

    def test_invented_filter(self):
        spec=dict(operation='sum',value_column='Price',filters=[dict(column='Year',operator='eq',value=2026)])
        self.assertTrue(issue('Total Price',spec,self.df))

    def test_json_only_for_analysis(self):
        from test_fallback import response
        from llm_fallback import FallbackTransport
        with patch('llm_fallback.requests.post') as post:
            post.return_value=response(200,{'candidates':[{'content':{'parts':[{'text':'{}'}]}}]})
            transport=FallbackTransport('dummy','models/test',5)
            transport._call('Analytics JSON. Goal "Count rows"')
            self.assertEqual(post.call_args.kwargs['json']['generationConfig']['responseMimeType'],'application/json')
            transport._call('Plain report')
            self.assertNotIn('responseMimeType',post.call_args.kwargs['json']['generationConfig'])

    def test_column(self):
        self.assertTrue(issue('Average Price',dict(operation='mean',value_column='Year'),self.df))

    def test_threshold(self):
        spec=dict(operation='count_rows',filters=[dict(column='Price',operator='ge',value=7)])
        self.assertIsNone(issue('How many orders at least 7 in Price?',spec,self.df))
        self.assertTrue(issue('How many orders above 7 in Price?',spec,self.df))

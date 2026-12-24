"""Independent fixtures, failure cases and invariants for analytical routing.

These are regression tests, not an unseen model-accuracy benchmark.
"""
import json
import unittest
from unittest.mock import patch

import pandas as pd

import data_analysis_ollama as app
from insightbot_analysis import AnalysisSpec, Filter, execute_analysis, parse_analysis


class NoModel:
    def decide(self, *args, **kwargs):
        raise AssertionError('A supported calculation must not call the model.')

    build_python = decide
    build_analysis = decide
    report = decide


class StructuredAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            'NetAmount': [4., 8., 100., None, -2.],
            'OrderYear': [2024, 2024, 2025, 2025, 2024],
            'Region': ['West', 'East', 'West', 'East', 'West'],
        })
        self.model = patch.object(app, 'llm_client', NoModel())
        self.model.start()
        self.addCleanup(self.model.stop)
        self.addCleanup(app.TASK_STORE.clear)

    def run_question(self, question, df=None):
        state = app.run_agent(question, self.df if df is None else df)
        self.assertEqual(state.status, 'completed', state.final_answer)
        result = next(r for r in state.tool_results if r['tool_name'] == 'statistics_tool')
        self.assertTrue(result['success'])
        # Flask/trace serialization must contain strict finite JSON.
        json.dumps(app.serialize_response(state), allow_nan=False)
        return result['data'], state

    def test_scalar_aggregations_use_the_requested_measure(self):
        for metric, expected in [('average', 27.5), ('median', 6), ('sum', 110),
                                 ('minimum', -2), ('maximum', 100), ('count', 4)]:
            with self.subTest(metric=metric):
                data, _ = self.run_question(f'What is the {metric} NetAmount?')
                self.assertEqual(data['value'], expected)

    def test_numeric_year_groups_and_grouped_medians(self):
        data, _ = self.run_question('Show median NetAmount by OrderYear.')
        self.assertEqual(data['analysis_result']['answer'], {'2024': 4, '2025': 100})

    def test_grouped_sum_does_not_become_count_or_mean(self):
        data, _ = self.run_question('Show sum NetAmount by Region.')
        self.assertEqual(data['analysis_result']['answer'], {'West': 102, 'East': 8})

    def test_filtered_count_is_not_dataset_row_count(self):
        data, _ = self.run_question('How many records where NetAmount is greater than 8?')
        self.assertEqual(data['value'], 1)
        self.assertFalse(app.profile_answer_allowed('How many records where NetAmount > 8?'))

    def test_equality_filter_does_not_create_groups(self):
        data, _ = self.run_question('Calculate sum NetAmount for Region equal to West.')
        self.assertEqual(data['value'], 102)
        self.assertIsNone(data['analysis_spec']['group_by'])

    def test_conjunctive_filters(self):
        data, _ = self.run_question('Count records where OrderYear = 2024 and NetAmount >= 4.')
        self.assertEqual(data['value'], 2)
        self.assertEqual(len(data['analysis_spec']['filters']), 2)

    def test_grouping_with_filter_in_either_order(self):
        for query in ['Sum NetAmount by Region where OrderYear = 2024',
                      'Sum NetAmount where OrderYear = 2024 by Region']:
            data, _ = self.run_question(query)
            self.assertEqual(data['analysis_result']['answer'], {'West': 2, 'East': 8})

    def test_each_filter_operator_and_null_exclusion(self):
        for op, expected in [('>', 1), ('>=', 2), ('<', 2), ('<=', 3),
                             ('!=', 3), ('=', 1), ('is not', 3), ('at least', 2)]:
            with self.subTest(operator=op):
                data, _ = self.run_question(f'Count rows where NetAmount {op} 8')
                self.assertEqual(data['value'], expected)

    def test_spaced_schema_alias_and_quoted_text(self):
        df = self.df.copy()
        df.loc[0, 'Region'] = 'North and West'
        data, _ = self.run_question('Average Net Amount where Region equals "North and West"', df)
        self.assertEqual(data['value'], 4)
        data, _ = self.run_question('Sum Net Amount by Order Year', df)
        self.assertEqual(data['analysis_result']['answer'], {'2024': 10, '2025': 100})

    def test_quoted_identifier_retains_leading_zero(self):
        df = pd.DataFrame({'Code': ['001', '1'], 'Amount': [7, 99]})
        data, _ = self.run_question('Sum Amount where Code = "001"', df)
        self.assertEqual(data['value'], 7)

    def test_one_observation_with_missing_values(self):
        data, _ = self.run_question('Average Amount', pd.DataFrame({'Amount': [None, 7]}))
        self.assertEqual(data['value'], 7)

    def test_empty_or_all_null_measure_is_explicit_no_data(self):
        for df in [pd.DataFrame({'Amount': [None, None]}), pd.DataFrame({'Amount': []})]:
            data, state = self.run_question('Sum Amount', df)
            self.assertIsNone(data['value'])
            self.assertTrue(data['no_data'])
            self.assertIn('no matching numeric observations', state.final_answer)

    def test_no_matching_filter_returns_zero_count_but_no_mean(self):
        data, _ = self.run_question('Count rows where OrderYear = 1900')
        self.assertEqual(data['value'], 0)
        data, _ = self.run_question('Average NetAmount where OrderYear = 1900')
        self.assertIsNone(data['value'])

    def test_groups_are_not_implicitly_truncated(self):
        df = pd.DataFrame({'Bucket': [f'group_{i}' for i in range(40)], 'Amount': range(40)})
        data, _ = self.run_question('Sum Amount by Bucket', df)
        self.assertEqual(len(data['rows']), 40)
        self.assertEqual(sum(data['analysis_result']['answer'].values()), 780)

    def test_missing_group_is_preserved(self):
        df = pd.DataFrame({'Region': ['A', None], 'Amount': [4, 9]})
        data, _ = self.run_question('Sum Amount by Region', df)
        self.assertEqual(data['analysis_result']['answer'], {'A': 4, '(missing)': 9})

    def test_unsupported_or_partial_questions_do_not_route_to_statistics(self):
        for query in ['Average MissingColumn', 'Average NetAmount excluding refunds',
                      'Sum NetAmount and explain the trend', 'Count rows where NetAmount between 4 and 10',
                      'Count rows where OrderYear = 2024 or OrderYear = 2025',
                      'Count rows where Region equals West and unknown filter',
                      'How many records in 2024?', 'Average NetAmount by MissingGroup',
                      'Average NetAmount\nAlso exclude negative values',
                      'Top 3 regions by revenue', 'What is the minimum wage?']:
            with self.subTest(query=query):
                self.assertIsNone(app.infer_action(query, self.df))
                self.assertFalse(app.profile_answer_allowed(query))

    def test_ambiguous_schema_aliases_are_not_guessed(self):
        df = pd.DataFrame({'OrderYear': [2024], 'Order_Year': [2025]})
        self.assertIsNone(parse_analysis('Average Order Year', df))

    def test_model_supplied_spec_is_validated_before_execution(self):
        state = app.AgentState('test', 'test')
        for spec in [
            {'operation': 'sum', 'value_column': 'Missing'},
            {'operation': 'sum', 'value_column': 'NetAmount', 'filters': [{'column': 'Region', 'operator': 'execute', 'value': 'West'}]},
            {'operation': 'sum', 'value_column': 'NetAmount', 'filters': [{'column': 'Region', 'operator': 'gt', 'value': 'West'}]},
            {'operation': 'unknown', 'value_column': 'NetAmount'},
            {'operation': 'sum', 'value_column': 'NetAmount', 'comparison': ['OrderYear', 2024, 2025]},
        ]:
            with self.subTest(spec=spec):
                result = app.statistics_tool(state, {'analysis_spec': spec}, self.df)
                self.assertFalse(result.success)

    def test_bad_numeric_data_returns_structured_failure(self):
        state = app.AgentState('test', 'Sum Amount')
        for values in [[2, 'not a number'], [2, float('inf')], [True, False]]:
            result = app.statistics_tool(state, {'operation': 'sum', 'value_column': 'Amount'}, pd.DataFrame({'Amount': values}))
            self.assertFalse(result.success)

    def test_explicit_chart_type_is_honored(self):
        data, state = self.run_question('Create a pie chart of record count by Region.')
        chart = next(r for r in state.tool_results if r['tool_name'] == 'visualization_tool')
        self.assertEqual(chart['data']['chart_type'], 'pie')
        self.assertTrue(chart['charts'])

    def test_failed_chart_is_not_a_completed_answer(self):
        state = app.AgentState('test', 'Create a chart of record count by Region')
        state.tool_results = [{'tool_name': 'statistics_tool', 'success': True},
                              {'tool_name': 'visualization_tool', 'success': False}]
        self.assertFalse(app.has_reliable_answer(state))

    def test_schema_inspection_skips_unneeded_descriptive_scan(self):
        _, state = self.run_question('Sum NetAmount')
        self.assertFalse(state.tool_results[0]['data']['statistics_computed'])
        self.assertIsNone(state.tool_results[0]['data']['missing_values'])

    def test_row_permutation_and_duplication_invariants(self):
        spec = parse_analysis('Sum NetAmount by Region where OrderYear = 2024', self.df)
        original = execute_analysis(spec, self.df)['analysis_result']['answer']
        shuffled = execute_analysis(spec, self.df.sample(frac=1, random_state=17))['analysis_result']['answer']
        doubled = execute_analysis(spec, pd.concat([self.df, self.df]))['analysis_result']['answer']
        self.assertEqual(original, shuffled)
        self.assertEqual(doubled, {key: value * 2 for key, value in original.items()})

    def test_spread_and_ordered_difference(self):
        data, _ = self.run_question('Calculate the difference between maximum and minimum NetAmount.')
        self.assertEqual(data['value'], 102)
        data, _ = self.run_question('Calculate the sum of NetAmount for 2025 minus the sum for 2024 using OrderYear.')
        self.assertEqual(data['value'], 90)

    def test_group_column_and_metric_name_can_coexist(self):
        data = execute_analysis(AnalysisSpec('sum', 'Amount', 'sum'), pd.DataFrame({'sum': ['A', 'A'], 'Amount': [2, 4]}))
        self.assertEqual(data['rows'], [{'sum': 'A', '__metric__': 6}])

    def test_legacy_grouped_tool_interface_and_explicit_limit(self):
        result = app.statistics_tool(app.AgentState('test', 'test'),
            {'operation': 'groupby_sum', 'value_column': 'NetAmount', 'group_by': 'Region', 'sort': 'desc', 'limit': 1}, self.df)
        self.assertTrue(result.success)
        self.assertEqual(result.data['analysis_result']['answer'], {'West': 102})
        self.assertTrue(result.data['truncated'])

    def test_integer_sums_and_spread_do_not_overflow_int64(self):
        df = pd.DataFrame({'Amount': [2**62, 2**62]})
        data, _ = self.run_question('Sum Amount', df)
        self.assertEqual(data['value'], 2**63)
        self.assertIsInstance(data['value'], int)
        df = pd.DataFrame({'Amount': [-(2**62), 2**62]})
        data, _ = self.run_question('Difference between maximum and minimum Amount', df)
        self.assertEqual(data['value'], 2**63)

    def test_empty_filtered_groups_are_explicit_no_data(self):
        data, state = self.run_question('Sum NetAmount by Region where OrderYear = 1900')
        self.assertEqual(data['rows'], [])
        self.assertEqual(data['analysis_result']['answer'], {})
        self.assertTrue(data['no_data'])
        self.assertIn('no matching numeric observations', state.final_answer)

    def test_provider_failure_is_not_retried_by_the_outer_agent(self):
        class UnavailableModel:
            calls = 0

            def decide(self, *args, **kwargs):
                return None

            def build_analysis(self, *args, **kwargs):
                self.calls += 1
                return None, 'Provider unavailable.'

        model = UnavailableModel()
        with patch.object(app, 'llm_client', model):
            state = app.run_agent('Analyze why revenue decreased.', self.df)
        self.assertEqual(state.status, 'failed')
        self.assertEqual(model.calls, 1)
        self.assertEqual(sum(r['tool_name'] == 'structured_analysis_tool' for r in state.tool_results), 1)

    def test_code_instead_of_model_plan_is_rejected_without_retry(self):
        class InvalidCodeModel:
            calls = 0

            def decide(self, *args, **kwargs):
                return None

            def build_analysis(self, *args, **kwargs):
                self.calls += 1
                return 'analysis_result = {', None

        model = InvalidCodeModel()
        with patch.object(app, 'llm_client', model):
            state = app.run_agent('Analyze why revenue decreased.', self.df)
        self.assertEqual(state.status, 'failed')
        self.assertEqual(model.calls, 1)

    def test_filtered_calculation_and_trace_through_the_api(self):
        with patch.object(app, 'ensure_data_loaded', return_value=(self.df, None)):
            client = app.app.test_client()
            auth = patch.dict('os.environ', {'INSIGHTBOT_AUTH_TOKENS': json.dumps({'test': {'token': 't' * 48, 'role': 'analyst'}})})
            auth.start()
            self.addCleanup(auth.stop)
            client.environ_base['HTTP_AUTHORIZATION'] = 'Bearer ' + 't' * 48
            response = client.post('/analyze', json={'question': 'Median NetAmount where OrderYear = 2024'})
            self.assertEqual(response.status_code, 200)
            payload = response.get_json()
            self.assertTrue(payload['success'])
            self.assertIn('4.0', payload['answer'])
            trace = client.get(payload['trace_url']).get_json()
            plan = trace['tool_results'][1]['data']['analysis_spec']
            self.assertEqual(plan['operation'], 'median')
            self.assertEqual(plan['filters'], [{'column': 'OrderYear', 'operator': 'eq', 'value': 2024}])
            self.assertEqual(client.get(payload['task_url']).status_code, 200)


if __name__ == '__main__':
    unittest.main()

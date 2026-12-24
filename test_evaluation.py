"""Validate benchmark oracles and scoring; these are not model evaluations."""
import unittest

import evaluate_insightbot as evaluation
import pandas as pd


class BenchmarkValidationTests(unittest.TestCase):
    def test_manifest_has_unique_cases_and_expected_coverage(self):
        datasets, cases = evaluation.build_cases()
        self.assertEqual(len(cases), 50)
        self.assertEqual(len({case['id'] for case in cases}), 50)
        for domain in ('admissions', 'sales', 'inventory'):
            self.assertEqual(sum(case['dataset'] == domain for case in cases), 16)
        self.assertEqual(len(datasets['admissions']), 12)

    def test_oracles_include_values_that_distinguish_known_failure_modes(self):
        _, cases = evaluation.build_cases()
        gold = {case['id']: case['expected'] for case in cases}
        self.assertEqual(gold['admissions_group_median']['Alpha'], 20)
        self.assertEqual(gold['admissions_group_mean']['Alpha'], 40)
        self.assertEqual(gold['admissions_filtered_count'], 4)
        self.assertEqual(gold['admissions_filtered_mean'], 54.75)
        self.assertEqual(gold['admissions_change'], 126)
        self.assertEqual(gold['missing_mean'], 20)

    def test_numeric_tolerance_accepts_serialized_numbers(self):
        self.assertTrue(evaluation.equivalent('30.7500', 30.75))
        self.assertFalse(evaluation.equivalent('30.8', 30.75))
        for invalid in [None, True, 'NaN', 'Infinity', 'the answer is 30.75']:
            self.assertFalse(evaluation.equivalent(invalid, 30.75))

    def test_group_scoring_rejects_missing_extra_and_incorrect_groups(self):
        expected = {'Alpha': 20, 'Beta': 18}
        self.assertTrue(evaluation.equivalent({'Beta': '18', 'Alpha': 20}, expected))
        self.assertFalse(evaluation.equivalent({'Alpha': 20}, expected))
        self.assertFalse(evaluation.equivalent({'Alpha': 40, 'Beta': 18}, expected))
        self.assertFalse(evaluation.equivalent({'Alpha': 20, 'Beta': 18, 'Delta': 0}, expected))

    def test_extraction_scores_result_not_unrelated_text(self):
        case = {'shape': 'groups', 'group': 'Department'}
        rows = [{'Department': 'Alpha', 'mean': '40'}, {'Department': 'Beta', 'mean': '18'}]
        self.assertEqual(evaluation.extract_value({'rows': rows}, case), {'Alpha': '40', 'Beta': '18'})
        self.assertEqual(evaluation.extract_value({'analysis_result': {'answer': 7}}, case), 7)
        self.assertIsNone(evaluation.extract_value({'summary': 'answer=7'}, case))

    def test_trace_compaction_removes_image_payloads(self):
        trace = {'charts': ['base64'], 'nested': {'images': ['base64'], 'value': 3}}
        self.assertEqual(evaluation.compact(trace), {'nested': {'value': 3}})

    def test_service_errors_are_detected_inside_agent_and_baseline_traces(self):
        self.assertTrue(evaluation.service_errors({'errors': [{'error': 'Gemini HTTP 429: RESOURCE_EXHAUSTED'}]}))
        self.assertFalse(evaluation.service_errors({'error': 'Column not found'}))


class DisabledPythonBoundaryTests(unittest.TestCase):
    """Legacy callers cannot reactivate model code execution or retries."""
    def setUp(self):
        self.original = evaluation.app.llm_client
        self.df = pd.DataFrame({'Amount': [10, 20, 90]})

    def tearDown(self):
        evaluation.app.llm_client = self.original

    def run_fault(self, faulty_code, always_fail=False):
        class ScriptedClient:
            def __init__(self):
                self.errors = []
                self.calls = 0

            def build_python(self, question, summary, observations, guidance='', prev_error=None):
                self.calls += 1
                self.errors.append(prev_error)
                if self.calls == 1 or always_fail:
                    return faulty_code, None
                return "analysis_result = {'answer': float(df['Amount'].sum())}", None

        client = ScriptedClient()
        evaluation.app.llm_client = client
        state = evaluation.app.AgentState(task_id='controlled-recovery', user_goal='Sum Amount')
        return evaluation.app.python_analysis_tool(state, {}, self.df), client

    def test_missing_column_code_is_never_executed_or_sent_for_repair(self):
        result, client = self.run_fault("analysis_result = {'answer': df['MissingColumn'].sum()}")
        self.assertFalse(result.success)
        self.assertEqual(client.calls, 0)
        self.assertIn('disabled by security policy', result.error)

    def test_invalid_syntax_cannot_trigger_model_repair_or_execution(self):
        result, client = self.run_fault('analysis_result = {')
        self.assertFalse(result.success)
        self.assertEqual(client.calls, 0)
        self.assertIn('disabled by security policy', result.error)

    def test_legacy_python_tool_has_no_retry_path(self):
        result, client = self.run_fault('analysis_result = {', always_fail=True)
        self.assertFalse(result.success)
        self.assertEqual(client.calls, 0)


if __name__ == '__main__':
    unittest.main()

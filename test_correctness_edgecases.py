"""Independent arithmetic oracles and adversarial structured-plan regressions."""
from decimal import Decimal
import json
import math
import random
import statistics
import unittest
from unittest.mock import patch

import pandas as pd

import data_analysis_ollama as app
from insightbot_analysis import AnalysisSpec, Filter, execute_analysis, parse_analysis


class CorrectnessEdgeTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(app.TASK_STORE.clear)

    def test_mean_survives_catastrophic_cancellation(self):
        values=[1e16,1.,-1e16]
        actual=execute_analysis(AnalysisSpec('mean','Amount'),pd.DataFrame({'Amount':values}))['value']
        self.assertEqual(actual,float(sum(map(Decimal,map(str,values)))/Decimal(len(values))))

    def test_mean_of_large_finite_values_does_not_overflow(self):
        result=execute_analysis(AnalysisSpec('mean','Amount'),pd.DataFrame({'Amount':[1e308,1e308]}))
        self.assertEqual(result['value'],1e308)

    def test_exact_integer_strings_with_missing_values_keep_precision(self):
        values=pd.Series(['9007199254740993',None,'7'],dtype=object)
        result=execute_analysis(AnalysisSpec('sum','Amount'),pd.DataFrame({'Amount':values}))
        self.assertEqual(result['value'],9007199254741000)
        self.assertIsInstance(result['value'],int)

    def test_nullable_large_integers_have_exact_sum_and_median(self):
        values=pd.Series([2**62,None,2**62+2],dtype='Int64')
        df=pd.DataFrame({'Amount':values})
        self.assertEqual(execute_analysis(AnalysisSpec('sum','Amount'),df)['value'],2**63+2)
        self.assertEqual(execute_analysis(AnalysisSpec('median','Amount'),df)['value'],2**62+1)

    def test_mixed_boolean_measure_is_rejected(self):
        with self.assertRaises(ValueError):
            execute_analysis(AnalysisSpec('sum','Amount'),pd.DataFrame({'Amount':pd.Series([True,2],dtype=object)}))

    def test_string_numeric_filters_compare_exact_large_integers(self):
        df=pd.DataFrame({'Code':pd.Series(['9007199254740993',None,'9007199254740992'],dtype=object)})
        result=execute_analysis(AnalysisSpec('count_rows',filters=(Filter('Code','eq',9007199254740993),)),df)
        self.assertEqual(result['value'],1)

    def test_reserved_parser_tokens_are_not_user_column_aliases(self):
        df=pd.DataFrame({'Amount':[10,20]})
        self.assertIsNone(parse_analysis('Sum __c0__',df))

    def test_unquoted_null_is_not_silently_treated_as_text(self):
        df=pd.DataFrame({'Region':['null',None]})
        self.assertIsNone(parse_analysis('Count rows where Region is null',df))
        spec=parse_analysis('Count rows where Region equals "null"',df)
        self.assertEqual(execute_analysis(spec,df)['value'],1)

    def test_nonfinite_profile_is_strict_json(self):
        df=pd.DataFrame({'Amount':[1.,float('inf'),float('-inf')]})
        result=app.dataset_profile_tool(app.AgentState('profile','inspect'),{},df)
        json.dumps(app.snapshot_result(result),allow_nan=False)

    def test_nonstring_or_duplicate_schema_is_explicit_failure(self):
        for df in [pd.DataFrame([[1]],columns=[7]),pd.DataFrame([[1,2]],columns=['Amount','Amount'])]:
            with self.subTest(columns=list(df.columns)), self.assertRaises(ValueError):
                execute_analysis({'operation':'count_rows'},df)

    def test_filter_requires_actual_scalar_types(self):
        for invalid in [object(),('West',),[],{},True,None,float('nan')]:
            with self.subTest(value=repr(invalid)),self.assertRaises((ValueError,TypeError)):
                execute_analysis(AnalysisSpec('count_rows',filters=(Filter('Region','eq',invalid),)),pd.DataFrame({'Region':['West']}))

    def test_unsupported_or_ambiguous_questions_never_claim_success(self):
        df=pd.DataFrame({'Amount':[1,3],'Region':['West','East']})
        for question in ['Which one is best?', 'Average Amount excluding refunds', 'Average Amount or median Amount',
                         'How many records in 2024?', 'Why did Amount decrease?', 'Sum Amount and email the result']:
            with self.subTest(question=question),patch.object(app.llm_client,'decide',return_value=None),patch.object(app.llm_client,'build_analysis',return_value=(None,'Clarification required.')):
                self.assertNotEqual(app.run_agent(question,df).status,'completed')

    def test_malformed_model_plans_return_structured_failure(self):
        df=pd.DataFrame({'Amount':[1,2]})
        bad=[None,[],3,'code',{'operation':[]},{'operation':'sum','value_column':['Amount']},
             {'operation':'sum','value_column':'Amount','filters':None},
             {'operation':'sum','value_column':'Amount','filters':[None]},
             {'operation':'count_rows','group_by':{}}, {'operation':'count_rows','chart_type':[]},
             {'operation':'sum_difference','value_column':'Amount','comparison':5}]
        for spec in bad:
            with self.subTest(spec=spec):
                result=app.statistics_tool(app.AgentState('malformed','test'),{'analysis_spec':spec},df)
                self.assertFalse(result.success)

    def test_model_json_rejects_duplicate_keys_nonfinite_and_oversized_text(self):
        client=app.GeminiClient(None,'models/test',1)
        for text in ['{"analysis_spec":{"operation":"sum","operation":"count_rows"}}',
                     '{"analysis_spec":{"operation":"count_rows","filters":[{"column":"Amount","operator":"eq","value":1e999}]}}',
                     '{"analysis_spec":{"operation":"count_rows","filters":[{"column":"Amount","operator":"eq","value":NaN}]}}',
                     '{"analysis_spec":'+('['*2000)+(']'*2000)+'}', 'x'*100000]:
            with self.subTest(length=len(text)),patch.object(client,'_call',return_value=(text,None)):
                _,error=client.build_analysis('Count rows','schema')
                self.assertIsNotNone(error)

    def test_randomized_operations_match_standard_library_oracles(self):
        rng=random.Random(20261026)
        for index in range(100):
            values=[rng.randint(-100000,100000) for _ in range(rng.randint(1,80))]
            df=pd.DataFrame({'Amount':pd.Series(values+[None],dtype='Int64')})
            oracles={'sum':sum(values),'mean':statistics.mean(values),'median':statistics.median(values),
                     'min':min(values),'max':max(values),'count':len(values),'spread':max(values)-min(values)}
            for operation,expected in oracles.items():
                with self.subTest(index=index,operation=operation):
                    actual=execute_analysis(AnalysisSpec(operation,'Amount'),df)['value']
                    self.assertTrue(math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-12))

    def test_filters_and_groups_match_pure_python_oracle(self):
        rng=random.Random(27)
        rows=[{'Amount':rng.randint(-20,20),'Region':rng.choice(['A','B','C']), 'Year':rng.choice([2024,2025])} for _ in range(300)]
        expected={group:sum(row['Amount'] for row in rows if row['Region']==group and row['Year']==2025) for group in ['A','B','C']}
        actual=execute_analysis(AnalysisSpec('sum','Amount','Region',(Filter('Year','eq',2025),)),pd.DataFrame(rows))
        self.assertEqual(actual['analysis_result']['answer'],expected)

    def test_unsigned_integer_sum_does_not_wrap(self):
        df=pd.DataFrame({'Amount':pd.Series([2**63,2**63+1],dtype='uint64')})
        self.assertEqual(execute_analysis(AnalysisSpec('sum','Amount'),df)['value'],2**64+1)


if __name__=='__main__': unittest.main()

"""Conservative, schema-bound analytical plans. No model calls or generated code.

The parser must consume the entire request. Unsupported wording returns None,
so filters or additional questions cannot silently become an unfiltered answer.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from numbers import Integral, Real
import re
import statistics
from typing import Any

import pandas as pd
import numpy as np
from runtime_limits import MAX_RESULT_GROUPS, ResourceLimitError


@dataclass(frozen=True)
class Filter:
    column: str
    operator: str
    value: Any


@dataclass(frozen=True)
class AnalysisSpec:
    operation: str
    value_column: str | None = None
    group_by: str | None = None
    filters: tuple[Filter, ...] = ()
    comparison: tuple[str, Any, Any] | None = None
    chart_type: str | None = None

    def arguments(self):
        return {'analysis_spec': asdict(self)}


METRICS = {
    'average': 'mean', 'mean': 'mean', 'median': 'median',
    'sum': 'sum', 'total': 'sum', 'minimum': 'min', 'min': 'min',
    'maximum': 'max', 'max': 'max', 'count': 'count',
}
NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)'
COLUMN = r'__c\d+__'
OPERATORS = {
    'equal to': 'eq', 'equals': 'eq', 'is': 'eq', '=': 'eq', '==': 'eq',
    'not equal to': 'ne', 'is not': 'ne', '!=': 'ne', '<>': 'ne',
    'greater than': 'gt', 'more than': 'gt', '>': 'gt',
    'at least': 'ge', 'greater than or equal to': 'ge', '>=': 'ge',
    'less than': 'lt', 'below': 'lt', '<': 'lt',
    'at most': 'le', 'less than or equal to': 'le', '<=': 'le',
    'is greater than': 'gt', 'is less than': 'lt',
    'is greater than or equal to': 'ge', 'is less than or equal to': 'le',
}


def _column_pattern(name):
    words = re.sub(r'([a-z0-9])([A-Z])', r'\1 \2', name)
    parts = re.findall(r'[A-Za-z0-9]+', words)
    return r'[\s_]*'.join(map(re.escape, parts)) if parts else re.escape(name)


def parse_analysis(question, df):
    """Parse the supported subset only; never infer a missing/ambiguous column."""
    if not isinstance(question, str) or not df.columns.is_unique:
        return None
    if any(not isinstance(c, str) for c in df.columns):
        return None
    if re.search(r'__(?:c\d+|literal\d+)__',question,re.I):
        return None
    text = question.strip().rstrip('?.').strip()
    # Protect quoted filter values from column substitution and keyword parsing.
    literals = {}
    def protect(match):
        key = f'__literal{len(literals)}__'
        literals[key] = match.group(0)[1:-1]
        return key
    text = re.sub(r"'[^']*'|\"[^\"]*\"", protect, text)
    # Ambiguous aliases (e.g. OrderYear and Order_Year) must not pick a column.
    aliases = [re.sub(r'[^a-z0-9]', '', c.lower()) for c in df.columns]
    if len(set(aliases)) != len(aliases):
        return None
    columns = {f'__c{i}__': c for i, c in enumerate(df.columns)}
    for key, name in sorted(columns.items(), key=lambda item: -len(item[1])):
        pattern = r'(?<![\w])`?(?:' + _column_pattern(name) + r')`?(?![\w])'
        text = re.sub(pattern, key, text, flags=re.I)
    text = ' '.join(text.lower().split())
    text = re.sub(r'^please\s+', '', text)
    text = re.sub(r"^(?:what is|what's|calculate|compute|show|give me|find|tell me|display)\s+", '', text)
    chart_type = None
    chart = re.match(r'^(?:create\s+)?(?:a\s+)?(?:(bar|line|pie)\s+)?(?:chart|plot|graph)\s+(?:of|showing)\s+', text)
    if chart:
        chart_type = chart.group(1) or 'bar'
        text = text[chart.end():]
    text = re.sub(r'^the\s+', '', text)

    def value(raw):
        raw = raw.strip()
        if raw in literals:
            return literals[raw]
        if raw in {'null','none','nan','inf','infinity','true','false'}:
            raise ValueError('Missing/boolean values require explicit supported semantics or quotes.')
        if re.fullmatch(NUMBER, raw):
            return float(raw) if '.' in raw else int(raw)
        if re.fullmatch(r'[a-z][a-z0-9_-]*', raw):
            return raw
        raise ValueError('Unrecognized filter value')

    # Ordered subtraction is explicit, rather than guessing which year is first.
    difference = re.fullmatch(
        rf'(?:the )?sum of ({COLUMN}) for ({NUMBER}) minus (?:the )?sum for ({NUMBER}) using ({COLUMN})', text)
    if difference:
        col, left, right, comparison_col = difference.groups()
        return AnalysisSpec('sum_difference', columns[col],
                            comparison=(columns[comparison_col], value(left), value(right)))

    spread = re.fullmatch(rf'(?:the )?difference between (?:the )?maximum and (?:the )?minimum (?:of )?({COLUMN})', text)
    if spread:
        return AnalysisSpec('spread', columns[spread.group(1)])

    # Remove an explicit grouping clause; numeric keys (years, codes) are valid.
    group_by = None
    grouping = re.search(rf'\bby\s+({COLUMN})(?=\s|$)', text)
    if grouping:
        group_by = columns[grouping.group(1)]
        text = (text[:grouping.start()] + ' ' + text[grouping.end():]).strip()

    filters = []
    condition = re.search(r'\s+(?:where|for|with)\s+', text)
    if condition:
        body, conditions = text[:condition.start()], text[condition.end():]
        parts = re.split(rf'\s+and\s+(?={COLUMN}\b)', conditions)
        operator_pattern = '|'.join(re.escape(op) for op in sorted(OPERATORS, key=len, reverse=True))
        try:
            for part in parts:
                match = re.fullmatch(rf'({COLUMN})\s*({operator_pattern})\s*(.+)', part)
                if not match:
                    return None
                col, op, raw = match.groups()
                filters.append(Filter(columns[col], OPERATORS[op], value(raw)))
        except ValueError:
            return None
        text = body

    text = ' '.join(text.split())
    row_words = r'(?:records?|rows?|students?|orders?|items?|entries)'
    count = re.fullmatch(rf'(?:how many {row_words}(?: are there)?|(?:{row_words} )?count(?: (?:of )?{row_words})?|number of {row_words}|dataset size|row count)', text)
    if count or (chart_type and re.fullmatch(row_words, text)):
        return AnalysisSpec('count_rows', group_by=group_by, filters=tuple(filters), chart_type=chart_type)
    metric = re.fullmatch(rf'({"|".join(METRICS)})(?: of)?\s+({COLUMN})(?: of {row_words})?', text)
    if metric:
        return AnalysisSpec(METRICS[metric.group(1)], columns[metric.group(2)],
                            group_by, tuple(filters), chart_type=chart_type)
    return None


def _numeric(series):
    # Mixed numeric/text columns are ambiguous, not silently partially numeric.
    if pd.api.types.is_bool_dtype(series.dtype) or pd.api.types.is_datetime64_any_dtype(series.dtype):
        raise ValueError('A numeric measure is required; boolean/date fields are not measures.')
    if pd.api.types.is_integer_dtype(series.dtype):
        return series
    if pd.api.types.is_float_dtype(series.dtype):
        if not np.isfinite(series.dropna().to_numpy(dtype=float)).all():
            raise ValueError('The measure contains nonfinite values.')
        return series
    present=series.dropna()
    if any(isinstance(v,(bool,np.bool_)) for v in present):
        raise ValueError('Boolean values are not numeric measures.')
    # Avoid to_numeric's float intermediate for integer strings + missing data.
    if all(isinstance(v,Integral) or (isinstance(v,str) and re.fullmatch(r'[+-]?\d+',v.strip())) for v in present):
        return pd.Series([None if pd.isna(v) else int(v) for v in series],index=series.index,dtype=object)
    converted = pd.to_numeric(series, errors='coerce')
    if (series.notna() & converted.isna()).any():
        raise ValueError('The measure contains nonnumeric values.')
    if not np.isfinite(converted.dropna().to_numpy(dtype=float)).all():
        raise ValueError('The measure contains nonfinite values.')
    return converted


def _filter(df, item):
    if item.column not in df.columns:
        raise ValueError(f'Column {item.column} does not exist.')
    series = df[item.column]
    if item.operator not in {'eq', 'ne', 'gt', 'ge', 'lt', 'le'}:
        raise ValueError('Unsupported filter operator.')
    expected = item.value
    if not isinstance(expected,(str,Real)) or isinstance(expected,(bool,np.bool_)):
        raise ValueError('A scalar string or number is required for a filter.')
    # Preserve lexical IDs such as "001"; explicitly quoted values stay strings.
    if isinstance(expected, Real):
        if not math.isfinite(expected):
            raise ValueError('A finite filter value is required.')
        series = _numeric(series)
    else:
        if item.operator not in {'eq', 'ne'}:
            raise ValueError('Ordered filters require a numeric value.')
        series = series.astype('string').str.casefold()
        expected = str(expected).casefold()
    mask = getattr(series, '__' + item.operator + '__')(expected)
    return df[mask.fillna(False) & df[item.column].notna()]


def execute_analysis(spec, df):
    """Validate even model-supplied plans and compute JSON-safe scalar/group data."""
    if not isinstance(spec, AnalysisSpec):
        spec = dict(spec)
        spec['filters'] = tuple(Filter(**f) for f in spec.get('filters', ()))
        spec = AnalysisSpec(**spec)
    if len(spec.filters)>32:
        raise ResourceLimitError('Analysis exceeds the 32-filter limit.')
    if not df.columns.is_unique:
        raise ValueError('Duplicate column names are ambiguous.')
    if any(not isinstance(c,str) for c in df.columns):
        raise ValueError('Column names must be strings.')
    valid = {'mean', 'median', 'sum', 'min', 'max', 'count', 'count_rows', 'spread', 'sum_difference'}
    if spec.operation not in valid:
        raise ValueError('Unsupported statistics operation: ' + str(spec.operation))
    for col in [spec.value_column, spec.group_by]:
        if col is not None and col not in df.columns:
            raise ValueError(f'Column {col} does not exist.')
    if spec.operation != 'count_rows' and spec.value_column is None:
        raise ValueError('A value column is required.')
    if spec.operation == 'count_rows' and spec.value_column is not None:
        raise ValueError('Row counts cannot specify a value column.')
    if spec.chart_type is not None and spec.chart_type not in {'bar', 'line', 'pie'}:
        raise ValueError('Unsupported chart type.')
    if spec.chart_type and spec.group_by is None:
        raise ValueError('A chart requires grouped rows.')
    data = df
    for item in spec.filters:
        data = _filter(data, item)
    if spec.comparison is not None and spec.operation != 'sum_difference':
        raise ValueError('Comparison is only supported for sum differences.')
    if spec.operation in {'spread', 'sum_difference'} and spec.group_by is not None:
        raise ValueError('Grouped differences are unsupported.')

    labels = {'mean': 'Average', 'median': 'Median', 'sum': 'Sum', 'min': 'Minimum',
              'max': 'Maximum', 'count': 'Nonmissing count', 'count_rows': 'Row count',
              'spread': 'Maximum minus minimum', 'sum_difference': 'Difference of sums'}
    label = labels[spec.operation] + (f' of {spec.value_column}' if spec.value_column else '')

    def reduce(frame):
        if spec.operation == 'count_rows':
            return int(len(frame))
        if spec.operation == 'count':
            return int(frame[spec.value_column].notna().sum())
        series = _numeric(frame[spec.value_column]).dropna()
        if series.empty:
            # No numeric observations is not a measured zero, including sum.
            return None
        if spec.operation == 'spread':
            # Convert numpy integers before arithmetic to avoid int64 overflow.
            high, low = series.max(), series.min()
            return high.item() - low.item() if hasattr(high, 'item') else high - low
        if spec.operation in {'sum','mean','median'}:
            values = series.tolist()
            integers=pd.api.types.is_integer_dtype(series.dtype) or all(isinstance(v,Integral) for v in values)
            if spec.operation=='sum':
                result=sum(values) if integers else math.fsum(values)
            elif spec.operation=='mean':
                result=statistics.mean(values)
            else:
                ordered=sorted(values); middle=len(ordered)//2
                if len(ordered)%2: result=ordered[middle]
                else:
                    pair=ordered[middle-1]+ordered[middle]
                    result=pair//2 if integers and pair%2==0 else statistics.mean(ordered[middle-1:middle+1])
        elif spec.operation in {'min', 'max'}:
            result = getattr(series, spec.operation)()
            result = result.item() if hasattr(result, 'item') else result
        else:
            result = float(getattr(series, spec.operation)())
        if not math.isfinite(result):
            raise ValueError('The computation produced a nonfinite result.')
        return result

    if spec.operation == 'sum_difference':
        if spec.comparison is None or len(spec.comparison) != 3:
            raise ValueError('A comparison column and two values are required.')
        col, left, right = spec.comparison
        sides = [_filter(data, Filter(col, 'eq', val)) for val in (left, right)]
        if any(side.empty for side in sides):
            answer = None
        else:
            sums = []
            for side in sides:
                series = _numeric(side[spec.value_column]).dropna()
                values=series.tolist()
                sums.append((sum(values) if all(isinstance(v,Integral) for v in values) else math.fsum(values)) if values else None)
            answer = sums[0] - sums[1] if all(v is not None for v in sums) else None
    elif spec.group_by is not None:
        # Iterate every group; no implicit top-25 truncation or rounded arithmetic.
        rows, answer = [], {}
        metric_column = spec.operation if spec.operation != spec.group_by else '__metric__'
        if data[spec.group_by].nunique(dropna=False)>MAX_RESULT_GROUPS:
            raise ResourceLimitError('Grouped result exceeds the configured group limit; add filters.')
        for key, group in data.groupby(spec.group_by, dropna=False, sort=True, observed=True):
            key = None if pd.isna(key) else key.item() if hasattr(key, 'item') else key
            result = reduce(group)
            if result is not None and not math.isfinite(float(result)):
                raise ValueError('The computation produced a nonfinite result.')
            answer_key = '(missing)' if key is None else str(key)
            if len(answer_key)>512:
                raise ResourceLimitError('Group label exceeds the 512-character limit.')
            if answer_key in answer:
                raise ValueError('Group labels collide after serialization.')
            answer[answer_key] = result
            rows.append({spec.group_by: key, metric_column: result})
        return {'metric': f'{label} by {spec.group_by}', 'rows': rows,
                'analysis_result': {'answer': answer}, 'group_by': spec.group_by,
                'value_column': spec.value_column, 'analysis_spec': asdict(spec),
                'row_count_after_filters': len(data), 'metric_column': metric_column,
                'no_data': not rows}
    else:
        answer = reduce(data)
    if answer is not None and not math.isfinite(float(answer)):
        raise ValueError('The computation produced a nonfinite result.')
    return {'metric': label, 'value': answer, 'analysis_result': {'answer': answer},
            'value_column': spec.value_column, 'analysis_spec': asdict(spec),
            'row_count_after_filters': len(data),
            'no_data': answer is None}

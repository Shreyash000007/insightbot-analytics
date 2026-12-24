"""Conservative checks on explicit intent, independent of the planner."""
import re
from decimal import Decimal
from insightbot_analysis import AnalysisSpec, Filter, NUMBER


def normalize_group(spec):
    """Only a singleton field list is equivalent to a scalar group key."""
    if isinstance(spec, dict) and isinstance(spec.get('group_by'), list):
        keys = spec['group_by']
        if len(keys) == 1 and isinstance(keys[0], str):
            return dict(spec, group_by=keys[0])
    return spec

OPS = {
    'mean': r'average|mean|averaged|split evenly',
    'median': r'median',
    'sum': r'total|sum|combined value|add up',
    'min': r'minimum|smallest|lowest|min',
    'max': r'maximum|largest|highest|max',
    'count_rows': r'how many|number of|count of rows',
}
REL = {'ge':r'at least|>=', 'le':r'at most|<=',
       'gt':r'above|over|greater than|more than|exceed(?:ed|s|ing)?|>(?!=)',
       'lt':r'below|under|less than|<(?!=)'}


def issue(question, spec, df):
    """Return only fixed feedback strings. Never echo model content to repair."""
    if not isinstance(spec, dict):
        return 'invalid'
    try:
        plan = AnalysisSpec(**spec)
        filters = [Filter(**item) for item in plan.filters]
    except (TypeError, ValueError):
        return 'invalid'
    if len(filters)>32 or any(not isinstance(f.operator,str) or
            f.operator not in ('eq','ne','lt','gt','le','ge') for f in filters):
        return 'invalid'
    if isinstance(plan.group_by,list):
        return 'unsupported'
    cols = list(df.columns)
    if any(not isinstance(c,str) or c not in cols for c in
           [f.column for f in filters]+[v for v in (plan.value_column,plan.group_by) if v is not None]):
        return 'Use exact schema column names.'
    q = ' '.join(question.casefold().split())
    if not isinstance(plan.operation,str) or plan.operation not in {
            'sum','mean','min','max','median','count','count_rows','spread','sum_difference'}:
        return 'invalid'
    if re.search(r'\b(why|predict|forecast|caused|causes|causal)\b',q):
        return 'unsupported'
    ops = [op for op,pattern in OPS.items() if re.search(r'\b(?:'+pattern+r')\b',q)]
    if len(ops)==1 and plan.operation!=ops[0]:
        return 'Expected operation '+ops[0]+'.'
    if plan.operation=='count_rows' and plan.value_column is not None:
        return 'Omit value_column for count_rows.'
    mentioned=[]
    for col in cols:
        name=re.escape(col.casefold())
        quoted=re.search(r"""\b"""+name+r"""\s*(?:is|equals|=)\s*["']([^"']+)["']""",q)
        if quoted and not any(f.column==col and f.operator=='eq' and
                              str(f.value).casefold()==quoted[1] for f in filters):
            return 'Preserve the quoted equality filter.'
        if re.search(r'\b(?:by|each|per|every)\s+'+name+r's?\b',q) and plan.group_by!=col:
            return 'Match the requested grouping column.'
        if re.search(r'\b(?:sum|average|mean|median|maximum|minimum|total)\s+(?:of\s+)?(?:the\s+)?'+name+r'\b',q):
            mentioned.append(col)
    if len(mentioned)==1 and plan.value_column!=mentioned[0] and plan.operation!='count_rows':
        return 'Use the explicitly requested metric column.'
    for op,pattern in REL.items():
        for m in re.finditer(r'(?<!\w)(?:'+pattern+r')\s*('+NUMBER+r')(?![\w.])',q.rstrip('.')):
            value=Decimal(m[1])
            prefix=q[:m.start()].rstrip()
            required=[c for c in cols if re.search(r'\b'+re.escape(c.casefold())+r'(?: is)?$',prefix)]
            if not any((len(required)!=1 or f.column==required[0]) and f.operator==op and type(f.value) in (int,float)
                       and Decimal(str(f.value))==value for f in filters):
                return 'Preserve the numeric threshold and use operator '+op+'.'
    years=[c for c in cols if c.casefold().endswith('year')]
    if len(years)==1:
        for y in re.findall(r'\b(?:in|during|for)\s+((?:19|20)\d\d)\b',q):
            if not any(f.column==years[0] and f.operator=='eq' and str(f.value)==y for f in filters):
                return 'Preserve the explicit year equality filter.'
    for f in filters:
        if type(f.value) in (int,float) and not any(Decimal(v)==Decimal(str(f.value))
                for v in re.findall(NUMBER,q)):
            return 'Do not invent numeric filter values.'
        if isinstance(f.value,str) and f.value.casefold() not in q:
            return 'Do not invent filter values.'
    return None

"""Owner-scoped, immutable continuation tokens. Only plans are remembered."""
from collections import OrderedDict
from copy import deepcopy
import re
import secrets
from threading import Lock
import time
import weakref
from insightbot_analysis import METRICS, parse_analysis


class Memory:
    def __init__(self, limit=256, ttl=900):
        self.entries = OrderedDict()
        self.lock = Lock()
        self.limit, self.ttl = limit, ttl

    def save(self, owner, df, turn):
        key = secrets.token_urlsafe(24)
        with self.lock:
            self.entries[key] = (owner, weakref.ref(df), time.monotonic()+self.ttl, deepcopy(turn))
            while len(self.entries) > self.limit:
                self.entries.popitem(last=False)
        return key

    def read(self, owner, df, key):
        with self.lock:
            item = self.entries.get(key)
            if not item or item[0] != owner or item[1]() is not df or time.monotonic() >= item[2]:
                raise LookupError('Conversation unavailable. Start a new question.')
            return deepcopy(item[3])


def column(text, df):
    hits = [c for c in df.columns if c.casefold() == text.strip().casefold()]
    return hits[0] if len(hits)==1 else None



def direct_metric(q, df):
    """One row per observation. Resolve only complete, unambiguous requests."""
    unit = r'(transaction|record|row)'
    active = re.fullmatch(r'(?:if we )?(split|share|divide|distribute) ([\w ]+?) (evenly|equally) (?:among|across|between) (rows|transactions|records)(?:,? (?:what does each get|how much each))?',q,re.I)
    if active:
        verb = {'split':'split','share':'shared','divide':'divided','distribute':'distributed'}[active[1].lower()]
        q = f'{active[2]} {verb} {active[3]} across {active[4]}'
    split = re.fullmatch(
        r'(?:if )?(?:all |the )?([\w ]+?) (?:were |was |is |are )?'
        r'(?:split|shared|divided|distributed) (?:evenly|equally) '
        r'(?:among|across|between) (?:all )?' + unit +
        r's(?:,? (?:how much|what amount) (?:per|for each) \2)?', q, re.I)
    if split:
        field = column(split[1], df)
        if field and not column(split[2],df) and not column(split[2]+'s',df):
            from pandas.api.types import is_numeric_dtype, is_bool_dtype
            series = df[field]
            if is_numeric_dtype(series) and not is_bool_dtype(series) and not series.isna().any():
                return dict(operation='mean', value_column=field)
        return None

    # Singular metric names are allowed only if the schema has one match.
    def metric(label):
        hits = [c for c in df.columns if label.casefold() in
                (c.casefold(), c.casefold().removesuffix('s'))]
        return hits[0] if len(hits)==1 else None

    ops = dict(METRICS, largest='max', highest='max', smallest='min', lowest='min')
    ops.pop('count')
    op = '('+'|'.join(ops)+')'
    text = re.sub(r'^(?:what (?:is|was)|which amount was|show|give|break down) ', '', q, flags=re.I)
    text = re.sub(r'^(?:the|our) ', '', text, flags=re.I)
    m = re.fullmatch(r'(?:average|mean) (\w+) per (transaction|record|row)',text,re.I)
    if m and metric(m[1]):
        return direct_metric(f'{metric(m[1])} split evenly across {m[2]}s',df)
    # Parse only complete clauses. Leave unspecified dimensions to the planner.
    def simple(operation, label, filters=None, group=None):
        field = metric(label)
        if field and (not group or column(group,df)):
            return dict(operation=operation,value_column=field,filters=filters or [],
                        group_by=column(group,df) if group else None)

    text = re.sub(r'^across all (?:transactions|rows|records), (?:what is |show )?(?:the )?', '', text, flags=re.I)
    m = re.fullmatch(r'(?:typical )?(\w+) measured by (?:the )?(mean|median|average)', text, re.I)
    if m:
        return simple(ops[m[2].lower()],m[1])
    m = re.fullmatch(r'(?:middle|median) (\w+) value', text, re.I)
    if m:
        return simple('median',m[1])
    m = re.fullmatch(r'which (\w+) (?:was|is) (?:the )?'+op,text,re.I)
    if m:
        return simple(ops[m[2].lower()],m[1])
    m = re.fullmatch(r'(biggest|largest|smallest|lowest|highest) individual (\w+)',text,re.I)
    if m:
        return simple('max' if m[1].lower()=='biggest' else ops[m[1].lower()],m[2])
    m = re.fullmatch(r'(?:what are (?:the )?)?(\w+) totals? in each (\w+)', text,re.I)
    if m:
        return simple('sum',m[1],group=m[2])
    m = re.fullmatch(op+r' (\w+) (?:during|in|for) ((?:19|20)\d\d)',text,re.I)
    if m and column('Year',df):
        return simple(ops[m[1].lower()],m[2],[dict(column=column('Year',df),operator='eq',value=int(m[3]))])
    m = re.fullmatch(r'(how many|average|mean|median|minimum|maximum|smallest|largest|sum|total) (?:of )?(\w+) (?:were |are )?(above|below|over|under) (-?\d{1,15}(?:\.\d{1,8})?)',text,re.I)
    if m and metric(m[2]):
        number = float(m[4]) if '.' in m[4] else int(m[4])
        filters = [dict(column=metric(m[2]),operator='gt' if m[3].lower() in ('above','over') else 'lt',value=number)]
        if m[1].lower()=='how many':
            return dict(operation='count_rows', filters=filters)
        return simple(ops[m[1].lower()],m[2],filters)

    # An unnamed category is safe to resolve only with one exact text match.
    # Bound the scan; large or ambiguous datasets stay on the planner path.
    def category(value):
        if df.size > 50000 or value.lower() in ('all','each','every','total'):
            return None
        matches = []
        for c in df.columns:
            if df[c].dtype.kind in 'OUS' and any(isinstance(v,str) and v.casefold()==value.casefold() for v in df[c]):
                matches.append(c)
        if len(matches)==1:
            return dict(column=matches[0],operator='eq',value=value)

    m = re.fullmatch(r'(?:find (?:the )?)?(combined|total|sum|maximum|minimum|average|median|mean) (\w+) (?:in|for) ([a-z]+)(?: (?:during|in) ((?:19|20)\d\d))?',text,re.I)
    if m and metric(m[2]):
        cond = category(m[3])
        if cond and cond['column']!=metric(m[2]) and (not m[4] or column('Year',df)):
            filters=[cond]
            if m[4]:
                filters.append(dict(column=column('Year',df),operator='eq',value=int(m[4])))
            return simple('sum' if m[1].lower()=='combined' else ops[m[1].lower()],m[2],filters)
    m = re.fullmatch(r'how many (?:records|rows|transactions) belong to ([a-z]+)',text,re.I)
    if m:
        cond = category(m[1])
        if cond:
            return dict(operation='count_rows',filters=[cond])
    m = re.fullmatch(r'how much was sold (?:in|during) ((?:19|20)\d\d)',text,re.I)
    if m and column('Sales',df) and column('Year',df):
        return simple('sum','Sales',[dict(column=column('Year',df),operator='eq',value=int(m[1]))])

    # A named equality filter selects one population, not a grouping.
    m = re.fullmatch(op+r' (\w+) in (?:the )?(\w+) (\w+)', text,re.I)
    if m and metric(m[2]) and column(m[4],df) and m[3].lower() not in ('each','every','all'):
        return dict(operation=ops[m[1].lower()],value_column=metric(m[2]),
                    filters=[dict(column=column(m[4],df),operator='eq',value=m[3])])
    m = re.fullmatch(r'add up (?:the )?(\w+) made in (?:the )?(\w+) (\w+)',text,re.I)
    if m and metric(m[1]) and column(m[3],df) and m[2].lower() not in ('each','every','all'):
        return dict(operation='sum',value_column=metric(m[1]),
                    filters=[dict(column=column(m[3],df),operator='eq',value=m[2])])
    m = re.fullmatch(r'how many (?:transactions|records|rows) (exceeded|were above|were below) (\d{1,16}) in (\w+)', text,re.I)
    if m and metric(m[3]):
        return dict(operation='count_rows',filters=[dict(column=metric(m[3]),
                    operator='lt' if m[1].lower()=='were below' else 'gt',value=int(m[2]))])
    year = column('Year',df)
    m = re.fullmatch(r'(?:split |break down )?(?:the )?((?:19|20)\d\d) (\w+) (sum|total|average|mean|median) by (\w+)',text,re.I)
    if m and year and metric(m[2]) and column(m[4],df):
        return dict(operation=ops[m[3].lower()],value_column=metric(m[2]),group_by=column(m[4],df),
                    filters=[dict(column=year,operator='eq',value=int(m[1]))])
    # Only interpret "sell" when Sales is an explicit column.
    sales = column('Sales',df)
    m = re.fullmatch(r'how much did we sell(?: (?:altogether|overall)| (?:during|in) ((?:19|20)\d\d)(?: alone)?)?',text,re.I)
    if m and sales and (not m[1] or year):
        return dict(operation='sum',value_column=sales,
                    filters=[dict(column=year,operator='eq',value=int(m[1]))] if m[1] else [])
    m = re.fullmatch(r'for each (\w+), (?:give |show )?(?:the )?'+op+r' (\w+)', text, re.I)
    if m:
        text = f'{m[2]} {m[3]} for each {m[1]}'
    m = re.fullmatch(r'(\w+) totals? (for each|by|per) (\w+)',text,re.I)
    if m:
        text = f'total {m[1]} by {m[3]}'
    m = re.fullmatch(op+r' (?:single )?(\w+)(?: recorded| (?:for each|by|per) (\w+))?',text,re.I)
    if m and metric(m[2]) and (not m[3] or column(m[3],df)):
        return dict(operation=ops[m[1].lower()],value_column=metric(m[2]),
                    group_by=column(m[3],df) if m[3] else None)
    m = re.fullmatch(r'(?:combined value of |total |sum |average (?:amount )?for |mean )(\w+) (below|above|greater than|less than) (\d{1,16})',text,re.I)
    if m and metric(m[1]):
        operation = 'mean' if text.lower().startswith(('average','mean')) else 'sum'
        return dict(operation=operation,value_column=metric(m[1]),filters=[
            dict(column=metric(m[1]),operator='gt' if m[2].lower() in ('above','greater than') else 'lt',value=int(m[3]))])
    return None


def resolve(question, df, prior=None):
    """Return a validated-plan candidate, pending slots or an independent question."""
    prior = prior or {}
    q = question.strip().rstrip('?.').strip()
    old = deepcopy(prior.get('plan'))
    def ask(message, **slots):
        return dict(ask=message, pending=slots, plan=old)
    def ready(plan):
        return dict(plan=plan)
    pending = prior.get('pending', {})
    choice = column(q,df)
    direct = direct_metric(q,df)
    if direct:
        return ready(direct)
    grouped_count = re.fullmatch(
        r'(?:please )?(?:show |give me |list )?(?:the )?(?:number of|count of|count|how many) '
        r'(?:rows|records|orders|transactions|entries|students|items)(?: are there)? '
        r'(?:in each|for each|per|by) (.+)',q,re.I)
    if grouped_count and column(grouped_count[1],df):
        return ready(dict(operation='count_rows',group_by=column(grouped_count[1],df)))
    if pending.get('op') and choice:
        return ready(dict(operation=pending['op'],value_column=choice,group_by=pending.get('group')))
    if pending.get('field') and q.lower() in METRICS:
        return ready(dict(operation=METRICS[q.lower()],value_column=pending['field'],group_by=pending.get('group')))
    if pending.get('group_needed') and old and choice:
        old.update(group_by=choice,chart_type=pending.get('chart'))
        return ready(old)
    match = re.fullmatch(r'(?:show |calculate |what is )?(?:the )?(sum|total|average|mean|median|min|max|minimum|maximum)(?: by (.+))?',q,re.I)
    if match:
        op = METRICS[match[1].lower()]
        group = column(match[2],df) if match[2] else None
        if match[2] and not group:
            return ask('Which grouping column? Please restate the calculation with an exact column name.')
        if old and not match[2] and old.get('value_column') and not old.get('comparison'):
            old['operation']=op
            return ready(old)
        return ask('Which column should I use for the '+op+'?', op=op,group=group)
    match = re.fullmatch(r'(?:show |give me )?(.+?) by (.+)',q,re.I)
    if match and column(match[1],df) and column(match[2],df):
        return ask('Which calculation should I use: sum, average, median, min, max or count?',
                   field=column(match[1],df),group=column(match[2],df))
    q2 = re.sub(r'^(?:now |and |what about |how about |same (?:but )?)','',q,flags=re.I)
    year = re.fullmatch(r'(?:(?:in|for) )?((?:19|20)\d\d)',q2,re.I)
    if re.fullmatch(r'(?:for )?(?:the )?(?:previous|prior) year',q2,re.I):
        values=[f['value'] for f in (old or {}).get('filters',[]) if f['column'].casefold().endswith('year')
                and f['operator']=='eq' and re.fullmatch(r'(?:19|20)\d\d',str(f['value']))]
        if len(values)!=1:
            return ask('Which reference year? Specify a year such as for 2025.')
        return resolve('for '+str(int(values[0])-1),df,prior)
    group = re.fullmatch(r'(?:group |break (?:it|that) down )?by (.+)',q2,re.I)
    chart = re.fullmatch(r'(?:(?:show|make|create) (?:a )?)?(?:(bar|line|pie) )?(?:chart|plot|graph)(?: it| that)?',q2,re.I)
    filt = re.fullmatch(r'(?:only |filter )?where (.+)',q2,re.I)
    metric = re.fullmatch(r'(?:use |show |the )?(average|mean|median|sum|total|min|max)(?: instead)?',q2,re.I)
    if not any((year,group,chart,filt,metric)):
        if pending and len(q.split())==1:
            return ask('Please choose a listed column or calculation, or ask a new full question.',**pending)
        return {}
    if not old or old.get('comparison'):
        return ask('Please start with a complete calculation, such as total Amount by Region.')
    old['chart_type']=None
    if year or filt:
        if year:
            years=[c for c in df.columns if c.casefold().endswith('year')]
            if len(years)!=1:
                return ask('Specify a year column, for example: where OrderYear = 2025.')
            changes=[dict(column=years[0],operator='eq',value=int(year[1]))]
        else:
            parsed=parse_analysis('Count rows where '+filt[1],df)
            if not parsed or not parsed.filters or parsed.group_by:
                return ask('Please give a filter such as where Region = "West".')
            changes=parsed.arguments()['analysis_spec']['filters']
        replaced={f['column'] for f in changes}
        old['filters']=[f for f in old.get('filters',[]) if f['column'] not in replaced]+list(changes)
    elif group:
        key=column(group[1],df)
        if not key:
            return ask('Which column should I group by?',group_needed=True)
        old['group_by']=key
    elif metric:
        if not old.get('value_column'):
            return ask('Which column should I calculate?',op=METRICS[metric[1].lower()],group=old.get('group_by'))
        old['operation']=METRICS[metric[1].lower()]
    elif chart:
        if not old.get('group_by'):
            return ask('Group by which column before charting?',group_needed=True,chart=(chart[1] or 'bar').lower())
        old['chart_type']=(chart[1] or 'bar').lower()
    return ready(old)

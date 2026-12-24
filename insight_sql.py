"""Compile a typed analytical plan. Never execute SQL supplied by a user or model."""
from contextlib import closing
import math
import re
import sqlite3
import time
import pandas as pd
from runtime_limits import MAX_RESULT_GROUPS, AGENT_DEADLINE_SECONDS

FUNCTIONS = {'mean':'AVG','sum':'SUM','max':'MAX','min':'MIN','count':'COUNT','count_rows':'COUNT'}
OPS = {'eq':'=', 'ne':'<>', 'lt':'<', 'gt':'>', 'le':'<=', 'ge':'>='}


def compile_query(plan, columns, server=False):
    def ident(c):
        if not isinstance(c,str) or c not in columns or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_ ]{0,127}', c):
            raise ValueError('Unsupported SQL identifier')
        return '['+c+']'
    if len(set(c.casefold() for c in columns))!=len(columns):
        raise ValueError('Ambiguous columns')
    if set(plan)-{'operation','value_column','group_by','filters','comparison','chart_type'} or plan.get('comparison') is not None:
        raise ValueError('Unsupported plan')
    op=plan['operation']
    if op not in FUNCTIONS or (op=='count_rows') != (plan.get('value_column') is None):
        raise ValueError('Unsupported SQL operation')
    value='*' if op=='count_rows' else ident(plan['value_column'])
    if op=='mean' and server:
        value=f'CAST({value} AS float)'
    group=ident(plan['group_by']) if plan.get('group_by') is not None else None
    table='[dbo].[AnalyticsRecords]' if server else '[snapshot]'
    args=[]
    clauses=[]
    for item in plan.get('filters',()):
        if len(args)>=32 or set(item)!={'column','operator','value'} or item['operator'] not in OPS:
            raise ValueError('Invalid predicate')
        literal=item['value']
        if type(literal) not in (int,float,str) or (isinstance(literal,str) and len(literal)>500) or (not isinstance(literal,str) and not math.isfinite(literal)):
            raise ValueError('Invalid parameter')
        col=ident(item['column'])
        if not server and isinstance(literal,str):
            col=f'fold({col})'
            literal=literal.casefold()
        clauses.append(f"{col} {OPS[item['operator']]} "+('%s' if server else '?'))
        args.append(literal)
    sql='SELECT '+(f'TOP ({MAX_RESULT_GROUPS+1}) ' if server else '')
    sql+=(group+', ' if group else '')+f'{FUNCTIONS[op]}({value}) AS [result] FROM {table}'
    if clauses: sql+=' WHERE '+' AND '.join(clauses)
    if group: sql+=' GROUP BY '+group+' ORDER BY '+group
    if not server: sql+=f' LIMIT {MAX_RESULT_GROUPS+1}'
    return sql,tuple(args)


def verified_sql(data,df,connect=None):
    plan=data['analysis_spec']
    sql,args=compile_query(plan,list(df.columns),server=connect is not None)
    deadline=time.monotonic()+AGENT_DEADLINE_SECONDS
    if connect:
        with closing(connect()) as conn, closing(conn.cursor()) as cur:
            cur.execute(sql,args)
            rows=cur.fetchmany(MAX_RESULT_GROUPS+1)
    else:
        names=[plan.get('group_by'),plan.get('value_column')]+[f['column'] for f in plan['filters']]
        names=list(dict.fromkeys(c for c in names if c is not None))
        if len(df)*max(1,len(names))>1000000: raise ValueError('Snapshot too large')
        with closing(sqlite3.connect(':memory:')) as conn:
            conn.create_function('fold',1,lambda x: None if x is None else str(x).casefold())
            conn.set_progress_handler(lambda:int(time.monotonic()>deadline),1000)
            if names:
                df[names].to_sql('snapshot',conn,index=False,chunksize=1000)
            else:
                conn.execute('CREATE TABLE snapshot (n INTEGER)')
                conn.executemany('INSERT INTO snapshot VALUES (1)',(() for _ in range(len(df))))
            conn.execute('PRAGMA query_only=ON')
            rows=conn.execute(sql,args).fetchall()
    if len(rows)>MAX_RESULT_GROUPS or time.monotonic()>deadline: raise ValueError('SQL budget exceeded')
    def equal(x,y):
        return x==y or (isinstance(y,float) and x is not None and math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-9))
    expected=data['analysis_result']['answer']
    if plan.get('group_by'):
        result={str(k) if k is not None else '(missing)':v for k,v in rows}
        ok=len(result)==len(rows) and result.keys()==expected.keys() and all(equal(result[k],v) for k,v in expected.items())
    else:
        ok=len(rows)==1 and equal(rows[0][0],expected)
    if not ok: raise ValueError('SQL result disagrees with reference')
    return dict(statement=sql,parameter_count=len(args),verified=True,engine='sqlserver' if connect else 'sqlite')

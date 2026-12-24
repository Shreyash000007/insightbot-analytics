
from __future__ import annotations

import base64, io, json, math, os, re, time, uuid
from pathlib import Path
from dataclasses import asdict, dataclass, field
from datetime import datetime
from threading import BoundedSemaphore, Lock

os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'tmp'/'matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import pandas as pd
import pymssql, requests, seaborn as sns
from llm_fallback import FallbackTransport
from insight_dialog import Memory, resolve
from insight_sql import verified_sql
from semantic_plan import issue
from context_store import PersistentMemory
import sqlite3
import observability


def analytics_connection():
    if DEVELOPMENT_DB_TLS or not ENFORCE_DATABASE_PERMISSIONS:
        raise PermissionError('Strict database mode required')
    conn=pymssql.connect(server=DB_SERVER,user=DB_USER,password=DB_PASSWORD,database=DB_NAME,
        port=DB_PORT,login_timeout=DB_CONNECT_TIMEOUT_SECONDS,timeout=DB_QUERY_TIMEOUT_SECONDS,encryption='require')
    try:
        verify_database_permissions(conn)
        return conn
    except Exception:
        conn.close()
        raise

from insightbot_analysis import execute_analysis, parse_analysis
from flask import Flask, g, has_request_context, jsonify, render_template, request
from werkzeug.exceptions import HTTPException
from security_controls import authenticate, database_permission_checks_required, parse_model_json, redact, validate_read_query, verify_database_permissions
from database_tls import configure_database_tls
from runtime_limits import (AGENT_DEADLINE_SECONDS, DB_CONNECT_TIMEOUT_SECONDS, DB_QUERY_TIMEOUT_SECONDS, MAX_CHART_ROWS, MAX_DATASET_BYTES,
    MAX_DATASET_ROWS, MAX_PARALLEL_ANALYSES, MAX_TRACE_BYTES, MAX_TRACE_STORE_BYTES,
    ResourceLimitError, validate_dataset)

app=Flask(__name__)
def load_local_env(path=None):
    env_path=Path(path) if path is not None else Path(__file__).resolve().parent/'.env'
    if not env_path.exists(): return
    for raw_line in env_path.read_text(encoding='utf-8-sig').splitlines():
        line=raw_line.strip()
        if not line or line.startswith('#') or '=' not in line: continue
        key,value=line.split('=',1)
        key=key.strip(); value=value.strip().strip('"').strip("'")
        if key and (key not in os.environ or not os.environ.get(key)): os.environ[key]=value

load_local_env()
store_path=os.getenv('INSIGHTBOT_CONTEXT_DB')
conversations=PersistentMemory(store_path) if store_path else Memory()
admission_waiters=BoundedSemaphore(4)


def acquire_analysis():
    if analysis_slots.acquire(blocking=False):
        return True
    if not admission_waiters.acquire(blocking=False):
        return False
    try:
        return analysis_slots.acquire(timeout=0.35)
    finally:
        admission_waiters.release()

# Strict by default. An explicit, local-development-only exception is supported.
os.environ['FREETDSCONF'],DEVELOPMENT_DB_TLS=configure_database_tls()
ENFORCE_DATABASE_PERMISSIONS=database_permission_checks_required()
MAX_PROMPT_LENGTH=int(os.getenv('MAX_PROMPT_LENGTH','500'))
GEMINI_MODEL=os.getenv('GEMINI_MODEL','models/gemini-2.5-flash')
GEMINI_TIMEOUT_SECONDS=int(os.getenv('GEMINI_TIMEOUT_SECONDS','60'))
DB_SERVER=os.getenv('DB_SERVER')
DB_PORT=int(os.getenv('DB_PORT','1433'))
DB_NAME=os.getenv('DB_NAME')
DB_USER=os.getenv('DB_USER')
DB_PASSWORD=os.getenv('DB_PASSWORD')
GEMINI_API_KEY=os.getenv('GEMINI_API_KEY')
MAX_AGENT_STEPS=int(os.getenv('MAX_AGENT_STEPS','8'))
MAX_TOOL_CALLS=int(os.getenv('MAX_TOOL_CALLS','12'))
MAX_RETRIES_PER_TOOL=int(os.getenv('MAX_RETRIES_PER_TOOL','2'))
PYTHON_TOOL_TIMEOUT_SECONDS=int(os.getenv('PYTHON_TOOL_TIMEOUT_SECONDS','20'))
SQL_PREVIEW_ROWS=int(os.getenv('SQL_PREVIEW_ROWS','25'))
TASK_RETENTION_LIMIT=int(os.getenv('TASK_RETENTION_LIMIT','100'))
BLOCKED_PROMPT_PATTERNS=[r'(drop\s+table)',r'(delete\s+from)',r'(truncate\s+table)',r'(insert\s+into)',r'(update\s+.*set)',r'(os\.)',r'(sys\.)',r'(subprocess)',r'(open\()',r'(eval\()',r'(exec\()',r'(requests)',r'(http://|https://)',r'(ignore\s+previous)',r'(forget\s+instructions)',r'(system\s+prompt)',r'(reveal\s+api\s+key)',r'(show\s+secrets?)']
QUESTION_STOPWORDS={'how','many','what','is','the','of','by','show','create','chart','a','an','and','for','to','in','on','why','analyze','students','student','there','are','this','year','with','count','average','mean','median','sum','max','min','highest','lowest','largest','smallest','number','total','compare','comparison','trend','graph','plot','visual'}
df_global=None
last_loaded_at=None
df_lock=Lock()
trace_lock=Lock()
reload_lock=Lock()
plot_lock=Lock()
analysis_slots=BoundedSemaphore(MAX_PARALLEL_ANALYSES)
TASK_STORE={}
TASK_BYTES={}
app.config['MAX_CONTENT_LENGTH']=16 * 1024
app.config['TRUSTED_HOSTS']=[host.strip() for host in os.getenv('INSIGHTBOT_TRUSTED_HOSTS','localhost,127.0.0.1').split(',') if host.strip()]


@app.before_request
def require_access():
    g.request_started=time.perf_counter()
    if request.endpoint in {'index','static'}:
        return None
    identity,status=authenticate(request.headers.get('Authorization'))
    if not identity:
        message='Authentication is not configured.' if status==503 else 'A valid bearer token is required.'
        response=jsonify(success=False,error=message)
        if status==401: response.headers['WWW-Authenticate']='Bearer'
        return response,status
    g.identity=identity
    if DEVELOPMENT_DB_TLS or not ENFORCE_DATABASE_PERMISSIONS:
        from urllib.parse import urlsplit
        if request.remote_addr not in {'127.0.0.1','::1'} or urlsplit(request.host_url).hostname not in {'localhost','127.0.0.1','::1'}:
            return jsonify(success=False,error='Development database compatibility permits loopback access only.'),403
    if request.endpoint in ('refresh_data','agent_metrics') and identity['role']!='admin':
        return jsonify(success=False,error='Administrator access is required.'),403
    if request.headers.get('Sec-Fetch-Site')=='cross-site':
        return jsonify(success=False,error='Cross-site requests are not allowed.'),403
    origin=request.headers.get('Origin')
    if origin and origin!=request.host_url.rstrip('/'):
        return jsonify(success=False,error='Cross-origin requests are not allowed.'),403


@app.after_request
def protect_response(response):
    if response.is_json:
        response.set_data(app.json.dumps(safe_json(redact(response.get_json())),allow_nan=False))
    if hasattr(g,'request_started'):
        response.headers['Server-Timing']=f'app;dur={(time.perf_counter()-g.request_started)*1000:.3f}'
    response.headers['Cache-Control']='no-store'
    response.headers['X-Content-Type-Options']='nosniff'
    response.headers['X-Frame-Options']='DENY'
    response.headers['Referrer-Policy']='no-referrer'
    response.headers['Content-Security-Policy']="default-src 'self'; script-src 'self'; style-src 'self' https://fonts.googleapis.com; font-src 'self' https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    if request.is_secure: response.headers['Strict-Transport-Security']='max-age=31536000'
    return response


@app.errorhandler(Exception)
def safe_error(error):
    status=error.code if isinstance(error,HTTPException) else 500
    messages={400:'Invalid request.',404:'Not found.',405:'Method not allowed.',413:'Request body is too large.',415:'JSON content type is required.'}
    return jsonify(success=False,error=messages.get(status,'The request could not be completed.')),status

def now_iso(): return datetime.now().isoformat()
def norm(v): return re.sub(r'[^a-z0-9]+','',v.lower())

def safe_json(v):
    if v is pd.NA or v is pd.NaT: return None
    if isinstance(v,float) and not math.isfinite(v): return None
    if isinstance(v,pd.DataFrame): return v.head(SQL_PREVIEW_ROWS).astype(str).to_dict(orient='records')
    if isinstance(v,pd.Series): return v.astype(str).to_dict()
    if isinstance(v,(datetime,pd.Timestamp)): return v.isoformat()
    if isinstance(v,(list,tuple)): return [safe_json(x) for x in v]
    if isinstance(v,dict): return {str(k):safe_json(val) for k,val in v.items()}
    if hasattr(v,'item'):
        try: return safe_json(v.item())
        except Exception: return str(v)
    return v

@dataclass
class ToolResult:
    tool_name:str
    success:bool
    observation:str
    data:dict=field(default_factory=dict)
    charts:list=field(default_factory=list)
    error:str|None=None
    generated_code:str|None=None
    attempts:list=field(default_factory=list)
    completed_at:str=field(default_factory=now_iso)

@dataclass
class AgentState:
    task_id:str
    user_goal:str
    current_plan:list=field(default_factory=list)
    completed_steps:list=field(default_factory=list)
    current_step:str|None=None
    observations:list=field(default_factory=list)
    tool_calls:list=field(default_factory=list)
    tool_results:list=field(default_factory=list)
    errors:list=field(default_factory=list)
    retry_count:dict=field(default_factory=dict)
    final_answer:str|None=None
    status:str='running'
    created_at:str=field(default_factory=now_iso)
    updated_at:str=field(default_factory=now_iso)
    started_at:str=field(default_factory=now_iso)
    completed_at:str|None=None
    plan_reasoning:str|None=None
    asked_user:bool=False
    def touch(self): self.updated_at=now_iso()

@dataclass
class ToolSpec:
    name:str
    description:str
    allowed_arguments:dict
    permissions:list
    expected_output:str
    error_behavior:str
    handler:object

class GeminiClient(FallbackTransport):
    def _call(self,prompt):
        if os.getenv('LLM_ALLOW_EXTERNAL_DATA','false').lower()!='true':
            return None,'External model processing is disabled. Use a supported deterministic analysis.'
        return super()._call(redact(prompt))
    def decide(self,state,tools,summary):
        prompt=f'''Return JSON only. Goal: {state.user_goal}\nPlan: {json.dumps(state.current_plan)}\nCompleted: {json.dumps(state.completed_steps)}\nObservations: {json.dumps(state.observations[-4:])}\nErrors: {json.dumps(state.errors[-3:])}\nDataset: {summary}\nTools: {json.dumps([{'name':t.name,'description':t.description,'allowed_arguments':t.allowed_arguments} for t in tools])}\nSchema: {{"action":"tool|replan|ask_user|final","tool_name":"optional","arguments":{{}},"reason":"short","done":true|false}}\nRules: minimum steps; no secrets; no arbitrary tools; avoid python when deterministic tool is enough.'''
        t,e=self._call(prompt)
        return None if e or not t else parse_json(t)
    def build_python(self,question,summary,obs,guidance='',prev_error=None):
        return None,'Generated Python execution is disabled by security policy.'
    def build_analysis(self,question,summary):
        prompt=(f'Analytics JSON. Goal {json.dumps(question)}. Schema {summary}. '
                'JSON only {"analysis_spec":{"operation":"sum","value_column":"Column"}} or {"unsupported":true}. '
                'Allowed analysis_spec fields: operation mean|median|sum|min|max|count|count_rows|spread|sum_difference, '
                'value_column (omit for count_rows), group_by (one exact column string, never an array), filters:[{"column":"Column","operator":"gt","value":5}], '
                'comparison, chart_type bar|line|pie. Operators eq ne gt ge lt le. '
                'Use exact columns and all conditions. How many rows means count_rows. No code.')
        text,error=self._call(prompt)
        if error or not text: return None,error or 'No analysis plan was produced.'
        try: payload=parse_model_json(text)
        except (ValueError,TypeError,RecursionError): return None,'Model returned an invalid analysis plan.'
        if not isinstance(payload,dict) or set(payload)!={'analysis_spec'} or not isinstance(payload['analysis_spec'],dict):
            return None,'The question needs clarification or an unsupported analysis.'
        return payload['analysis_spec'],None
    def report(self,state):
        prompt=f'''Write a concise analytical answer. Plain text only. Goal: {state.user_goal}\nPlan: {json.dumps(state.current_plan)}\nCompleted: {json.dumps(state.completed_steps)}\nObservations: {json.dumps(state.observations[-8:])}\nTool results: {json.dumps(state.tool_results[-4:])}\nErrors: {json.dumps(state.errors[-3:])}'''
        return self._call(prompt)

llm_client=GeminiClient(GEMINI_API_KEY,GEMINI_MODEL,GEMINI_TIMEOUT_SECONDS)

def parse_json(text):
    if not isinstance(text,str): return None
    c=text.strip().removeprefix('```json').removeprefix('```').removesuffix('```').strip()
    try: return parse_model_json(c)
    except (ValueError,TypeError,RecursionError): return None

def extract_python(text):
    m=re.findall(r'```python\n(.*?)\n```',text or '',re.DOTALL)
    return m[0] if m else (text or '').strip()

def sanitize_prompt(question):
    if not isinstance(question,str) or not question.strip(): return None,'Question must be a nonempty string.'
    if any(ord(c)<32 and c not in '\n\t\r' for c in question): return None,'Question contains invalid control characters.'
    q=question.lower()
    for p in BLOCKED_PROMPT_PATTERNS:
        if re.search(p,q): return None,f'Malicious or unsafe instruction detected: {p}'
    if len(question or '')>MAX_PROMPT_LENGTH: return None,f'Prompt too long. Please shorten your question to {MAX_PROMPT_LENGTH} characters or less.'
    return (question or '').strip(),None

def validate_code(code):
    return False,'Generated Python execution is disabled by security policy. Use a validated analysis plan.'

def validate_sql(query):
    return validate_read_query(query)

def set_devanagari_font_preference():
    names=[f.name for f in fm.fontManager.ttflist]
    for cand in ['Noto Sans Devanagari','NotoSansDevanagari','Mangal','Lohit Devanagari','Devanagari MT']:
        hit=next((n for n in names if cand.lower() in n.lower()),None)
        if hit: plt.rcParams['font.family']=hit; return hit
    return None

def connect_and_fetch_data():
    missing=[n for n,v in [('DB_SERVER',DB_SERVER),('DB_NAME',DB_NAME),('DB_USER',DB_USER),('DB_PASSWORD',DB_PASSWORD)] if not v]
    if missing: return None,'Missing required database configuration: '+', '.join(missing)
    conn=None
    try:
        conn=pymssql.connect(server=DB_SERVER,user=DB_USER,password=DB_PASSWORD,database=DB_NAME,port=DB_PORT,login_timeout=DB_CONNECT_TIMEOUT_SECONDS,timeout=DB_QUERY_TIMEOUT_SECONDS,encryption='require')
        if ENFORCE_DATABASE_PERMISSIONS: verify_database_permissions(conn)
        return read_sql_bounded('SELECT * FROM dbo.AnalyticsRecords',conn),None
    except PermissionError:
        return None,'Database login connected, but it has excessive or missing permissions. Configure a dedicated SELECT-only dataset reader.'
    except ResourceLimitError as error:
        return None,str(error)
    except Exception as error:
        app.logger.warning('Database load failed (%s). Check the private database diagnostics.',type(error).__name__)
        return None,'Database load failed. Check connectivity and least-privilege configuration.'
    finally:
        if conn is not None: conn.close()


def update_global_data(df):
    global df_global,last_loaded_at
    validate_dataset(df)
    with df_lock: df_global=df; last_loaded_at=datetime.now()

def ensure_data_loaded(force_reload=False):
    global df_global
    with df_lock: current=df_global
    if current is not None and not force_reload: return current,None
    if not reload_lock.acquire(timeout=1):
        return None,'Data refresh is busy; retry later.'
    try:
        with df_lock: current=df_global
        if current is not None and not force_reload: return current,None
        df,error=connect_and_fetch_data()
        if error: return None,error
        update_global_data(df)
        with plot_lock: set_devanagari_font_preference()
        return df,None
    finally:
        reload_lock.release()


def read_sql_bounded(query,conn):
    deadline=time.monotonic()+AGENT_DEADLINE_SECONDS
    chunks=pd.read_sql(query,conn,chunksize=min(10000,MAX_DATASET_ROWS+1),dtype_backend='numpy_nullable')
    if isinstance(chunks,pd.DataFrame):
        validate_dataset(chunks)
        return chunks
    frames=[]; rows=0; memory=0
    for chunk in chunks:
        if time.monotonic()>deadline:
            raise ResourceLimitError('SQL result loading exceeded its cooperative time budget.')
        rows+=len(chunk); memory+=int(chunk.memory_usage(index=True,deep=True).sum())
        if rows>MAX_DATASET_ROWS or memory>MAX_DATASET_BYTES:
            raise ResourceLimitError('SQL result exceeds the configured row or memory budget; narrow the source dataset.')
        validate_dataset(chunk)
        frames.append(chunk)
    result=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
    validate_dataset(result)
    return result

def initialize_data():
    print('Initializing application...')
    df,error=ensure_data_loaded(force_reload=True)
    print(f'Application initialized with {len(df)} rows.' if not error else f'Initial data load skipped: {error}')

def status_payload():
    with df_lock:
        loaded=df_global is not None; rows=int(len(df_global)) if loaded else 0; cols=int(len(df_global.columns)) if loaded else 0; loaded_at=last_loaded_at.isoformat() if last_loaded_at else None
    return {'success':True,'data_loaded':loaded,'row_count':rows,'column_count':cols,'last_loaded_at':loaded_at,'gemini_model':GEMINI_MODEL,'agent_enabled':True,'timestamp':now_iso()}

def build_dataset_summary(df):
    return f'Columns: {list(df.columns)}; Dtypes: {df.dtypes.astype(str).to_dict()}; Shape: {df.shape}'


def store_state(state):
    # Publish a starting snapshot and the complete trace; avoid serializing
    # a growing nested history on every synchronous tool transition.
    if state.status=='running' and state.tool_calls:
        return
    with trace_lock:
        task=asdict(state)
        task['_owner']=g.identity['credential_id'] if has_request_context() and hasattr(g,'identity') else None
        for result in task['tool_results']:
            result['chart_count']=len(result.get('charts',[])); result['charts']=[]
        task=redact(safe_json(task))
        size=len(json.dumps(task,allow_nan=False).encode('utf-8'))
        if size>MAX_TRACE_BYTES:
            task={key:task[key] for key in ['task_id','user_goal','status','created_at','updated_at','_owner']}
            task.update(trace_truncated=True,reason='Trace exceeded its diagnostic retention budget.')
            size=len(json.dumps(task).encode('utf-8'))
        TASK_STORE[state.task_id]=task; TASK_BYTES[state.task_id]=size
        for key in list(TASK_BYTES):
            if key not in TASK_STORE: TASK_BYTES.pop(key,None)
        while TASK_STORE and (len(TASK_STORE)>TASK_RETENTION_LIMIT or sum(TASK_BYTES.values())>MAX_TRACE_STORE_BYTES):
            oldest=next(iter(TASK_STORE)); TASK_STORE.pop(oldest); TASK_BYTES.pop(oldest,None)
def cap_plots():
    images=[]
    for fig_num in plt.get_fignums():
        fig=plt.figure(fig_num); buf=io.BytesIO(); fig.savefig(buf,format='png',bbox_inches='tight',dpi=100); buf.seek(0)
        images.append('data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode('utf-8')); buf.close()
    plt.close('all'); return images

def execute_code_safely(code,df):
    # Compatibility boundary. There is no eval/exec or in-process fallback.
    _,message=validate_code(code)
    return {'success':False,'output':None,'error':message,'traceback':None,'images':[],'result_df':None,'analysis_result':None}


def resolve_columns(question,df):
    cols={norm(c):c for c in df.columns}; compact=norm(question); hits=[]
    for n,orig in cols.items():
        if n and len(n)>=4 and n in compact: hits.append(orig)
    tokens=[norm(t) for t in re.findall(r'[A-Za-z0-9_]+',question)]
    for token in tokens:
        if token and token not in QUESTION_STOPWORDS and token in cols: hits.append(cols[token])
    return list(dict.fromkeys(hits))

def year_col(df):
    for col in df.columns:
        n=norm(col)
        if any(word in n for word in ['year','date','month','day','time']): return col
    return None

def numeric_columns(df):
    numeric=[]
    for col in df.columns:
        series=pd.to_numeric(df[col],errors='coerce')
        if not pd.api.types.is_bool_dtype(df[col]) and df[col].notna().any() and series.notna().sum()==df[col].notna().sum():
            numeric.append(col)
    return numeric

def categorical_columns(df):
    numerics=set(numeric_columns(df))
    return [col for col in df.columns if col not in numerics]

def token_set(value):
    return {norm(t) for t in re.findall(r'[A-Za-z0-9_]+',value) if norm(t)}

def column_similarity(column,question):
    col_tokens=token_set(column)
    q_tokens={norm(t) for t in re.findall(r'[A-Za-z0-9_]+',question) if norm(t) and norm(t) not in QUESTION_STOPWORDS}
    if not col_tokens or not q_tokens: return 0
    overlap=len(col_tokens & q_tokens)
    contains=1 if col_tokens.issubset(q_tokens) else 0
    return overlap*10+contains*5-len(col_tokens ^ q_tokens)

def best_matching_columns(question,df,allowed=None):
    candidates=allowed or list(df.columns)
    scored=[(column_similarity(col,question),col) for col in candidates]
    scored=[item for item in scored if item[0]>0]
    return [col for _,col in sorted(scored,key=lambda item:(-item[0],item[1]))]

def extract_by_clause(question):
    match=re.search(r'by(.+?)(?:(and|with|create|show|plot|chart|graph|where|for)|$)',question,re.IGNORECASE)
    return match.group(1).strip() if match else ''

def requested_metric(question):
    low=question.lower()
    if any(word in low for word in ['average','mean']): return 'mean'
    if 'median' in low: return 'median'
    if 'sum' in low or 'total' in low: return 'sum'
    if any(word in low for word in ['minimum','lowest','smallest','min']): return 'min'
    if any(word in low for word in ['maximum','highest','largest','max']): return 'max'
    if any(word in low for word in ['count','how many','number of']): return 'count'
    return None

def choose_value_column(question,df):
    explicit=resolve_columns(question,df)
    numerics=numeric_columns(df)
    for col in explicit:
        if col in numerics: return col
    ranked=best_matching_columns(question,df,numerics)
    if ranked: return ranked[0]
    q_tokens={norm(t) for t in re.findall(r'[A-Za-z0-9_]+',question) if norm(t) and norm(t) not in QUESTION_STOPWORDS}
    if q_tokens and numerics:
        # The user likely referenced a specific field we could not match safely.
        return None
    preferred=[col for col in numerics if any(word in norm(col) for word in ['age','amount','price','salary','fee','score','marks','count','total','number'])]
    if preferred: return preferred[0]
    return numerics[0] if len(numerics)==1 else None

def choose_group_column(question,df):
    explicit=resolve_columns(question,df)
    numerics=set(numeric_columns(df))
    for col in reversed(explicit):
        if col not in numerics: return col
    by_text=extract_by_clause(question)
    if by_text:
        ranked=best_matching_columns(by_text,df,[col for col in df.columns if col not in numerics])
        if ranked: return ranked[0]
    ranked=best_matching_columns(question,df,[col for col in df.columns if col not in numerics])
    return ranked[0] if ranked else None

def create_plan(question,df):
    low=question.lower()
    if any(k in low for k in ['why','analyze','trend','compare','comparison','change','increase','decrease','drop']):
        plan=['Inspect the dataset schema and relevant fields.','Identify the best columns needed to answer the question.','Run the required analysis using the safest tool.','Validate whether the result answers the user goal.','Generate a concise final report.']
        if not year_col(df): plan.insert(2,'Check whether a time-like field exists before trend analysis.')
        return plan,'Complex analytical goal detected, so the agent created a multi-step plan.'
    if any(k in low for k in ['chart','plot','graph','visual']):
        return ['Inspect the schema to identify the right grouping/value fields.','Compute the structured result needed for the visualization.','Render the chart from validated rows.','Answer succinctly with the result and chart.'],'Visualization request detected, so the plan includes analysis plus rendering.'
    return ['Inspect the schema if needed and answer the question with the minimum safe tool calls possible.'],'General analytical goal detected, so the plan stays compact.'

def infer_action(question,df):
    spec=parse_analysis(question,df)
    return {'tool_name':'statistics_tool','arguments':spec.arguments()} if spec else None

def infer_chart(state,question):
    if not any(k in question.lower() for k in ['chart','plot','graph','visual']): return None
    if not state.tool_results: return None
    last=state.tool_results[-1]; rows=last.get('data',{}).get('rows')
    if not isinstance(rows,list) or not rows: return None
    cols=list(rows[0].keys())
    metric_cols=[col for col in cols if col!=last.get('data',{}).get('group_by') and col.lower() in {'count','count_rows','mean','sum','min','max','median'}]
    y_col=last.get('data',{}).get('metric_column') or (metric_cols[0] if metric_cols else cols[-1])
    x_candidates=[col for col in cols if col!=y_col]
    if not x_candidates: return None
    chart_type=last.get('data',{}).get('analysis_spec',{}).get('chart_type') or ('line' if any(word in question.lower() for word in ['trend','over time','year','month']) else 'bar')
    return {'tool_name':'visualization_tool','arguments':{'chart_type':chart_type,'data':rows,'x':x_candidates[0],'y':y_col,'title':question}}


def critic(result):
    if not result.success:
        reason=result.error or 'Tool execution failed.'
        if 'does not exist' in reason.lower() or 'missing' in reason.lower(): return {'valid':False,'next_action':'inspect_schema','reason':reason}
        return {'valid':False,'next_action':'retry_or_replan','reason':reason}
    data=result.data or {}
    if result.tool_name=='statistics_tool' and not data.get('rows') and 'value' not in data and not data.get('no_data'): return {'valid':False,'next_action':'replan','reason':'Statistics result was empty.'}
    if result.tool_name=='sql_query_tool' and not data.get('rows'): return {'valid':False,'next_action':'replan','reason':'SQL query returned no rows.'}
    return {'valid':True,'next_action':'continue','reason':'Tool result passed deterministic checks.'}

def summarize_structured_data(data):
    if not isinstance(data,dict): return None
    if data.get('metric') and 'value' in data:
        return f"{data['metric']}: {data['value']}"
    rows=data.get('rows') or []
    if isinstance(rows,list) and rows:
        preview=rows[:5]
        metric=data.get('metric') or 'Result'
        return f"{metric}: {json.dumps(preview,ensure_ascii=False)}"
    analysis=data.get('analysis_result')
    if isinstance(analysis,dict) and analysis:
        return json.dumps(analysis,ensure_ascii=False)
    return None

def obs_text(tool,data):
    if tool=='dataset_profile_tool': return f"Dataset has {data.get('row_count',0)} rows and {data.get('column_count',0)} columns."
    if tool=='statistics_tool':
        if 'value' in data and data.get('metric'): return f"{data['metric']} = {data['value']}"
        if data.get('rows'): return f"Computed {len(data['rows'])} grouped rows for analysis."
    if tool=='visualization_tool': return 'Visualization generated successfully.'
    if tool=='python_analysis_tool': return data.get('summary') or 'Python analysis completed.'
    if tool=='sql_query_tool': return f"SQL query returned {len(data.get('rows',[]))} preview rows."
    if tool=='knowledge_tool': return data.get('message','Knowledge tool completed.')
    return 'Tool execution completed.'

def dataset_profile_tool(state,args,df):
    detailed=args.get('include_statistics',True)
    numeric=df.select_dtypes(include='number') if detailed else pd.DataFrame()
    finite=numeric.replace([float('inf'),float('-inf')],float('nan')) if detailed else numeric
    stats=finite.describe().round(2).astype(object).fillna('').to_dict() if detailed and not finite.empty else {}
    missing={c:int(v) for c,v in df.isna().sum().items() if int(v)>0} if detailed else None
    data={'row_count':int(len(df)),'column_count':int(len(df.columns)),'columns':list(df.columns),'dtypes':df.dtypes.astype(str).to_dict(),'missing_values':missing,'basic_statistics':safe_json(stats),'statistics_computed':detailed}
    return ToolResult('dataset_profile_tool',True,obs_text('dataset_profile_tool',data),data)

def statistics_tool(state,args,df):
    try:
        if 'analysis_spec' in args:
            if set(args)!={'analysis_spec'}:
                raise ValueError('Use analysis_spec without additional statistics arguments.')
            data=execute_analysis(args['analysis_spec'],df)
        else:
            # Retain the original tool interface for model decisions and clients.
            unknown=set(args)-{'operation','value_column','group_by','filters','sort','limit'}
            if unknown: raise ValueError('Unsupported statistics arguments: '+', '.join(sorted(unknown)))
            operation=(args.get('operation') or '').strip(); group_by=args.get('group_by'); value_col=args.get('value_column')
            if operation=='value_counts': group_by,value_col,operation=value_col,None,'count_rows'
            elif operation.startswith('groupby_'):
                operation=operation.removeprefix('groupby_')
                if operation=='count': operation='count_rows'; value_col=None
                if not group_by: raise ValueError('A grouping column is required.')
            spec={'operation':operation,'value_column':value_col,'group_by':group_by,'filters':args.get('filters',[])}
            data=execute_analysis(spec,df)
            if 'sort' in args or 'limit' in args:
                if group_by is None: raise ValueError('Sorting and limits require grouped rows.')
                direction=args.get('sort','desc')
                if direction not in {'asc','desc'}: raise ValueError('Sort must be asc or desc.')
                original_count=len(data['rows'])
                metric_column=data['metric_column']
                present=[row for row in data['rows'] if row[metric_column] is not None]
                missing=[row for row in data['rows'] if row[metric_column] is None]
                rows=sorted(present,key=lambda row:row[metric_column],reverse=direction=='desc')+missing
                if 'limit' in args:
                    limit=args['limit']
                    if isinstance(limit,bool) or not isinstance(limit,int) or limit<1: raise ValueError('Limit must be a positive integer.')
                    rows=rows[:limit]
                data['rows']=rows
                data['analysis_result']={'answer':{str(row[group_by]) if row[group_by] is not None else '(missing)':row[metric_column] for row in rows}}
                data['truncated']=len(rows)<original_count
    except (ValueError,TypeError,KeyError,OverflowError) as error:
        message=str(error)
        return ToolResult('statistics_tool',False,message,error=message)
    if getattr(state,'_sql',False):
        try:
            engine=os.getenv('INSIGHTBOT_ANALYTICS_SQL','sqlite')
            if engine not in ('sqlite','sqlserver'): raise ValueError('Invalid engine')
            data['sql']=verified_sql(data,df,analytics_connection if engine=='sqlserver' else None)
        except Exception:
            msg='SQL verification failed. Use a supported aggregate and check the dataset or run without SQL.'
            return ToolResult('statistics_tool',False,msg,error=msg)
    return ToolResult('statistics_tool',True,obs_text('statistics_tool',data),data)

def sql_query_tool(state,args,df):
    query=args.get('query'); ok,msg=validate_sql(query)
    if not ok: return ToolResult('sql_query_tool',False,msg,error=msg)
    conn=None
    try:
        conn=pymssql.connect(server=DB_SERVER,user=DB_USER,password=DB_PASSWORD,database=DB_NAME,port=DB_PORT,login_timeout=DB_CONNECT_TIMEOUT_SECONDS,timeout=DB_QUERY_TIMEOUT_SECONDS,encryption='require')
        if ENFORCE_DATABASE_PERMISSIONS: verify_database_permissions(conn)
        result_df=read_sql_bounded(query,conn)
        data={'rows':result_df.head(SQL_PREVIEW_ROWS).astype(str).to_dict(orient='records'),'row_count':int(len(result_df)),'columns':list(result_df.columns)}
        return ToolResult('sql_query_tool',True,obs_text('sql_query_tool',data),data)
    except ResourceLimitError as error:
        return ToolResult('sql_query_tool',False,str(error),error=str(error))
    except Exception:
        msg='Database query failed. Check connectivity and least-privilege configuration.'
        return ToolResult('sql_query_tool',False,msg,error=msg)
    finally:
        if conn is not None: conn.close()


def visualization_tool(state,args,df):
    rows=args.get('data'); chart_type=args.get('chart_type','bar')
    x_col=args.get('x'); y_col=args.get('y'); title=args.get('title') or state.user_goal
    def fail(message): return ToolResult('visualization_tool',False,message,error=message)
    if not isinstance(rows,list) or not rows: return fail('Visualization requires nonempty rows.')
    if len(rows)>MAX_CHART_ROWS: return fail('Chart exceeds the configured row limit; narrow the analysis.')
    if chart_type not in {'bar','line','pie'}: return fail('Unsupported chart type.')
    if not isinstance(title,str) or len(title)>500: return fail('Invalid chart title.')
    try:
        chart_df=pd.DataFrame(rows)
        if x_col not in chart_df.columns or y_col not in chart_df.columns: return fail('Visualization columns are missing.')
        labels=chart_df[x_col].astype(str).tolist()
        if any(len(label)>256 for label in labels): return fail('Chart label exceeds the 256-character limit.')
        values=pd.to_numeric(chart_df[y_col],errors='raise').to_numpy(dtype=float)
        if not all(math.isfinite(value) for value in values): return fail('Charts require finite numeric values.')
        if chart_type=='pie' and (any(value<0 for value in values) or sum(values)<=0):
            return fail('Pie charts require nonnegative values and a positive total.')
    except (ValueError,TypeError,KeyError): return fail('Invalid chart data.')
    if not plot_lock.acquire(timeout=1): return fail('Chart renderer is busy; retry later.')
    fig=None
    try:
        fig,ax=plt.subplots(figsize=(8,5))
        if chart_type=='bar': ax.bar(labels,values,color='#1f6d5b')
        elif chart_type=='line': ax.plot(labels,values,marker='o',color='#bc6c25')
        else: ax.pie(values,labels=labels,autopct='%1.1f%%')
        ax.set_title(title); ax.tick_params(axis='x',rotation=25); fig.tight_layout()
        buf=io.BytesIO(); fig.savefig(buf,format='png',bbox_inches='tight',dpi=100)
        charts=['data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode('ascii')]
        data={'chart_type':chart_type,'rows':chart_df.to_dict(orient='records'),'x':x_col,'y':y_col,'title':title}
        return ToolResult('visualization_tool',True,obs_text('visualization_tool',data),data,charts=charts)
    except (ValueError,TypeError,OverflowError): return fail('Chart rendering failed for these values.')
    finally:
        if fig is not None: plt.close(fig)
        plot_lock.release()


def python_analysis_tool(state,args,df):
    msg='Generated Python execution is disabled by security policy. Use a validated analysis plan.'
    return ToolResult('python_analysis_tool',False,msg,error=msg)


def structured_analysis_tool(state,args,df):
    started=time.monotonic()
    schema=json.dumps({c:str(dtype) for c,dtype in df.dtypes.items()},separators=(',',':'))
    feedback=''
    for attempt in range(2):
        spec,error=llm_client.build_analysis(state.user_goal,schema+feedback)
        if error or spec is None:
            msg=error or 'No valid analysis plan was produced.'
            return ToolResult('structured_analysis_tool',False,msg,error=msg)
        from semantic_plan import normalize_group
        spec=normalize_group(spec)
        # A dimension fixed to one value cannot add a breakdown to a scalar total.
        if (isinstance(spec,dict) and spec.get('group_by') and not spec.get('chart_type')
                and isinstance(spec.get('filters'),list)
                and re.search(r'\b(?:in total|overall|altogether|grand total|how many|number of)\b',state.user_goal,re.I)
                and not re.search(r'\b(?:by|each|per|breakdown|grouped|split)\b',state.user_goal,re.I)
                and any(isinstance(f,dict) and f.get('column')==spec['group_by'] and f.get('operator')=='eq'
                        for f in spec['filters'])):
            spec=dict(spec,group_by=None)
        problem=issue(state.user_goal,spec,df)
        if not problem:
            result=statistics_tool(state,{'analysis_spec':spec},df)
            result.tool_name='structured_analysis_tool'
            return result
        state.observations.append(dict(tool_name='semantic_validator',success=False,
            observation=problem,timestamp=now_iso()))
        if problem in ('invalid','unsupported') or attempt or time.monotonic()-started>=AGENT_DEADLINE_SECONDS:
            break
        feedback=' Correct your plan. '+problem
    msg='The plan did not match the question. Please clarify the metric, grouping and filters.'
    return ToolResult('structured_analysis_tool',False,msg,error=msg)

def knowledge_tool(state,args,df):
    msg='No project knowledge base is configured, so the knowledge tool is currently a safe stub.'
    return ToolResult('knowledge_tool',True,msg,{'available':False,'message':msg})

def report_tool(state,args,df):
    answer,error=llm_client.report(state)
    if error or not answer:
        for result in reversed(state.tool_results):
            summary=summarize_structured_data(result.get('data',{}))
            if summary:
                answer=summary
                break
        if not answer:
            answer='\n'.join([o.get('observation','') for o in state.observations if o.get('observation')][-4:]) or 'The analysis completed, but no report details were produced.'
    return ToolResult('report_tool',True,'Final report generated.',{'answer':answer})

def tool_registry():
    specs=[
        ToolSpec('dataset_profile_tool','Profile dataset schema, row counts, missing values, and descriptive statistics.',{'include_statistics':'Optional boolean; false inspects schema without full-dataset descriptive scans.'},['read_dataframe_metadata'],'Dataset profile metadata and sample rows.','Returns structured failure if profiling cannot complete.',dataset_profile_tool),
        ToolSpec('statistics_tool','Compute validated counts, mean, median, sum, min, max, groups and filters.',{'operation':'count_rows, count (nonmissing values), mean, median, sum, min or max; groupby_ prefix supported.','group_by':'Optional grouping column, including numeric years.','value_column':'Measure column; required except for count_rows.','filters':'Optional list of {column, operator: eq|ne|gt|ge|lt|le, value}. All conditions must hold.','sort':'Optional asc or desc by metric.','limit':'Optional positive row limit; omitted returns every group.','analysis_spec':'Alternatively use a complete validated plan with operation, value_column, group_by, filters, comparison and chart_type.'},['read_dataframe_values'],'Structured scalar metrics or grouped rows with the executed plan.','Returns failure for missing columns, invalid data or unsupported operations.',statistics_tool),
        ToolSpec('structured_analysis_tool','Compute an allowlisted calculation from a validated model JSON plan.',{},['read_dataframe_values'],'Validated calculation result.','Rejects unsupported plans; never executes generated code.',structured_analysis_tool),
        ToolSpec('sql_query_tool','Execute safe read-only SELECT queries against SQL Server.',{'query':'A single read-only SELECT statement.'},['read_database_select_only'],'Preview rows plus row count metadata.','Rejects non-SELECT or unsafe SQL before execution.',sql_query_tool),
        ToolSpec('visualization_tool','Render approved charts from structured rows returned by analysis tools.',{'chart_type':'bar, line, or pie.','data':'List of row objects.','x':'X-axis column.','y':'Y-axis column.','title':'Chart title.'},['render_matplotlib_chart'],'Base64-encoded chart images plus chart metadata.','Returns failure if chart data is missing or invalid.',visualization_tool),
        ToolSpec('report_tool','Generate a structured analytical final answer from validated observations.',{},['summarize_observations'],'Final user-facing report text.','Falls back to deterministic observation summary if LLM reporting is unavailable.',report_tool),
        ToolSpec('knowledge_tool','Lookup project-specific knowledge when a document source exists.',{'query':'Knowledge lookup query.'},['read_project_knowledge_stub'],'Knowledge lookup result or safe unavailable stub.','Returns a stub response when no knowledge source is configured.',knowledge_tool),
    ]
    return {s.name:s for s in specs}

TOOLS=tool_registry()

def snapshot_result(result):
    return {'tool_name':result.tool_name,'success':result.success,'observation':result.observation,'data':safe_json(result.data),'charts':result.charts,'error':result.error,'generated_code':result.generated_code,'attempts':result.attempts,'completed_at':result.completed_at}

def run_tool(state,tool_name,args,df):
    if not isinstance(tool_name,str) or not isinstance(args,dict):
        return ToolResult('agent',False,'Invalid tool request.',error='Invalid tool request.')
    spec=TOOLS.get(tool_name)
    if not spec: return ToolResult(tool_name,False,f'Unregistered tool requested: {tool_name}',error=f'Unregistered tool requested: {tool_name}')
    if set(args)-set(spec.allowed_arguments):
        return ToolResult(tool_name,False,'Unsupported tool arguments.',error='Unsupported tool arguments.')
    state.tool_calls.append({'tool_name':tool_name,'arguments':args,'started_at':now_iso(),'completed_at':None,'success':None,'error':None}); state.touch(); store_state(state)
    try: result=spec.handler(state,args,df)
    except (ValueError,TypeError,KeyError,OverflowError):
        result=ToolResult(tool_name,False,'Tool rejected invalid data or arguments.',error='Tool rejected invalid data or arguments.')
    state.tool_calls[-1].update({'completed_at':result.completed_at,'success':result.success,'error':result.error})
    state.tool_results.append(snapshot_result(result)); state.observations.append({'tool_name':tool_name,'observation':result.observation,'success':result.success,'timestamp':result.completed_at})
    if result.error: state.errors.append({'tool_name':tool_name,'error':result.error,'timestamp':result.completed_at})
    state.touch(); store_state(state); return result

def valid_decision(d):
    if not isinstance(d,dict): return False
    if not isinstance(d.get('action'),str) or d['action'] not in {'tool','replan','ask_user','final'}: return False
    if d.get('action')=='tool' and (not isinstance(d.get('tool_name'),str) or d['tool_name'] not in TOOLS): return False
    if 'arguments' in d and not isinstance(d.get('arguments',{}),dict): return False
    return True

def profile_answer_allowed(question):
    low=' '.join((question or '').lower().strip().rstrip('?.').split())
    low=re.sub(r'^(?:please )?(?:what is |show |calculate )?(?:the )?','',low)
    return bool(re.fullmatch(r'(?:how many (?:records|rows|students|orders|items|entries|columns)(?: are there)?|(?:row|column|record) count|dataset size)',low))

def has_reliable_answer(state):
    if (re.search(r'\b(chart|plot|graph|visualization)\b',state.user_goal,re.I) or (getattr(state,'_turn',{}).get('plan') or {}).get('chart_type')) and not any(r.get('success') and r.get('charts') for r in state.tool_results):
        return False
    for result in state.tool_results:
        if not result.get('success'):
            continue
        if result.get('tool_name') in {'statistics_tool','sql_query_tool','structured_analysis_tool'}:
            return True
        if result.get('tool_name')=='python_analysis_tool':
            data=result.get('data',{})
            if (data.get('summary') and data.get('summary')!='Python analysis completed successfully.') or data.get('rows') or data.get('analysis_result'):
                return True
        if result.get('tool_name')=='dataset_profile_tool' and profile_answer_allowed(state.user_goal):
            return True
    return False

def final_answer(state):
    if state.errors and not has_reliable_answer(state):
        return state.errors[-1].get('error','The agent could not complete the analysis safely.')
    for r in reversed(state.tool_results):
        if r.get('tool_name')=='report_tool' and r.get('data',{}).get('answer'): return r['data']['answer']
    for r in reversed(state.tool_results):
        if not r.get('success'): continue
        if r.get('tool_name') in {'statistics_tool','structured_analysis_tool'}:
            d=r.get('data',{})
            if d.get('no_data'): return f"{d.get('metric','Result')}: no matching numeric observations."
            if 'value' in d and d.get('metric'): return f"{d['metric']}: {d['value']}"
            if d.get('rows'):
                metric=d.get('metric') or 'Grouped result'
                return f"{metric}: {json.dumps(d['rows'],ensure_ascii=False)}"
        if r.get('tool_name')=='python_analysis_tool':
            summary=summarize_structured_data(r.get('data',{})) or r.get('data',{}).get('summary')
            if summary: return summary
        if r.get('tool_name')=='dataset_profile_tool' and r.get('data',{}).get('row_count') is not None and profile_answer_allowed(state.user_goal):
            return f"The dataset contains {r['data']['row_count']:,} rows and {r['data'].get('column_count',0)} columns."
    return state.errors[-1].get('error','The agent could not complete the analysis safely.') if state.errors else 'The agent completed its run, but no final answer was generated.'

def replan(state,reason,df):
    state.current_plan,state.plan_reasoning=create_plan(state.user_goal,df); state.observations.append({'tool_name':'agent','observation':f'Replanned: {reason}','success':True,'timestamp':now_iso()}); state.touch(); store_state(state)

def decide_next(state,df):
    if len(state.tool_calls)>=MAX_TOOL_CALLS: return {'action':'final','done':True,'reason':'Maximum tool calls reached.','final_answer':'The agent stopped after reaching the maximum number of tool calls.'}
    if len(state.completed_steps)>=MAX_AGENT_STEPS: return {'action':'final','done':True,'reason':'Maximum agent steps reached.','final_answer':'The agent stopped after reaching the maximum number of reasoning steps.'}
    if not state.tool_calls:
        detailed=False
        return {'action':'tool','tool_name':'dataset_profile_tool','arguments':{'include_statistics':detailed},'reason':'Inspect schema first; skip descriptive scans when a validated calculation or dataset-size query is sufficient.','done':False}
    last=state.tool_results[-1]
    if not last.get('success'):
        if getattr(state,'_sql',False) or last['tool_name'] in {'python_analysis_tool','structured_analysis_tool'}:
            return {'action':'final','done':True,'reason':'The model plan was rejected or unavailable.','final_answer':last.get('error') or 'Analysis plan failed.'}
        err=(last.get('error') or '').lower()
        if ('does not exist' in err or 'missing' in err) and not any(o.get('tool_name')=='dataset_profile_tool' for o in state.observations[-2:]): return {'action':'tool','tool_name':'dataset_profile_tool','arguments':{},'reason':'A missing-column style error was observed, so the agent is inspecting schema.','done':False}
        return {'action':'replan','done':False,'reason':'The last tool failed and requires replanning.'}
    requested_chart=(getattr(state,'_turn',{}).get('plan') or {}).get('chart_type')
    chart=infer_chart(state,('chart '+state.user_goal) if requested_chart else state.user_goal)
    if chart and not any(r.get('tool_name')=='visualization_tool' for r in state.tool_results): return {'action':'tool','tool_name':chart['tool_name'],'arguments':chart['arguments'],'reason':'The structured result is ready to be visualized.','done':False}
    if last['tool_name']=='dataset_profile_tool':
        turn=getattr(state,'_turn',{})
        if turn.get('ask'):
            return dict(action='ask_user',reason=turn['ask'])
        if turn.get('plan'):
            return dict(action='tool',tool_name='statistics_tool',arguments={'analysis_spec':turn['plan']})
        if profile_answer_allowed(state.user_goal) and not state._sql:
            return {'action':'final','done':True,'reason':'The profile fully answers an unfiltered dataset-size question.','final_answer':final_answer(state)}
        inferred=infer_action(state.user_goal,df)
        if inferred: return {'action':'tool','tool_name':inferred['tool_name'],'arguments':inferred['arguments'],'reason':'The agent selected the next tool from the current schema and question intent.','done':False}
        # No free-form model SQL. Only a validated analysis_spec can enter SQL mode.
        if not state._sql and re.search(r'\breport\b',state.user_goal,re.I):
            decision=llm_client.decide(state,list(TOOLS.values()),build_dataset_summary(df))
            if valid_decision(decision) and decision.get('tool_name')=='report_tool' and decision['action']=='tool':
                return decision
        return {'action':'tool','tool_name':'structured_analysis_tool','arguments':{},'reason':'No deterministic tool matched cleanly, so the agent is requesting a validated calculation plan.','done':False}
    if last['tool_name'] in {'statistics_tool','sql_query_tool','visualization_tool','structured_analysis_tool'}: return {'action':'final','done':True,'reason':'A sufficient answer was produced.','final_answer':final_answer(state)}
    if last['tool_name']=='report_tool': return {'action':'final','done':True,'reason':'Report tool completed the goal.','final_answer':last.get('data',{}).get('answer') or final_answer(state)}
    summary=build_dataset_summary(df); decision=llm_client.decide(state,list(TOOLS.values()),summary)
    return decision if decision and valid_decision(decision) else {'action':'final','done':True,'reason':'Fallback finalization.','final_answer':final_answer(state)}

@app.route('/agent/metrics')
def agent_metrics():
    return jsonify(observability.snapshot())


@observability.measured
def run_agent(question,df,prior=None):
    sql=bool(re.match(r'^sql\s*:',question,re.I))
    if sql: question=re.sub(r'^sql\s*:\s*','',question,flags=re.I)

    validate_dataset(df)
    started=time.monotonic()
    plan,reason=create_plan(question,df); state=AgentState(task_id=str(uuid.uuid4()),user_goal=question,current_plan=plan,plan_reasoning=reason); store_state(state)
    state._turn=resolve(question,df,prior)
    state._sql=sql
    for _ in range(MAX_AGENT_STEPS):
        if time.monotonic()-started>AGENT_DEADLINE_SECONDS:
            state.errors.append({'tool_name':'agent','error':'Analysis exceeded its cooperative time budget.','timestamp':now_iso()})
            state.status='failed'; state.final_answer='Analysis exceeded its cooperative time budget.'; break
        state.current_step=next((s for s in state.current_plan if s not in state.completed_steps),state.current_plan[-1] if state.current_plan else 'Answer the goal'); state.touch(); store_state(state)
        decision=decide_next(state,df)
        if not valid_decision(decision):
            state.errors.append({'tool_name':'agent','error':'Invalid agent decision format.','timestamp':now_iso()}); state.final_answer='The agent stopped because it produced an invalid internal decision.'; state.status='failed'; break
        action=decision['action']
        observability.decision(action,decision.get('tool_name'))
        if action=='tool':
            result=run_tool(state,decision['tool_name'],decision.get('arguments',{}),df); verdict=critic(result)
            state.observations.append({'tool_name':'critic','observation':verdict['reason'],'success':verdict['valid'],'timestamp':now_iso()})
            if verdict['valid']: state.completed_steps.append(state.current_step or decision['tool_name'])
            elif verdict['next_action'] in {'inspect_schema','retry_or_replan','replan'} and result.tool_name!='dataset_profile_tool': replan(state,verdict['reason'],df)
            state.touch(); store_state(state); continue
        if action=='replan': replan(state,decision.get('reason','Agent requested replanning.'),df); continue
        if action=='ask_user': state.status='waiting_for_user'; state.asked_user=True; state.final_answer=decision.get('reason','The agent needs clarification from the user.'); break
        if action=='final': state.final_answer=decision.get('final_answer') or final_answer(state); state.status='completed'; break
    if time.monotonic()-started>AGENT_DEADLINE_SECONDS:
        state.status='failed'; state.final_answer='Analysis exceeded its cooperative time budget.'
        if not state.errors or state.errors[-1].get('error')!=state.final_answer:
            state.errors.append({'tool_name':'agent','error':state.final_answer,'timestamp':now_iso()})
    if state.status=='running':
        state.final_answer=state.final_answer or final_answer(state)
        state.status='completed' if state.final_answer and has_reliable_answer(state) else 'failed'
    if state.status=='completed' and not has_reliable_answer(state):
        state.status='failed'
        state.final_answer=state.errors[-1].get('error') if state.errors else 'The agent could not produce a reliable answer.'
    state.completed_at=now_iso(); state.touch(); store_state(state); return state

def serialize_response(state):
    py=next((r for r in reversed(state.tool_results) if r.get('tool_name')=='python_analysis_tool'),None); charts=[]; tools=[]
    for r in state.tool_results:
        if r.get('tool_name') and r['tool_name'] not in tools: tools.append(r['tool_name'])
        charts.extend(r.get('charts',[]))
    payload={'success':state.status=='completed','task_id':state.task_id,'answer':state.final_answer,'output':state.final_answer,'status':state.status,'question':state.user_goal,'timestamp':state.completed_at or state.updated_at,'steps':state.current_plan,'completed_steps':state.completed_steps,'tools_used':tools,'observations':state.observations,'charts':charts,'images':charts,'errors':state.errors,'tool_calls':state.tool_calls,'tool_results':state.tool_results,'plan_reasoning':state.plan_reasoning,'trace_url':f'/agent/trace/{state.task_id}','task_url':f'/agent/task/{state.task_id}','code':py.get('generated_code') if py else None,'attempts':py.get('attempts',[]) if py else [],'final_attempt':len(py.get('attempts',[])) if py else 0}
    if state.status!='completed' and state.errors: payload['error']=state.errors[-1].get('error')
    return payload

@app.route('/')
def index(): return render_template('index.html')

@app.route('/status',methods=['GET'])
def status(): return jsonify(status_payload())

@app.route('/refresh-data',methods=['POST'])
def refresh_data():
    df,error=ensure_data_loaded(force_reload=True)
    if error: return jsonify({'success':False,'error':f'Failed to refresh data: {error}','timestamp':now_iso()}),500
    return jsonify({'success':True,'row_count':len(df),'column_count':len(df.columns),'last_loaded_at':last_loaded_at.isoformat() if last_loaded_at else None,'timestamp':now_iso()})

@app.route('/analyze',methods=['POST'])
def analyze():
    if not request.is_json: return jsonify(success=False,error='JSON content type is required.'),415
    payload=request.get_json(silent=True)
    if not isinstance(payload,dict) or set(payload)!={'question'}:
        return jsonify(success=False,error='Request must contain only a question field.'),400
    question,error=sanitize_prompt(payload['question'])
    if error: return jsonify(success=False,error=error),400
    if not acquire_analysis():
        response=jsonify(success=False,error='Analysis capacity is busy; retry later.')
        response.headers['Retry-After']='1'
        return response,503
    try:
        df,load_error=ensure_data_loaded()
        if load_error: return jsonify(success=False,error=load_error),503
        owner=g.identity['credential_id']
        token=request.headers.get('X-Insight-Context')
        try:
            previous=conversations.read(owner,df,token) if token else None
            state=run_agent(question,df,previous) if previous else run_agent(question,df)
        except LookupError as err:
            if not isinstance(err, (IndexError,KeyError)):
                return jsonify(success=False,error='Conversation expired or unavailable. Start a new conversation.'),409
            raise
        except ResourceLimitError as error: return jsonify(success=False,error=str(error)),422
        except ValueError: return jsonify(success=False,error='Dataset schema is invalid.'),422
        response=serialize_response(state)
        if state.status=='waiting_for_user':
            response['context']=conversations.save(owner,df,state._turn)
            response['choices']=list(df.columns)[:20] if not state._turn.get('pending',{}).get('field') else ['sum','average','median','min','max','count']
            return jsonify(response),200
        if response['success']:
            for result in reversed(state.tool_results):
                data=result.get('data') or {}
                if result.get('success') and data.get('analysis_spec'):
                    response['context']=conversations.save(owner,df,dict(plan=data['analysis_spec']))
                    if data.get('sql'): response['sql']=data['sql']
                    break
        return jsonify(response),200 if response['success'] else 422
    except sqlite3.Error:
        return jsonify(success=False,error='Local analysis storage unavailable.'),503
    finally:
        analysis_slots.release()


@app.route('/agent/run',methods=['POST'])
def agent_run(): return analyze()

@app.route('/agent/task/<task_id>',methods=['GET'])
def agent_task(task_id):
    with trace_lock: task=TASK_STORE.get(task_id)
    if not task or task.get('_owner')!=g.identity['credential_id']: return jsonify({'success':False,'error':'Task not found.','timestamp':now_iso()}),404
    return jsonify({'success':True,'task':{k:v for k,v in task.items() if k!='_owner'},'timestamp':now_iso()})

@app.route('/agent/trace/<task_id>',methods=['GET'])
def agent_trace(task_id):
    with trace_lock: task=TASK_STORE.get(task_id)
    if not task or task.get('_owner')!=g.identity['credential_id']: return jsonify({'success':False,'error':'Trace not found.','timestamp':now_iso()}),404
    return jsonify({'success':True,'task_id':task_id,'status':task.get('status'),'goal':task.get('user_goal'),'steps':task.get('current_plan'),'completed_steps':task.get('completed_steps'),'tool_calls':task.get('tool_calls'),'tool_results':task.get('tool_results'),'observations':task.get('observations'),'errors':task.get('errors'),'timestamp':now_iso()})

if __name__=='__main__':
    os.environ['MPLBACKEND']='Agg'; os.environ['DISPLAY']=''; app.run(debug=False,host='127.0.0.1',port=5000,threaded=True,use_reloader=False)










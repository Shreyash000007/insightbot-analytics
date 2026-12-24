"""Application-level budgets; OS/container limits remain a deployment concern."""
import os


class ResourceLimitError(ValueError):
    pass


def setting(name,default,minimum,maximum,kind=int):
    value=kind(os.getenv(name,str(default)))
    if not minimum<=value<=maximum:
        raise ValueError(f'{name} is outside its supported range.')
    return value


MAX_DATASET_ROWS=setting('MAX_DATASET_ROWS',500000,1,2000000)
MAX_DATASET_BYTES=setting('MAX_DATASET_BYTES',128*1024*1024,1024,512*1024*1024)
MAX_DATASET_COLUMNS=setting('MAX_DATASET_COLUMNS',256,1,1024)
MAX_RESULT_GROUPS=setting('MAX_RESULT_GROUPS',1000,1,10000)
MAX_CHART_ROWS=setting('MAX_CHART_ROWS',100,1,500)
MAX_PARALLEL_ANALYSES=setting('MAX_PARALLEL_ANALYSES',4,1,16)
MAX_TRACE_BYTES=setting('MAX_TRACE_BYTES',1024*1024,1024,4*1024*1024)
MAX_TRACE_STORE_BYTES=setting('MAX_TRACE_STORE_BYTES',8*1024*1024,1024,64*1024*1024)
AGENT_DEADLINE_SECONDS=setting('AGENT_DEADLINE_SECONDS',20,0.01,120,float)
DB_CONNECT_TIMEOUT_SECONDS=setting('DB_CONNECT_TIMEOUT_SECONDS',5,1,30)
DB_QUERY_TIMEOUT_SECONDS=setting('DB_QUERY_TIMEOUT_SECONDS',10,1,30)


def validate_dataset(df):
    if len(df)>MAX_DATASET_ROWS:
        raise ResourceLimitError(f'Dataset exceeds the {MAX_DATASET_ROWS} row limit; narrow the source dataset.')
    if len(df.columns)>MAX_DATASET_COLUMNS:
        raise ResourceLimitError('Dataset exceeds the configured column limit.')
    if not df.columns.is_unique or any(not isinstance(c,str) or len(c)>128 for c in df.columns):
        raise ValueError('Dataset requires unique string column names.')
    if int(df.memory_usage(index=True,deep=True).sum())>MAX_DATASET_BYTES:
        raise ResourceLimitError('Dataset exceeds the configured memory budget.')

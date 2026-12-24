"""Strict metadata-only connection test. No data rows are retrieved."""
import os,sys,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
os.environ.update(APP_ENV='production', DB_TRUST_SERVER_CERTIFICATE='false', DB_ENFORCE_LEAST_PRIVILEGE='true')
import data_analysis_ollama as app
from contextlib import closing
result=dict(strict=True,permission_check=False,schema=False,parameter_binding=False)
try:
    with closing(app.analytics_connection()) as conn, closing(conn.cursor()) as c:
        result['permission_check']=True
        c.execute('SELECT TOP (0) * FROM dbo.AnalyticsRecords')
        result['schema']=bool(c.description)
        c.execute('SELECT %s AS probe',(7,))
        result['parameter_binding']=c.fetchone()[0]==7
except Exception as exc:
    result['failure']=type(exc).__name__
    if exc.args and isinstance(exc.args[0],int):result['code']=exc.args[0]
print(json.dumps(result))
sys.exit(0 if all(result.values()) and 'failure' not in result else 1)

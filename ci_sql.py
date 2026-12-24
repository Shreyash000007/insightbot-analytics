"""Validate parameterized aggregates against a disposable SQL Server LocalDB instance."""
import os
import subprocess
from contextlib import closing
import pandas as pd
import pyodbc
from insight_sql import verified_sql

if os.getenv('GITHUB_ACTIONS') != 'true':
    raise SystemExit('Run in the isolated Windows CI job')
instance = 'InsightBotFixture'
subprocess.run(['sqllocaldb','create',instance,'-s'],check=True)
driver = next(d for d in reversed(pyodbc.drivers()) if d.startswith('ODBC Driver') and 'SQL Server' in d)
dsn = rf'Driver={{{driver}}};Server=(localdb)\{instance};Database=tempdb;Trusted_Connection=yes;Encrypt=no'
pyodbc.pooling = False

class FixtureCursor:
    def __init__(self, cursor):
        self.raw = cursor

    def execute(self, sql, params):
        # The deployed driver uses %s. ODBC uses ? for the same bound values.
        self.raw.execute(sql.replace('%s','?'), *params)

    def fetchmany(self, size):
        return self.raw.fetchmany(size)

    def close(self):
        self.raw.close()

class FixtureConnection:
    def __init__(self):
        self.db = pyodbc.connect(dsn, autocommit=True)

    def cursor(self):
        return FixtureCursor(self.db.cursor())

    def close(self):
        self.db.close()

try:
    with closing(pyodbc.connect(dsn,autocommit=True)) as db:
        db.execute('CREATE TABLE dbo.AnalyticsRecords (Score int, Team varchar(10))')
        db.execute("INSERT INTO dbo.AnalyticsRecords VALUES (4,'A'),(7,'A'),(10,'B')")
    df = pd.DataFrame(dict(Score=[4,7,10],Team=['A','A','B']))
    for op,gold in [('mean',5.5),('sum',11),('min',4),('max',7),('count',2)]:
        spec=dict(operation=op,value_column='Score',filters=[dict(column='Team',operator='eq',value='A')])
        assert verified_sql(dict(analysis_spec=spec,analysis_result=dict(answer=gold)),df,FixtureConnection)['verified']
    print('Five parameterized SQL Server comparisons passed')
finally:
    subprocess.run(['sqllocaldb','stop',instance,'-k'],check=True)
    subprocess.run(['sqllocaldb','delete',instance],check=True)

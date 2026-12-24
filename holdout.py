"""Post-freeze synthetic evaluation. Expected results come from independent SQLite queries."""
import json,random,sqlite3,time,statistics,math,sys
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import data_analysis_ollama as app

schemas=['Mileage Garage','Premium Branch','Rainfall Basin','Duration Platform','Tonnage Harbor','Yield Orchard','Bookings Property','Wattage Circuit','Defects Factory','Pages Publisher']
rng=random.Random(703191)
rows=[]
with patch.object(app.llm_client,'_call',side_effect=AssertionError('provider blocked')),patch.object(app.pymssql,'connect',side_effect=AssertionError('database blocked')):
    for schema in schemas:
        col,dim=schema.split()
        data=[(rng.randrange(1,120),['Oak','Pine','Elm'][i%3],2020+i%4) for i in range(72)]
        df=pd.DataFrame(data,columns=[col,dim,'Year'])
        db=sqlite3.connect(':memory:')
        db.execute('create table samples (v integer, category text, y integer)')
        db.executemany('insert into samples values(?,?,?)',data)
        for label,fn in [('Total','sum'),('Average','avg'),('Minimum','min'),('Maximum','max')]:
            t=rng.randint(25,70)
            for template,where in [
                ('{l} {v}',''),('{l} {v} by {g}',' group by category'),
                ('{l} {v} where {g} = Elm'," where category='Elm'"),
                ('{l} {v} in the Pine {g}'," where category='Pine'"),
                ('{l} {v} during 2021',' where y=2021'),
                ('{l} {v} for Oak in 2022'," where category='Oak' and y=2022"),
                ('{l} {v} where {v} > {t}',f' where v>{t}'),
                ('{l} {v} where {v} <= {t}',f' where v<={t}'),
                ('{l} {v} by {g} where Year = 2023',' where y=2023 group by category'),
                ('{l} {v} for Pine'," where category='Pine'")]:
                q=template.format(l=label,v=col,g=dim,t=t)
                grouped='group by' in where
                sql='select '+('category,' if grouped else '')+fn+'(v) from samples'+where
                gold=dict(db.execute(sql)) if grouped else db.execute(sql).fetchone()[0]
                start=time.perf_counter()
                actual=None
                try:
                    state=app.run_agent(q,df)
                    status=state.status
                    if status=='completed':actual=state.tool_results[-1]['data']['analysis_result']['answer']
                except Exception as err:status=type(err).__name__
                def equal(a,b):
                    if isinstance(b,dict):return isinstance(a,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in b)
                    return a==b or isinstance(a,(float,int)) and math.isclose(a,b,rel_tol=1e-10)
                rows.append(dict(question=q,expected=gold,actual=actual,correct=status=='completed' and equal(actual,gold),status=status,ms=1000*(time.perf_counter()-start)))
        db.close()
assert len(set(r['question'] for r in rows))==400
assert not app.llm_client.events
times=sorted(r['ms'] for r in rows)
summary=dict(n=len(rows),correct=sum(r['correct'] for r in rows),median=statistics.median(times),p95=times[379],tokens=0)
print(summary)
Path(sys.argv[1]).write_text(json.dumps(dict(summary=summary,rows=rows)))


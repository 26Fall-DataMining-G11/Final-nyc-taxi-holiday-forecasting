import sys, io, urllib.request, pyarrow.parquet as pq, pandas as pd, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from pqmeta_cls import HF
u='https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-12.parquet'
t=pq.ParquetFile(io.BufferedReader(HF(u),buffer_size=8<<20)).read(columns=['tpep_pickup_datetime','PULocationID']).to_pandas()
z=pd.read_csv(io.BytesIO(urllib.request.urlopen('https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv').read()))
man=z[z.Borough=='Manhattan'].set_index('LocationID').Zone
t=t[t.PULocationID.isin(man.index)]
t['t']=t.tpep_pickup_datetime.dt.floor('h')
t=t[(t.t>='2024-12-01')&(t.t<'2025-01-01')]
g=t.groupby(['t','PULocationID']).size().unstack(fill_value=0).reindex(columns=man.index,fill_value=0)
g=g.reindex(pd.date_range('2024-12-01','2024-12-31 23:00',freq='h'),fill_value=0)
def cov(day,ref,k=14):
    r=[]
    for h in range(24):
        a=g.loc[pd.Timestamp(f'2024-12-{day:02d}')+pd.Timedelta(hours=h)]
        p=g.loc[pd.Timestamp(f'2024-12-{ref:02d}')+pd.Timedelta(hours=h)]
        if a.sum()==0: continue
        top=p.sort_values(ascending=False,kind='stable').index[:k]
        r.append((a[top].sum()/a.sum(), a.sort_values(ascending=False).iloc[:k].sum()/a.sum()))
    r=np.array(r); return r[:,0].mean(), r[:,1].mean()
print('day ref  cov(上週同期top14)  oracle  loss(pp)')
for d,rf in [(10,3),(11,4),(17,10),(18,11),(24,17),(25,18)]:
    c,o=cov(d,rf); print(d,rf,round(100*c,1),round(100*o,1),round(100*(o-c),1))
def share(day):
    s=g[g.index.date==pd.Timestamp(f'2024-12-{day:02d}').date()].sum(); return s/s.sum(), s
from scipy.stats import spearmanr
for d,rf in [(18,11),(25,18),(24,17)]:
    a,_=share(d); b,_=share(rf); print(f'Spearman share 12/{d} vs 12/{rf}:', round(spearmanr(a,b)[0],3))
a,sa=share(25); b,sb=share(18)
df=pd.DataFrame({'zone':man,'share25':a*100,'share18':b*100,'trips25':sa,'trips18':sb}); df['ratio']=df.trips25/df.trips18.replace(0,np.nan)
df=df[df.trips18>=300]
print('\n12/25 vs 12/18 量保留比例 最高:'); print(df.sort_values('ratio',ascending=False).head(8)[['zone','trips18','trips25','ratio']].round(2).to_string())
print('\n最低:'); print(df.sort_values('ratio').head(8)[['zone','trips18','trips25','ratio']].round(2).to_string())
print('\nTop14 overlap (全日量) 12/25 vs 12/18:', len(set(sa.nlargest(14).index)&set(sb.nlargest(14).index)))

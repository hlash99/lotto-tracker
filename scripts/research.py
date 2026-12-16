"""Exploratory replays and a separate, prospective ledger. Run from scripts/update.py."""
import csv, hashlib, json, math
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
from math import comb
import numpy as np
from scipy.stats import hypergeom

GAMES = {
    'powerball': ('drawn_order',69,26,(0,2,5),'2015-10-07'),
    'superlotto': ('superlotto_results',47,27,(2,5),'2011-08-31'),
    'megamillions': ('ca_prizes_megamillions',70,24,(1,4),'2025-04-08'),
    'fantasy5': ('ca_prizes_fantasy5',39,0,tuple(range(7)),'2020-01-01')
}
PACIFIC = ZoneInfo('America/Los_Angeles')
RULES = ['Recent 30','Cold 30','Same weekday','Long run','Recent pairs','Previous draw','Avoid birthdays']
# One five-number set per rule. No tuning or model changes in this ledger.
VERSION = 'v1'
TILTS = np.array([1.10,1.25,1.5,2.0])
LIMIT = 100 * len(GAMES) * len(RULES)

def read(data, name):
    with (data / (name+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))

def balls(r):
    prefix='d' if 'd1' in r else 'n'
    return [int(r[prefix+str(i)]) for i in range(1,6)]

def history(data, key):
    name,n,_,days,start=GAMES[key]
    rows=[(date.fromisoformat(r['draw_date']),balls(r)) for r in read(data,name) if r['draw_date']>=start]
    assert len(rows)>40 and all(len(set(b))==5 and min(b)>=1 and max(b)<=n for d,b in rows)
    assert all(a[0]<b[0] for a,b in zip(rows,rows[1:]))
    return rows

def payout(data,key,n,live_dates):
    # Uniform ticket conditional on <=floor(5*31/N) numbers <=31.
    # Given exactly four matches, there are 5 equally likely omissions and
    # N-5 equally likely replacements. Integrate over both, not just the draw.
    cap=155//n
    def weight(k):
        return (k*((31-k)*(k<=cap)+(n-5-31+k)*(k-1<=cap))+
                (5-k)*((31-k)*(k+1<=cap)+(n-5-31+k)*(k<=cap)))/(5*(n-5))
    records=[r for r in read(data,'ca_prizes_'+key) if r['draw_date']>=GAMES[key][-1] and int(r['a4'] or 0)>0]
    w=np.array([weight(sum(i<=31 for i in balls(r))) for r in records])
    y=np.array([int(r['a4']) for r in records],float)
    def delta(a,b):
        return (a*b).sum(axis=-1)/a.sum(axis=-1)-b.mean(axis=-1)
    rng=np.random.default_rng(1931)
    # Resample whole weeks, keeping draw-level ticket weights and payouts paired.
    weeks=[date.fromisoformat(r['draw_date']).toordinal()//7 for r in records]
    _,ix=np.unique(weeks,return_inverse=True)
    a=np.array([np.bincount(ix,weights=v) for v in (w*y,w,y,np.ones(len(y)))])
    samp=rng.integers(len(a[0]),size=(5000,len(a[0])))
    wy,ws,ys,ns=a[:,samp].sum(axis=2)
    ci=np.quantile(wy/ws-ys/ns,[.00625,.99375])
    future=np.array([r['draw_date'] in live_dates for r in records])
    trial=dict(n=int(future.sum()),delta=None)
    if w[future].sum()>0:
        trial['delta']=round(float(delta(w[future],y[future])),2)
    return dict(forward=trial,cap=cap,draws=len(y),first=records[0]['draw_date'],last=records[-1]['draw_date'],
                base=round(float(y.mean()),2),screen=round(float(np.average(y,weights=w)),2),
                interval=[round(float(v),2) for v in ci],
                halves=[round(float(delta(a,b)),2) for a,b in zip(np.array_split(w,2),np.array_split(y,2))],
                cents=round(float(delta(w,y))*comb(5,4)*(n-5)/comb(n,5)*
                            (1-1/GAMES[key][2] if GAMES[key][2] else 1)*100,4))

def predict(key,rows,target):
    n=GAMES[key][1]
    x=np.zeros((len(rows),n),dtype=np.int32)
    x[np.arange(len(rows))[:,None],np.array([b for d,b in rows])-1]=1
    weekday=np.array([d.weekday() for d,b in rows])
    labels=np.arange(1,n+1)
    for t in range(40,len(rows)+1):
        day=rows[t][0] if t<len(rows) else target
        old=x[:t]
        recent=old[-30:].sum(axis=0)
        sub=old[-100:]
        pairs=sub.T @ (sub @ old[-1])-sub.sum(axis=0)*old[-1]
        scores=[recent,-recent,old[weekday[:t]==day.weekday()].sum(axis=0),
                old.sum(axis=0),pairs,old[-1],(labels>31).astype(int)]
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256((VERSION+key+day.isoformat()).encode()).digest()[:8],'big'))
        picks=[sorted(labels[np.lexsort((rng.random(n),-s))[:5]].tolist()) for s in scores]
        yield day,picks

def evidence(n,hits,count):
    # Mixture likelihood ratio for repeated looks, valid under fair independent draws.
    pmf=hypergeom.pmf(np.arange(6),n,5,5)
    norm=(TILTS[:,None]**np.arange(6))@pmf
    logs=hits*np.log(TILTS)-count*np.log(norm)
    return float(np.exp(np.minimum(logs,700)).mean())

def evaluate(data,key,now,ledger):
    _,n,_,days,_=GAMES[key]
    rows=history(data,key)
    bydate={str(d):set(b) for d,b in rows}
    target=now.date()
    while target.weekday() not in days or (target==now.date() and now.hour>=17) or target<=rows[-1][0]:
        target+=timedelta(days=1)
    replay=np.zeros(len(RULES),int)
    for day,picks in predict(key,rows,target):
        if day==target: break
        replay+=[len(set(b)&bydate[str(day)]) for b in picks]
    records=ledger.setdefault(key,{})
    records.setdefault(str(target),dict(made=now.isoformat(),through=str(rows[-1][0]),sets=picks))
    if not GAMES[key][2] and "screened" not in records[str(target)]:
        # Uniform 5-set conditional on at least two numbers above 31.
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(
            (VERSION+"payout"+str(target)).encode()).digest()[:8],"big"))
        while True:
            candidate=sorted(rng.choice(np.arange(1,n+1),5,replace=False).tolist())
            if sum(i<=31 for i in candidate)<=155//n:
                records[str(target)]["screened"]=candidate
                break
    scored=[]
    for d,record in sorted(records.items()):
        if d in bydate:
            made=datetime.fromisoformat(record['made']).astimezone(PACIFIC)
            assert record['through']<d and (str(made.date())<d or (str(made.date())==d and made.hour<17))
            assert len(record['sets'])==len(RULES) and all(len(set(b))==len(b)==5 and min(b)>0 and max(b)<=n for b in record['sets'])
            scored.append([len(set(b)&bydate[d]) for b in record['sets']])
    totals=np.sum(scored,axis=0,dtype=int) if scored else np.zeros(len(RULES),int)
    m=len(rows)-40
    null=np.array([1.])
    pmf=hypergeom.pmf(np.arange(6),n,5,5)
    for _ in range(m):
        null=np.convolve(null,pmf)
    # Reconstruct the four-match payout comparison only for draws scored
    # after forecasts were frozen. Ignore historical replays in this block.
    live_dates={d for d in records if d in bydate}
    pay=payout(data,key,n,live_dates)
    
    return dict(screened=records[str(target)].get("screened"),next=str(target),through=str(rows[-1][0]),back=m,expected=round(m*25/n,2),
                live=len(scored),liveExpected=round(len(scored)*25/n,2),payout=pay,
                models=[dict(rule=r,back=int(replay[i]),adjusted=round(min(1.,float(null[replay[i]:].sum())*len(GAMES)*len(RULES)),6),hits=int(totals[i]),
                    e=round(evidence(n,int(totals[i]),len(scored)),6),pick=records[str(target)]['sets'][i])
                    for i,r in enumerate(RULES)])

def refresh(data,now=None):
    now=(now or datetime.now(PACIFIC)).astimezone(PACIFIC).replace(microsecond=0)
    ledger_file=data/('forecast_'+VERSION+'.json')
    ledger=json.loads(ledger_file.read_text()) if ledger_file.exists() else {}
    summary=dict(version=VERSION,limit=LIMIT,games={})
    for key in GAMES:
        summary['games'][key]=evaluate(data,key,now,ledger)
    for path,obj in [(ledger_file,ledger),(data/'research.json',summary)]:
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(obj,indent=1,sort_keys=True)+'\n')
        tmp.replace(path)
    return summary

if __name__=='__main__':
    refresh(Path(__file__).resolve().parents[1]/'data')

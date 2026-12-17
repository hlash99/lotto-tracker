"""Fixed online mixture. Predict the full set before using each outcome.
Only read inputs available up to the draw. No model selection on replay scores.
"""
from datetime import date, datetime, timedelta
from math import comb
import json
from pathlib import Path
import numpy as np
from scipy.stats import hypergeom
from research import GAMES, PACIFIC, read, balls, evidence

WARM = 40
VERSION = 'mix1'
# Each alternative has a positive and negative direction. Weight on the fair
# model provides shrinkage. Fixed share lets the model forget regime changes.
FEATURES = ('short','month','long','weekday','gap','previous','transition','pair')
PRIOR = np.array([.5]+[.25/len(FEATURES)]*(2*len(FEATURES)))

def load(data,key):
    src,n,s,days,start=GAMES[key]
    raw=read(data,src)
    if key in ('fantasy5','megamillions'):
        # Prefer official rows if the California API ever expands its history.
        official={r['draw_date']:r for r in raw}
        combined={r['draw_date']:r for r in read(data,key+'_archive')}
        combined.update(official)
        raw=[combined[d] for d in sorted(combined)]
    rows=[]
    for r in raw:
        if r['draw_date']<start and key!='fantasy5': continue
        d=date.fromisoformat(r['draw_date'])
        a=balls(r)
        b=int(r.get('powerball') or r.get('mega') or r.get('special') or 0)
        if not (len(set(a))==5 and 1<=min(a)<=max(a)<=n and
                (1<=b<=s if s else b==0) and (not rows or rows[-1][0]<d)):
            raise ValueError((key,d))
        rows.append((d,a,b))
    return rows

def distribution(w,m):
    """Probability of unordered subset A is product(w[A])/e_m(w).
    e_m is the elementary symmetric polynomial. Inclusion probabilities come
    from deleting one factor in that polynomial. m=1 covers bonus balls.
    """
    if m==1:
        z=w.sum(axis=1)
        return w/z[:,None],z
    e=[np.ones(len(w))]
    power=[]
    a=w
    for i in range(1,m+1):
        power.append(a.sum(axis=1))
        e.append(sum((-1)**j*power[j]*e[i-1-j] for j in range(i))/i)
        a=a*w
    excl=np.ones_like(w)
    for i in range(1,m): excl=e[i][:,None]-w*excl
    return w*excl/e[m][:,None],e[m]

def replay(rows,target,n,bonus=False):
    m=1 if bonus else 5
    x=np.zeros((len(rows),n))
    for i,(_,a,b) in enumerate(rows): x[i,np.array([b] if bonus else a)-1]=1
    weekday=np.zeros((7,n)); last=np.full(n,-1); transitions=np.zeros((n,n))
    together=np.zeros((n,n)); cum=np.vstack((np.zeros(n),x.cumsum(axis=0)))
    post=PRIOR.copy()
    score=[]
    for t in range(len(rows)+1):
        d=target if t==len(rows) else rows[t][0]
        if t>=WARM:
            prev=x[t-1]
            features=np.stack([cum[t]-cum[t-7],cum[t]-cum[t-30],cum[t],
                weekday[d.weekday()],np.log(t-last),prev,prev@transitions,
                prev@together if m>1 else x[t-2]])
            centered=features-features.mean(axis=1,keepdims=True)
            scales=np.sqrt((centered*centered).mean(axis=1,keepdims=True))
            eta=np.clip(centered/np.maximum(scales,1e-9),-3,3)*.12
            w=np.vstack((np.ones(n),np.exp(eta),np.exp(-eta)))
            q,z=distribution(w,m)
            prob=post@q
            if t==len(rows): return np.array(score),prob
            # Proper scoring rule on number inclusion. Positive = beats uniform.
            truth=x[t]
            gain=(((truth-m/n)**2)-((truth-prob)**2)).sum()
            ratio=w[:,truth==1].prod(axis=1)*comb(n,m)/z
            predictive=post@ratio
            hits=truth[np.argsort(-prob,kind='stable')[:m]].sum()
            score.append((gain,hits,np.log(predictive)))
            post=.98*post*ratio/predictive+.02*PRIOR
        weekday[d.weekday()]+=x[t]
        last[x[t]==1]=t
        if t: transitions+=np.outer(x[t-1],x[t])
        together+=np.outer(x[t],x[t])-np.diag(x[t])

def ties(rows):
    # Exact distribution across independent uniform choices at the cutoff.
    dist=np.array([1.]);fixed=0;ambiguous=0
    for t in range(WARM,len(rows)):
        counts=np.bincount([v for _,a,_ in rows[t-30:t] for v in a],minlength=40)[1:]
        cutoff=np.partition(counts,4)[4]
        actual=counts[np.array(rows[t][1])-1]
        fixed+=int((actual<cutoff).sum())
        pool=int((counts==cutoff).sum()); slots=5-int((counts<cutoff).sum())
        successes=int((actual==cutoff).sum())
        if slots==pool: fixed+=successes
        elif successes:
            ambiguous+=1
            dist=np.convolve(dist,hypergeom.pmf(np.arange(min(slots,successes)+1),pool,successes,slots))
        else: ambiguous+=1
    dist/=dist.sum()
    return dict(count=len(rows)-WARM,tied=ambiguous,mean=round(float(dist@np.arange(len(dist)))+fixed,2),
                expected=round((len(rows)-WARM)*25/39,2),
                interval=(np.searchsorted(dist.cumsum(),[.025,.975])+fixed).tolist(),
                tail=round(float(dist[max(0,123-fixed):].sum()),6))

def summary(rows,n,bonus,target):
    scores,p=replay(rows,target,n,bonus)
    m=1 if bonus else 5
    base=m*(1-m/n)
    pick=sorted((np.argsort(-p,kind='stable')[:m]+1).tolist())
    mass=np.array([1.])
    pmf=hypergeom.pmf(np.arange(m+1),n,m,m)
    for _ in scores:
        mass=np.convolve(mass,pmf)
    tail=float(mass[int(scores[:,1].sum()):].sum())
    return dict(count=len(scores),p=round(min(1.,tail),6),gain=round(100*float(scores[:,0].mean())/base,6),
                hits=int(scores[:,1].sum()),expected=round(len(scores)*m*m/n,2),
                logRatio=round(float(scores[:,2].sum()),3),
                halves=[round(100*float(a[:,0].mean())/base,5) for a in np.array_split(scores,2)]),dict(
                pick=pick,prob=p.round(12).tolist())

def evaluate(data,key,now,book):
    rows=load(data,key)
    _,n,s,days,_=GAMES[key]
    target=now.date()
    while target.weekday() not in days or (target==now.date() and now.hour>=17) or target<=rows[-1][0]:
        target+=timedelta(days=1)
    back,main=summary(rows,n,False,target)
    special,extra=summary(rows,s,True,target) if s else (None,None)
    forecasts=book.setdefault(key,{})
    current=forecasts.setdefault(str(target),dict(made=now.isoformat(),through=str(rows[-1][0]),main=main,extra=extra))
    outcomes={str(d):(a,b) for d,a,b in rows}
    live=[]
    for d,f in sorted(forecasts.items()):
        if d not in outcomes: continue
        made=datetime.fromisoformat(f['made']).astimezone(PACIFIC)
        if not (f['through']<d and (str(made.date())<d or (str(made.date())==d and made.hour<17))):
            raise ValueError('Late forecast')
        a,b=outcomes[d]; hits=len(set(a)&set(f['main']['pick']))
        gains=[]
        for fld,size,actual in [('main',n,a),('extra',s,[b])]:
            if not size: continue
            pred=np.array(f[fld]['prob'])
            if len(pred)!=size or abs(sum(pred)-len(actual))>1e-7 or not np.all((pred>=0)&(pred<=1)):
                raise ValueError('Invalid forecast')
            truth=np.isin(np.arange(1,size+1),actual)
            gains.append(float(1-((truth-pred)**2).sum()/(len(actual)*(1-len(actual)/size))))
        live.append(dict(day=d,hit=hits,bonus=int(b in f['extra']['pick']) if s else 0,gain=gains))
    total=sum(v['hit'] for v in live)
    count=len(live)
    return dict(target=str(target),last=str(rows[-1][0]),first=str(rows[WARM][0]),back=back,special=special,
        live=count,hits=total,expected=round(count*25/n,2),bonus=sum(v['bonus'] for v in live),
        bonusExpected=round(count/s,2) if s else None,latest=live[-1] if live else None,
        gains=(np.mean([v['gain'] for v in live],axis=0)*100).round(5).tolist() if live else [],
        evidence=round(evidence(n,total,count),6),ticket=current)

def refresh(data,now=None):
    now=(now or datetime.now(PACIFIC)).astimezone(PACIFIC).replace(microsecond=0)
    path=data/(VERSION+'.json')
    book=json.loads(path.read_text()) if path.exists() else {}
    games={k:evaluate(data,k,now,book) for k in GAMES}
    f5=load(data,'fantasy5')
    recent=ties([r for r in f5 if '2026-06-09'<=str(r[0])<='2026-12-15'])
    before=ties([r for r in f5 if str(r[0])<'2026-06-09'])
    report=dict(games=games,version=VERSION,recent=recent,before=before)
    for dst,obj in [(path,book),(data/'probability.json',report)]:
        tmp=dst.with_suffix('.tmp')
        tmp.write_text(json.dumps(obj,sort_keys=True,indent=1)+'\n')
        tmp.replace(dst)
    return report

if __name__=='__main__':
    refresh(Path(__file__).resolve().parents[1]/'data')

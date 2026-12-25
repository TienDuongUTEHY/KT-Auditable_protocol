import sys
from lib import *
import json
rows=[]
def norm(e): return {(a,b):(c,round(w,9)) for a,b,c,w in zip(e.src,e.dst,e['count'],e.weight)}
for ds in DS:
  for f in range(3):
    tr,va,te=load(ds,f); ho=pd.concat([va,te]); L=np.array(sorted(ho.learner_id.unique())); rng=np.random.default_rng(2026+f)
    clean=norm(eco_for(ds,tr)); S=set(tr.skill_id)
    again=norm(eco_for(ds,tr)); base_fail=again!=clean
    o0,G0=epre(tr); P0=set(G0.edges())
    for frac in ('1 learner',.01,.1,1.):
        k=1 if frac=='1 learner' else max(1,int(round(len(L)*frac))); 
        for rep in range(1 if frac==1. else 20):
            pick=rng.choice(L,k,replace=False); D=pd.concat([tr,ho[ho.learner_id.isin(pick)]])
            c=norm(eco_for(ds,D)); struct=len(set(c)^set(clean)); alt=sum(1 for e in c if clean.get(e)!=c[e]); 
            # rebuild test: any archived edge whose support/weight cannot be reproduced from train
            nod={s for e in c for s in e}
            rows.append(dict(ds=ds,fold=f,frac=str(frac),k=k,rebuild=c!=clean,support=any(clean.get(e,(None,))[0]!=c[e][0] for e in c),struct=struct,edges=len(c),altered=alt,archived_check=not nod<=S,epre=len(set(epre(D)[1].edges())^P0)>0 if rep<3 else None,clean_false_alarm=base_fail))
r=pd.DataFrame(rows); r.to_csv('inject.csv',index=False)
g=r.groupby(['ds','frac'],sort=False).agg(trials=('rebuild','size'),rebuild=('rebuild','sum'),support=('support','sum'),old=('archived_check','sum'),struct=('struct','mean'),alt=('altered','mean'),edges=('edges','mean'),epre=('epre','sum'),epren=('epre','count'),fa=('clean_false_alarm','sum'))
print(g.to_string())

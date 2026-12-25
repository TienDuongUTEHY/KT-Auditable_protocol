"""Executable audit: rebuilds every graph from its training fold and compares it with the archived graph.
Usage: python audit.py   (paths are set in lib.py)"""

from lib import *
import os
for ds in DS:
  for f in range(3):
    tr,va,te=load(ds,f); L=[set(x.learner_id) for x in(tr,va,te)]; S=[set(x.skill_id) for x in(tr,va,te)]
    I=[set(x.interaction_id) for x in (tr,va,te)]
    print(ds,f,'n',len(tr),len(va),len(te),'learner overlap',len(L[0]&L[1]),len(L[0]&L[2]),len(L[1]&L[2]),'inter overlap',len(I[0]&(I[1]|I[2])),'dup ids',len(tr)-len(I[0]),
      'skills tr/va/te',*map(len,S),'full',len(S[0]|S[1]|S[2]),'te-tr',len(S[2]-S[0]),'va-tr',len(S[1]-S[0]),'cold inter',int((~te.skill_id.isin(S[0])).sum()))
    t0=te.timestamp.min(); print('   time tr',tr.timestamp.min(),tr.timestamp.median(),tr.timestamp.max(),'te',t0,te.timestamp.max(),'frac train after test start %.3f'%(tr.timestamp>=t0).mean(),'after test median %.3f'%(tr.timestamp>te.timestamp.median()).mean(),'q/skill>1:',int((tr.drop_duplicates(['question_id','skill_id']).question_id.value_counts()>1).sum()))
    s,G=epre(tr); chain=G.number_of_edges()==len(s)-1 and max(dict(G.out_degree()).values())==1 and max(dict(G.in_degree()).values())==1
    p=f'{R}archived/graphs/{ds}/fold_{f}/'
    if ds=='assist2012': p=f'{R}archived/graphs/{ds}/fold_{f}/'
    msg=''
    if os.path.exists(p+'Epre_edges.csv'):
        a=pd.read_csv(p+'Epre_edges.csv'); k=(lambda x:str(int(float(x)))) if ds!='junyi' else str
        A={(k(u),k(v)) for u,v in zip(a.src,a.dst)}; B={(k(u),k(v)) for u,v in G.edges()}; 
        out=Counter(u for u,_ in A); inn=Counter(v for _,v in A)
        msg=f'archived Epre {len(A)} same {len(A&B)}; archived is chain {max(out.values())==1 and max(inn.values())==1 and len(set(out)|set(inn))==len(A)+1}'
        e=pd.read_csv(p+'Eco_edges.csv'); r=eco_for(ds,tr)
        E1={(min(u,v),max(u,v)):w for u,v,w in zip(e.src,e.dst,e.weight)}; E2={(min(u,v),max(u,v)):w for u,v,w in zip(r.src,r.dst,r.weight)}
        c=set(E1)&set(E2); msg+=f' | Eco arch {len(E1)} rebuilt {len(E2)} common {len(c)} maxdw {max(abs(E1[x]-E2[x]) for x in c):.2e}'
        sm=pd.read_csv(p+'Esim_edges.csv') if os.path.exists(p+'Esim_edges.csv') else pd.DataFrame(columns=['src','dst']); r2=esim(tr); K=lambda d:{(min(float(u),float(v)),max(float(u),float(v))) for u,v in zip(d.src,d.dst)} if len(d) else set()
        msg+=f' | Esim arch {len(sm)} rebuilt {len(r2)} common {len(K(sm)&K(r2))}'
    else: msg=f'Eco rebuilt {len(eco_for(ds,tr))} Esim {len(esim(tr))}'
    print('   Epre edges',G.number_of_edges(),'nodes',len(s),'chain',chain,msg,flush=True)

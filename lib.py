import numpy as np,pandas as pd,networkx as nx
from collections import defaultdict,Counter
import os
R=os.environ.get('LCMRSG_ROOT','../')  # folder that contains data/processed and archived/
DS=['assist2012','junyi','kdd2010']
def load(ds,f):
    return [pd.read_csv(f'{R}data/processed/{ds}/fold_{f}/{s}.csv') for s in('train','valid','test')]
def counts(df):
    u=df[['learner_id','skill_id']].drop_duplicates(); sc=u.skill_id.value_counts()
    sk=sorted(sc.index); ix={s:i for i,s in enumerate(sk)}
    le,_=pd.factorize(u.learner_id); import scipy.sparse as sp
    M=sp.csr_matrix((np.ones(len(u)),(le,u.skill_id.map(ix))),shape=(le.max()+1,len(sk)))
    C=(M.T@M).toarray(); return sk,C,le.max()+1
def eco(df,kmin=2,pmin=None,topk=None):
    sk,C,N=counts(df); d=np.diag(C)
    with np.errstate(divide='ignore'): P=np.log(C*N/np.outer(d,d))
    ok=(C>=kmin)&((P>0) if pmin is None else (P>=pmin)); iu=np.triu(ok,1)
    if topk:
        S=np.where(ok&~np.eye(len(sk),dtype=bool),P,-np.inf); keep=np.zeros_like(ok)
        for i in range(len(sk)):
            o=np.argsort(-S[i],kind='stable')[:topk]; o=o[np.isfinite(S[i][o])]; keep[i,o]=1
        iu&=(keep|keep.T)
    a,b=np.nonzero(iu)
    return pd.DataFrame({'src':[sk[i] for i in a],'dst':[sk[i] for i in b],'weight':P[a,b],'count':C[a,b]})
def eco_for(ds,df): return eco(df,3,.25,50) if ds=='kdd2010' else eco(df)
def epre(df):
    s=df.groupby('skill_id').timestamp.median().sort_values().index.tolist()
    G=nx.DiGraph(); 
    for i,a in enumerate(s):
        for b in s[i+1:i+6]: G.add_edge(a,b)
    return s,nx.transitive_reduction(G)
def esim(df,th=.1):
    q=df[['skill_id','question_id']].drop_duplicates(); n=q.skill_id.value_counts()
    m=q.merge(q,on='question_id'); m=m[m.skill_id_x<m.skill_id_y]
    c=m.groupby(['skill_id_x','skill_id_y']).size().reset_index(name='c')
    if len(c)==0:return pd.DataFrame(columns=['src','dst','weight'])
    j=c.c/(c.skill_id_x.map(n)+c.skill_id_y.map(n)-c.c); c['weight']=j; c=c[j>=th]
    return c.rename(columns={'skill_id_x':'src','skill_id_y':'dst'})[['src','dst','weight']]

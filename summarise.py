import pandas as pd,numpy as np
from scipy import stats
d=pd.concat([pd.read_json(f'../results_revision/{f}.jsonl',lines=True) for f in('kdd','assist','junyi')])
A={}
def piv(ds,m): return d[d.dataset==ds].pivot_table(index=['fold','seed'],columns='cand',values=m)
def cmp(ds,a,b,m='test'):
    P=piv(ds,m); z=(P[a]-P[b]); assert len(z)==9 and z.notna().all(),(ds,a,b,len(z))
    B=np.random.default_rng(42).choice(z.values,(10000,9)).mean(1)
    return z.mean(),np.percentile(B,2.5),np.percentile(B,97.5),stats.ttest_1samp(z,0).pvalue,int((z>0).sum()),z.abs().max()
f=lambda x:f'{x:+.4f}'.replace('-','−')
def mean(ds,c,m='test'): return f'{piv(ds,m)[c].mean():.4f}'
if __name__=='__main__':
    for ds in ('assist2012','junyi','kdd2010'):
        for m in (['test','test_norep'] if ds=='kdd2010' else ['test']):
            for a,b in [('e_pre','no_graph'),('const','no_graph'),('e_pre','const'),('eco_only','no_graph'),('full','no_graph'),('full_leaky','full'),('gru','no_graph')]: print(ds,m,a,'-',b,cmp(ds,a,b,m))

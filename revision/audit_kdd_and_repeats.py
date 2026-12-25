"""KDD2010 tie/support checks and repeated-label (L7) check for all datasets."""

from lib import *
for f in range(3):
    tr,va,te=load('kdd2010',f)
    print('fold',f,'invalid ts share',*[round((x.timestamp<0).mean(),4) for x in(tr,va,te)])
    p=f'{R}archived/graphs/kdd2010/fold_{f}/'
    sk,C,N=counts(tr); ix={s:i for i,s in enumerate(sk)}; d=np.diag(C)
    e=pd.read_csv(p+'Eco_edges.csv'); a=e.src.map(ix).values; b=e.dst.map(ix).values
    print('  eco: missing skill',np.isnan(a.astype(float)).sum(),'min support',C[a,b].min(),'max|dPMI|',np.abs(np.log(C[a,b]*N/(d[a]*d[b]))-e.weight).max(),'minPMI',e.weight.min())
    m=tr.groupby('skill_id').timestamp.median(); a=pd.read_csv(p+'Epre_edges.csv'); u=a.src.astype(float).map(m); v=a.dst.astype(float).map(m)
    print('  epre: order violations',int((u>v).sum()),'ties',int((u==v).sum()),'of',len(a),'distinct medians',m.nunique(),'of',len(m),'skills with invalid median',int((m<0).sum()))
for ds in DS:
    x=pd.concat(load(ds,0)); 
    x=x.sort_values('timestamp',kind='stable'); x=x.sort_values('learner_id',kind='stable')
    g=x.learner_id.values[1:]==x.learner_id.values[:-1]; q=x.question_id.values[1:]==x.question_id.values[:-1]; t=x.timestamp.values[1:]==x.timestamp.values[:-1]
    y=x.correct.values[1:]==x.correct.values[:-1]; s=x.skill_id.values[1:]!=x.skill_id.values[:-1]
    print(ds,'steps',g.sum(),'same question consecutive %.4f'%(g&q).sum().__truediv__(g.sum()),'same q & diff skill %.4f'%((g&q&s).sum()/g.sum()),'label agree given that %.4f'%(y[g&q&s].mean() if (g&q&s).any() else np.nan),'baseline agree %.4f'%y[g].mean(),'mean correct %.3f'%x.correct.mean(),'seq len median',x.learner_id.value_counts().median(),'trunc>200 learners',int((x.learner_id.value_counts()>200).sum()),'interactions used',int(x.learner_id.value_counts().clip(upper=200).sum()))
x=load('kdd2010',0)[2]; l=x.learner_id.iloc[0]; print(x[x.learner_id==l].sort_values('timestamp',kind='stable').head(25).to_string())

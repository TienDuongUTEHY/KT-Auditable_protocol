import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams['font.family']='Liberation Serif'
fig,ax=plt.subplots(figsize=(10.85,3.62)); ax.set_xlim(0,2170); ax.set_ylim(724,0); ax.axis('off')
B=[(30,84,467,'Learning\ninteraction logs'),(579,84,464,'Split first:\ntrain, validation, test'),(1124,84,473,'Train-only candidate\ngraph construction'),(1679,84,451,'L1–L7 leakage\nand density audit'),(1683,416,446,'Validation-only\nrelation selection'),(1131,416,455,'Final test evaluation\n(not used in selection)'),(528,412,515,'E-learning interpretation:\ndashboard, adaptive\npractice, governance')]
for x,y,w,t in B:
    ax.add_patch(FancyBboxPatch((x+20,y+20),w-40,175,boxstyle='round,pad=20',fc='#f1f1f1',ec='black',lw=1.4)); ax.text(x+w/2,y+107,t,ha='center',va='center',fontsize=14.5,linespacing=1.3)
for a,b in [((497,192),(579,192)),((1043,192),(1124,192)),((1597,192),(1679,192)),((1904,300),(1904,412)),((1683,520),(1588,520)),((1131,520),(1046,520))]: ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',lw=1.6,color='black',mutation_scale=18,shrinkA=0,shrinkB=0))
fig.subplots_adjust(0,0,1,1); fig.savefig('fig1.png',dpi=200)
import pandas as pd
plt.rcParams['font.family']='Liberation Sans'
d=pd.read_csv('../archived/results/sparse_bin_reliability.csv'); d=d[d.backbone=='dkt']; bins=['<=50','<=100','<=200','<=500','>500']; lab=['≤50','51–100','101–200','201–500','>500']
fig,ax=plt.subplots(figsize=(8.6,4.85))
for ds,c,mk,o,l in(('assist2012','#1f5fa8','o',-.09,'ASSIST2012'),('junyi','#c4560a','s',.09,'Junyi')):
    for _,r in d[d.dataset==ds].iterrows():
        if pd.isna(r.delta_auc): continue
        x=bins.index(r.bin)+o; y=float(r.delta_auc); ax.vlines(x,0,y,color=c,lw=1.4,alpha=.6); ax.plot(x,y,mk,ms=9,mfc=c if r.reliability=='Reliable' else 'white',mec=c,mew=2)
        ax.annotate(f'n={int(r.test_interactions):,}',(x,y),xytext=(-9 if o<0 else 9,7 if y>=0 else -13),textcoords='offset points',ha='right' if o<0 else 'left',fontsize=8.5,color='#333')
    ax.plot([],[],mk,ms=8,mfc=c,mec=c,label=l)
ax.plot([],[],'o',ms=8,mfc='#555',mec='#555',label='≥1,000 interactions'); ax.plot([],[],'o',ms=8,mfc='white',mec='#555',mew=2,label='100–999 interactions')
ax.axhline(0,color='#333',lw=.9); ax.axhline(.005,color='#777',ls='--',lw=1.2); ax.text(1.55,.0054,'practical threshold 0.005',fontsize=8.5,color='#555',ha='left')
ax.set_xticks(range(5),lab); ax.set_xlim(-.5,4.5); ax.set_ylim(-.003,.029); ax.set_xlabel('Training interactions per skill'); ax.set_ylabel('ΔAUC (relation-gated graph − no graph)'); ax.legend(frameon=False,fontsize=9,loc='upper left',ncols=2)
for q in('top','right'): ax.spines[q].set_visible(False)
fig.tight_layout(); fig.savefig('fig2.png',dpi=220)

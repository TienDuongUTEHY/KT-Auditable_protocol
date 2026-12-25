import sys,time,random,json,os
from lib import *
import torch,torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence,pad_sequence
from sklearn.metrics import roc_auc_score
torch.set_num_threads(1)
class Net(nn.Module):
    def __init__(s,n,kind):
        super().__init__(); s.kind=kind; s.embedding=nn.Embedding(2*n+1,16)
        s.rnn=nn.GRU(16,16,batch_first=True) if kind=='gru' else nn.LSTM(17,16,batch_first=True); s.fc=nn.Linear(16,n)
    def forward(s,x,h,L):
        e=s.embedding(x)
        if s.kind!='gru': e=torch.cat([e,h[...,None]],-1)
        o,_=s.rnn(e); return s.fc(o)
def seqs(df,ix,h):
    df=df[df.skill_id.isin(ix)]; df=df.sort_values('timestamp',kind='stable'); out=[]
    n=len(ix); k=df.skill_id.map(ix).values; y=df.correct.values; H=h[k]; q=pd.factorize(df.question_id)[0]; t=df.timestamp.values
    for _,g in df.assign(p=np.arange(len(df))).groupby('learner_id').p:
        p=g.values[-200:]
        if len(p)<2: continue
        rep=(q[p][1:]==q[p][:-1])&(k[p][1:]!=k[p][:-1])   # same attempt expanded over skills
        out.append((k[p][:-1]+y[p][:-1]*n+1,H[p][:-1],k[p][1:],y[p][1:],rep))
    return out
def batch(S):
    f=lambda i,ty:pad_sequence([torch.as_tensor(np.asarray(s[i]),dtype=ty) for s in S],batch_first=True)
    L=torch.tensor([len(s[0]) for s in S]); m=torch.arange(int(L.max()))[None]<L[:,None]
    return f(0,torch.long),f(1,torch.float32),L,f(2,torch.long),f(3,torch.float32),f(4,torch.bool),m
def buckets(S):
    S=sorted(S,key=lambda s:len(s[0])); L=np.array([len(s[0]) for s in S]); e=np.searchsorted(L,[4,8,16,32,64,120,200],'right')
    return [batch(S[a:b]) for a,b in zip([0,*e[:-1]],e) if b>a]
def ev(net,B):
    P,Y,Rr=[],[],[]
    with torch.no_grad():
        for x,h,L,k,y,r,m in B:
            p=net(x,h,L).gather(2,k[...,None])[...,0]; P.append(p[m].numpy());Y.append(y[m].numpy());Rr.append(r[m].numpy())
    P,Y,Rr=map(np.concatenate,(P,Y,Rr)); a=roc_auc_score(Y,P); b=roc_auc_score(Y[~Rr],P[~Rr]) if Rr.any() else a
    return a,b
def deg(pairs,ix):
    d=np.zeros(len(ix))
    for df,al,mult in pairs:
        if len(df)==0: continue
        w=df.weight.values*al*mult
        for c in('src','dst'):
            j=df[c].map(ix); ok=j.notna().values; np.add.at(d,j[ok].astype(int).values,w[ok])
    return d/(d.max() or 1)
def run(ds,f,seed,kind,h,D,ix):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    tr,va,te=[seqs(x,ix,h) for x in D]; net=Net(len(ix),kind); opt=torch.optim.Adam(net.parameters(),lr=.05)
    bs=4096 if len(tr)>2000 else 1024; pat=3 if ds=='junyi' else 10
    mk=buckets; V,T=mk(va),mk(te)
    best,be,c,st=-1,0,0,None; lossf=nn.BCEWithLogitsLoss()
    for ep in range(1,101):
        o=np.arange(len(tr)); 
        if ds!='assist2012': np.random.shuffle(o)   # as in the archived scripts
        for i in range(0,len(o),bs):
            B=buckets([tr[j] for j in o[i:i+bs]]); N=sum(int(b[-1].sum()) for b in B); opt.zero_grad()
            for x,hh,L,k,y,r,m in B:
                p=net(x,hh,L).gather(2,k[...,None])[...,0]; (lossf(p[m],y[m])*(m.sum()/N)).backward()
            opt.step()
        a,_=ev(net,V)
        if round(a,4)>best+1e-4: best,be,c=round(a,4),ep,0; st={k_:v.clone() for k_,v in net.state_dict().items()}
        else:
            c+=1
            if c>=pat: break
    net.load_state_dict(st); v=ev(net,V); t=ev(net,T); return dict(valid=v[0],test=t[0],valid_norep=v[1],test_norep=t[1],epoch=be)
if __name__=='__main__':
    ds,folds,out=sys.argv[1],[int(c) for c in sys.argv[2]],sys.argv[3]; only=sys.argv[4].split(',') if len(sys.argv)>4 else None
    for f in folds:
        D=load(ds,f); tr=D[0]; al=pd.concat(D); ix={s:i for i,s in enumerate(sorted(set(al.skill_id)))}
        ec=eco_for(ds,tr); el=eco_for(ds,al); order,G=epre(tr); ep=pd.DataFrame([(a,b,1.) for a,b in G.edges()],columns=['src','dst','weight'])
        o2,G2=epre(al); ep2=pd.DataFrame([(a,b,1.) for a,b in G2.edges()],columns=['src','dst','weight']); es=esim(tr); es2=esim(al)
        n=len(ix); one=np.zeros(n); one[[ix[s] for s in order]]=1
        C={'no_graph':np.zeros(n),'e_pre':deg([(ep,1,1)],ix),'const':one,'eco_only':deg([(ec,1,2)],ix),'full':deg([(ep,1,1),(es,1,1),(ec,1,2)],ix),
           'gated1':deg([(ep,1,1),(es,.5,1),(ec,.1,2)],ix),'full_leaky':deg([(ep2,1,1),(es2,1,1),(el,1,2)],ix),'eco_leaky':deg([(el,1,2)],ix),'gru':np.zeros(n)}
        if ds=='kdd2010': C['e_pre_e_sim']=deg([(ep,1,1),(es,1,1)],ix)
        for seed in(42,2024,2025):
            for c,h in C.items():
                if only and c not in only: continue
                t=time.time(); r=run(ds,f,seed,'gru' if c=='gru' else 'dkt',h,D,ix); r.update(dataset=ds,fold=f,seed=seed,cand=c,sec=round(time.time()-t,1))
                open(out,'a').write(json.dumps(r)+'\n'); print(r,flush=True)

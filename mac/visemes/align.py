import numpy as np,glob,os
from feat import *
from words import words
PH=sorted({p for _,ps in words for p in ps}); ID={p:i for i,p in enumerate(PH)}
data=[]
for f in sorted(glob.glob('wav/*.wav')):
    x=load(f); F,lev=fbank(x); G=norm(F,lev); top=np.percentile(lev,98)
    a=lev>top-38
    # close gaps < 200 ms, drop blips
    runs=[];s=None
    for i,v in enumerate(np.append(a,False)):
        if v and s is None: s=i
        if not v and s is not None: runs.append([s,i]); s=None
    m=[]
    for r in runs:
        if m and r[0]-m[-1][1]<24: m[-1][1]=r[1]
        else: m.append(list(r))
    m=[r for r in m if r[1]-r[0]>=9]
    print(os.path.basename(f),len(m),len(words))
    if len(m)!=len(words): continue
    data.append((os.path.basename(f)[:-4],x,G,[(max(0,s-3),e+3) for s,e in m]))
K=len(PH)
D=[np.concatenate([G,np.gradient(G,axis=0)*3],1) for _,_,G,_ in data]
lab=[[None]*len(words) for _ in data]
long=set('AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW'.split())
for d in range(len(data)):
    for w,(s,e) in enumerate(data[d][3]):
        ps=words[w][1]; q=np.array([2. if p in long else 1. for p in ps]); c=np.concatenate([[0],np.cumsum(q)/q.sum()])
        b=np.round(c*(e-s)).astype(int); lab[d][w]=[(ID[p],b[i],b[i+1]) for i,p in enumerate(ps)]
for it in range(12):
    n=np.zeros(K);S=np.zeros((K,D[0].shape[1]));Q=S.copy()
    for d in range(len(data)):
        for w,(s,e) in enumerate(data[d][3]):
            for k,a,b in lab[d][w]:
                X=D[d][s+a:s+b]; n[k]+=len(X);S[k]+=X.sum(0);Q[k]+=(X**2).sum(0)
    mu=S/n[:,None]; var=Q/n[:,None]-mu**2; var=.7*var+.3*var.mean(0)+.02; tot=0
    for d in range(len(data)):
        for w,(s,e) in enumerate(data[d][3]):
            ks=[ID[p] for p in words[w][1]]; X=D[d][s:e]
            L=-.5*(((X[:,None]-mu[ks])**2/var[ks])+np.log(var[ks])).sum(2)*.35
            T,J=L.shape; em=np.array([np.log(16.) if PH[k] in long else np.log(8.) for k in ks]); em+=np.log(T/np.exp(em).sum()); C=np.concatenate([np.zeros((1,J)),np.cumsum(L,0)]); mn=3
            V=np.full((J+1,T+1),-1e18);V[0,0]=0;bp=np.zeros((J+1,T+1),int)
            for j in range(J):
                for t in range(mn*(j+1),T+1):
                    lo=mn*j; du=t-np.arange(lo,t-mn+1); cand=V[j,lo:t-mn+1]+C[t,j]-C[lo:t-mn+1,j]-14*(np.log(du)-em[j])**2
                    i=cand.argmax();V[j+1,t]=cand[i];bp[j+1,t]=lo+i
            tot+=V[J,T];b=[T]
            for j in range(J,0,-1): b.append(bp[j,b[-1]])
            b=b[::-1]; lab[d][w]=[(ks[j],b[j],b[j+1]) for j in range(J)]
    print(it,round(tot))
Y=[]
for d in range(len(data)):
    y=np.full(len(data[d][2]),-1)
    for w,(s,e) in enumerate(data[d][3]):
        for k,a,b in lab[d][w]: y[s+a:s+b]=k
    Y.append(y)
np.savez('align.npz',names=[d[0] for d in data],PH=PH,**{f'y{i}':y for i,y in enumerate(Y)})
i=0
for w in (0,14,34,60): print(words[w],[(PH[k],(b-a)*10) for k,a,b in lab[i][w]])

import numpy as np,sys,json,time
from feat import *
Z=np.load('align.npz'); names=list(Z['names']); PH=list(Z['PH'])
V='SIL PP FF TH DD KK CH SS RR AA E I O U AH'.split(); vi={v:i for i,v in enumerate(V)}
M=dict(M='PP',P='PP',B='PP',F='FF',V='FF',TH='TH',DH='TH',T='DD',D='DD',N='DD',L='DD',K='KK',G='KK',NG='KK',CH='CH',JH='CH',SH='CH',ZH='CH',S='SS',Z='SS',R='RR',ER='RR',AA='AA',AE='E',EH='E',IH='I',IY='I',Y='I',AO='O',UW='U',UH='U',W='U',AH='AH')
DI=dict(AY=('AA','I',.55),AW=('AA','U',.55),EY=('E','I',.55),OW=('O','U',.6),OY=('O','I',.55))
def vis(y):
    o=np.zeros(len(y),int); i=0
    while i<len(y):
        j=i
        while j<len(y) and y[j]==y[i]: j+=1
        if y[i]>=0:
            p=PH[y[i]]
            if p in DI: a,b,f=DI[p]; k=i+int((j-i)*f); o[i:k]=vi[a]; o[k:j]=vi[b]
            elif p=='HH': o[i:j]=-1
            else: o[i:j]=vi[M[p]]
        i=j
    return o
rng=np.random.default_rng(0)
def example(n,aug):
    i=names.index(n); x=load(f'wav/{n}.wav'); y=vis(Z[f'y{i}'])
    if aug:
        r=rng.choice([.82,.9,1.1,1.2]); t=np.arange(0,len(x)-1,r); x=np.interp(t,np.arange(len(x)),x).astype(np.float32)
        ns=np.cumsum(rng.normal(size=len(x)))if 0 else rng.normal(size=len(x)); x=x+(ns*np.abs(x).max()*10**(-rng.uniform(30,50)/20)).astype(np.float32)
    F,l=fbank(x); G=norm(F,l); X=context(G)
    if aug: y=y[np.clip((np.arange(len(X))*r).round().astype(int),0,len(y)-1)]
    n=min(len(X),len(y)); X=X[:n];y=y[:n]; k=y>=0
    s=(y==0)&(rng.random(n)>.35); k&=~s
    return X[k],y[k]
def train(tr,ep):
    P=[example(n,a) for n in tr for a in (0,1)]; X=np.concatenate([p[0] for p in P]);Y=np.concatenate([p[1] for p in P]); print('samples',len(X),flush=True)
    S=[X.shape[1],128,64,len(V)]; W=[]
    for a,b in zip(S,S[1:]): W+=[(rng.normal(size=(a,b))*np.sqrt(2/a)).astype(np.float32),np.zeros(b,np.float32)]
    m=[0*w for w in W];v=[0*w for w in W];t=0; cw=(len(Y)/(len(V)*np.bincount(Y,minlength=len(V))))**.5; cw=cw.astype(np.float32)
    steps=ep*(len(X)//512)
    for e in range(ep):
        o=rng.permutation(len(X))
        for b in range(len(X)//512):
            i=o[b*512:b*512+512]; x=X[i]; y=Y[i]; x=x*(rng.random(x.shape)>.1)
            h1=np.maximum(0,x@W[0]+W[1]);d1=(rng.random(h1.shape)>.15)/.85;h1=(h1*d1).astype(np.float32)
            h2=np.maximum(0,h1@W[2]+W[3]); z=h2@W[4]+W[5]; z-=z.max(1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True)
            g=p.copy(); g[np.arange(len(y)),y]-=1; g*=(cw[y]/len(y))[:,None]
            G4=h2.T@g; g2=(g@W[4].T)*(h2>0); G2=h1.T@g2; g1=(g2@W[2].T)*(h1>0)*d1; G0=x.T@g1
            t+=1; lr=2e-3*(1-t/steps)+2e-5
            for k,q in enumerate([G0,g1.sum(0),G2,g2.sum(0),G4,g.sum(0)]):
                q=q.astype(np.float32); m[k]=.9*m[k]+.1*q; v[k]=.999*v[k]+.001*q*q
                W[k]=W[k]-(lr*(m[k]/(1-.9**t)/(np.sqrt(v[k]/(1-.999**t))+1e-8)+1e-5*W[k])).astype(np.float32)
    return W
def post(W,X):
    z=np.maximum(0,np.maximum(0,X@W[0]+W[1])@W[2]+W[3])@W[4]+W[5]; z-=z.max(1,keepdims=True);p=np.exp(z);return p/p.sum(1,keepdims=True)
if __name__=='__main__':
    t0=time.time()
    if sys.argv[1]=='eval':
        ho=['Samantha','Daniel','Reed']; W=train([n for n in names if n not in ho],6)
        C=np.zeros((15,15))
        for n in ho:
            X,Y=example(n,0); p=post(W,X).argmax(1); print(n,'acc %.3f'%(p==Y).mean()); np.add.at(C,(Y,p),1)
        for i,v in enumerate(V): r=C[i]/C[i].sum(); print(v,'%.2f'%r[i],' '.join(f'{V[j]}:{r[j]:.2f}' for j in np.argsort(-r)[:4]))
    else:
        W=train(names,6); np.savez('model.npz',*W)
        np.concatenate([w.ravel() for w in W]).astype('<f4').tofile('viseme.bin')
    print('time',time.time()-t0)

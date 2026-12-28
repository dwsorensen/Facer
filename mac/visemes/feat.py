import numpy as np, wave
SR=16000;N=512;H=160;B=24
def load(p):
    w=wave.open(p); x=np.frombuffer(w.readframes(w.getnframes()),'<i2').astype(np.float32)/32768; return x
def bank():
    mel=lambda f:1127*np.log(1+f/700); inv=lambda m:700*(np.exp(m/1127)-1)
    e=inv(np.linspace(mel(80),mel(7600),B+2)); f=np.arange(N//2+1)*SR/N
    return np.array([np.clip(np.minimum((f-e[i])/(e[i+1]-e[i]),(e[i+2]-f)/(e[i+2]-e[i+1])),0,None) for i in range(B)],np.float32)
FB=bank(); WIN=np.hanning(N+1)[:N].astype(np.float32)
def fbank(x):
    x=np.concatenate([np.zeros(N//2,np.float32),x,np.zeros(N//2,np.float32)])
    n=(len(x)-N)//H+1
    fr=np.lib.stride_tricks.sliding_window_view(x,N)[::H][:n]*WIN
    P=np.abs(np.fft.rfft(fr,axis=1))**2
    lev=10*np.log10(P[:,3:].sum(1)+1e-9)
    return np.log(P.astype(np.float32)@FB.T+1e-7),lev
def norm(F,lev,top=None):
    top=np.percentile(lev,98); a=lev>top-35
    m=F[a].mean(0); s=F[a].std()
    G=np.clip((F-m)/s,-4,4); L=np.clip((lev-top)/20,-3,.5)
    return np.concatenate([G,L[:,None]],1).astype(np.float32)
CTX=[-8,-5,-3,-1,0,1,3,5,8]
def context(G):
    n=len(G); i=np.arange(n)
    return np.concatenate([G[np.clip(i+c,0,n-1)] for c in CTX],1)

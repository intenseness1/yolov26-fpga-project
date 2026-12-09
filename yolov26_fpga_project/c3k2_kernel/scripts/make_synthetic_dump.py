# synthetic dump with an independent numpy C3k2 (same file format as export_layer.py)
import numpy as np, os, sys
GAIN=float(os.environ.get('ATTN_GAIN','1'))   # scales qkv weights: >1 makes the softmax peakier
# usage: make_synthetic_dump.py OUT [bottleneck|c3k] [C1 CH C2 N [H W]]
out=sys.argv[1]; INNER=sys.argv[2] if len(sys.argv)>2 else "bottleneck"
H,W = (int(sys.argv[7]),int(sys.argv[8])) if len(sys.argv)>8 else (8,8)
K = 5
C1,CH,C2,N = (map(int,sys.argv[3:7]) if len(sys.argv)>6 else (16,32,32,1))
HC=CH//2; os.makedirs(out,exist_ok=True)
r=np.random.default_rng(1)
def sv(n,a): a.astype('<f4').tofile(f"{out}/{n}.bin")
silu=lambda x:x/(1+np.exp(-x))
cv1w=r.normal(0,1/np.sqrt(C1),(2*CH,C1)); cv1b=r.normal(0,.1,2*CH)
if INNER in ("bottleneck","attn"):
    bw1=[r.normal(0,1/np.sqrt(CH*9),(HC,CH,3,3)) for _ in range(N)]; bb1=[r.normal(0,.1,HC) for _ in range(N)]
    bw2=[r.normal(0,1/np.sqrt(HC*9),(CH,HC,3,3)) for _ in range(N)]; bb2=[r.normal(0,.1,CH) for _ in range(N)]
if INNER=="attn":
    NH=max(CH//64,1); HD=CH//NH; KD=int(HD*0.5); HQ=CH+2*NH*KD; STRIDE=2*KD+HD
    AW={n:dict(qkv=GAIN*r.normal(0,1/np.sqrt(CH),(HQ,CH)),pe=r.normal(0,1/3,(CH,9)),proj=r.normal(0,1/np.sqrt(CH),(CH,CH)),
               ffn1=r.normal(0,1/np.sqrt(CH),(2*CH,CH)),ffn2=r.normal(0,1/np.sqrt(2*CH),(CH,2*CH))) for n in range(N)}
    AB={n:dict(qkv=r.normal(0,.1,HQ),pe=r.normal(0,.1,CH),proj=r.normal(0,.1,CH),
               ffn1=r.normal(0,.1,2*CH),ffn2=r.normal(0,.1,CH)) for n in range(N)}
elif INNER=="c3k":
    P=lambda *s: r.normal(0,1/np.sqrt(np.prod(s[1:])),s)
    kw={n:dict(cv1=P(HC,CH),cv2=P(HC,CH),cv3=P(CH,CH),
               m=[dict(c1=P(HC,HC,3,3),c2=P(HC,HC,3,3)) for _ in range(2)]) for n in range(N)}
    kb={n:dict(cv1=r.normal(0,.1,HC),cv2=r.normal(0,.1,HC),cv3=r.normal(0,.1,CH),
               m=[dict(c1=r.normal(0,.1,HC),c2=r.normal(0,.1,HC)) for _ in range(2)]) for n in range(N)}
cv2w=r.normal(0,1/np.sqrt((2+N)*CH),(C2,(2+N)*CH)); cv2b=r.normal(0,.1,C2)
sv("cv1_w",cv1w);sv("cv1_b",cv1b);sv("cv2_w",cv2w);sv("cv2_b",cv2b)
for n in range(N):
    if INNER in ("bottleneck","attn"):
        sv(f"bn{n}_c1_w",bw1[n]);sv(f"bn{n}_c1_b",bb1[n]);sv(f"bn{n}_c2_w",bw2[n]);sv(f"bn{n}_c2_b",bb2[n])
        if INNER=="attn":
            for nm in ("qkv","pe","proj","ffn1","ffn2"): sv(f"a{n}_{nm}_w",AW[n][nm]); sv(f"a{n}_{nm}_b",AB[n][nm])
    else:
        for nm in ("cv1","cv2","cv3"): sv(f"k{n}_{nm}_w",kw[n][nm]); sv(f"k{n}_{nm}_b",kb[n][nm])
        for j in range(2):
            for c in ("c1","c2"): sv(f"k{n}_m{j}_{c}_w",kw[n]['m'][j][c]); sv(f"k{n}_m{j}_{c}_b",kb[n]['m'][j][c])
def conv3(x,w,b):
    p=np.pad(x,((1,1),(1,1),(0,0))); o=np.zeros((H,W,w.shape[0]))
    for ky in range(3):
        for kx in range(3):
            o+=p[ky:ky+H,kx:kx+W,:]@w[:,:,ky,kx].T
    return silu(o+b)
for k in range(K):
    x=r.normal(0,1,(H,W,C1))*np.where(r.random((H,W,C1))<.02,6,1)  # a few outliers
    y=silu(x@cv1w.T+cv1b); a,b=y[...,:CH],y[...,CH:]; cat=[a,b]; cur=b
    for n in range(N):
        if INNER=="bottleneck":
            t=conv3(conv3(cur,bw1[n],bb1[n]),bw2[n],bb2[n]); cur=cur+t
        elif INNER=="attn":   # Bottleneck + PSABlock, as in ultralytics block.py
            cur=cur+conv3(conv3(cur,bw1[n],bb1[n]),bw2[n],bb2[n])
            A=AW[n]; B=AB[n]; x1=cur
            qkv=(x1.reshape(-1,CH)@A['qkv'].T+B['qkv']); Ntok=H*W
            ov=[]; vv=[]
            for i in range(NH):
                base=i*STRIDE
                q=qkv[:,base:base+KD]; kk=qkv[:,base+KD:base+2*KD]; v=qkv[:,base+2*KD:base+STRIDE]
                S=(q*KD**-0.5)@kk.T; S=np.exp(S-S.max(1,keepdims=True)); Pm=S/S.sum(1,keepdims=True)
                ov.append(Pm@v); vv.append(v)
            o=np.concatenate(ov,1); vall=np.concatenate(vv,1).reshape(H,W,CH)
            pw=A['pe'].reshape(CH,3,3)
            pp=np.pad(vall,((1,1),(1,1),(0,0))); pe=np.zeros((H,W,CH))
            for ky in range(3):
                for kx in range(3): pe+=pp[ky:ky+H,kx:kx+W,:]*pw[:,ky,kx]
            pe+=B['pe']
            a=((o.reshape(H,W,CH)+pe).reshape(-1,CH)@A['proj'].T+B['proj']).reshape(H,W,CH)
            x2=x1+a
            f=silu(x2.reshape(-1,CH)@A['ffn1'].T+B['ffn1'])
            cur=x2+(f@A['ffn2'].T+B['ffn2']).reshape(H,W,CH)
        else:  # C3k: cv3( cat( m(cv1(x)), cv2(x) ) ), m = 2 residual bottlenecks
            A=kw[n]; B=kb[n]
            a_=silu(cur@A['cv1'].T+B['cv1']); s_=silu(cur@A['cv2'].T+B['cv2'])
            for j in range(2):
                a_=a_+conv3(conv3(a_,A['m'][j]['c1'],B['m'][j]['c1']),A['m'][j]['c2'],B['m'][j]['c2'])
            cur=silu(np.concatenate([a_,s_],-1)@A['cv3'].T+B['cv3'])
        cat.append(cur)
    o=silu(np.concatenate(cat,-1)@cv2w.T+cv2b)
    sv(f"in_{k}",x); sv(f"out_{k}",o)
 
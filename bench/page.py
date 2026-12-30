import sys,json,time,os
import numpy as np
import bench as B
A=B.A;O=B.O;T=B.T;kind=A['group'];NP=A.get('n') or 40
info=json.load(open(os.path.join(B.D,'info.json')))
OURS={'cls':1,'orient':1,'rec':1}
G=['layout_fp32' if B.platform.machine().lower() in('aarch64','arm64') else 'layout_int8','tf','tatr','pic','mfr']+(['det','rec','cls'] if kind=='page_scan' else [])
S={};r0=B.rss();t0=time.perf_counter()
for g in G:
    B.T=OURS.get(g,T)
    if O.get('mix') and g not in O['mix']: B.E=B.Ort
    elif O.get('mix'): B.E=B.Ov
    X,mk,build,go,ST=B.setup(g,None)
    S[g]=[X,mk,None,go,build]
data=B.rss()
t0=time.perf_counter()
for g in G:
    B.T=OURS.get(g,T)
    if O.get('mix'): B.E=B.Ov if g in O['mix'] else B.Ort
    S[g][2]=S[g][4]()
load=time.perf_counter()-t0;r1=B.rss();B.reset()
P=[]
rec=B.load('rec') if kind=='page_scan' else None
ix={g:0 for g in G}
def nxt(g):
    X=S[g][0];i=ix[g];ix[g]+=1;return S[g][1](X[i%len(X)])
def plan(i):
    c=info['counts'][i%len(info['counts'])]
    j=[(G[0],S[G[0]][1](S[G[0]][0][i%len(S[G[0]][0])]))]
    if kind=='page_scan':
        j.append(('det',S['det'][1](S['det'][0][i%len(S['det'][0])])))
        q=rec[i%len(rec)];j+= [('rec',S['rec'][1](b)) for b in q]
        nl=sum(len(b) for b in q);j+=[('cls',nxt('cls')) for _ in range((nl+5)//6)]
    for _ in range(c['Table']): j+=[('tf',nxt('tf')),('tatr',nxt('tatr'))]
    j+=[('pic',nxt('pic')) for _ in range(c['Picture'])]
    j+=[('mfr',nxt('mfr')) for _ in range(min(c['Formula'],1) if not O.get('nomfr') else 0)]
    return j
def do(j,acc=None):
    s=0.
    for g,x in j:
        t=time.perf_counter();S[g][3](S[g][2],x);d=time.perf_counter()-t;s+=d
        if acc is not None: acc[g]=acc.get(g,0)+d
    return s
do(plan(0))
if A.get('gate'):
    open(A['gate']+f".r{A['id']}",'w').close()
    while not os.path.exists(A['gate']+'.go'): time.sleep(.002)
W=[];acc={};cpu=0.
for i in range(NP):
    j=plan(i);c=time.process_time();W.append(do(j,acc));cpu+=time.process_time()-c
q=lambda p:float(np.percentile(np.array(W)*1000,p))
print('RESULT '+json.dumps(dict(load_s=load,load_cpu=0,first_ms=W[0]*1000,med_ms=q(50),p95_ms=q(95),mean_ms=float(np.mean(W)*1000),cpu_ms=cpu/NP*1000,n=NP,rss_base=data,rss_load=r1-data,peak=B.peak(),rss_end=B.rss(),busy_s=float(np.sum(W)),stage_mean={k:v/NP*1000 for k,v in acc.items()})))

import pickle,os
import numpy as np
from post import layout,tatr,match
def rd(p):
    with open(p,'rb') as f:
        while True:
            try: yield pickle.load(f)
            except EOFError: return
def compare(grp,a,b,D):
    n=ch=0;mx=0.;ms=[];ex=[];shift=0.;sub=0;extra={}
    ld=lambda k:pickle.load(open(os.path.join(D,k+'.pkl'),'rb'))
    if grp.startswith('layout'): sz=[s for _,s in ld('layout')]
    if grp=='tatr': sz=[s for _,s in ld('tatr')]
    if grp=='rec': chars=['']+open(os.environ['REC_DICT'],encoding='utf8').read().splitlines()+[' ']
    def diff(x,y):
        nonlocal mx
        if x.shape!=y.shape: return
        d=np.abs(x.astype(np.float64)-y.astype(np.float64))
        if d.size: mx=max(mx,float(d.max()));ms.append(float(d.mean()))
    na=nb=0
    for i,(x,y) in enumerate(zip(rd(a),rd(b))):
        na+=1
        if grp.startswith('layout') or grp=='tatr':
            lx,ly=x['logits'],y['logits'];bx,by=x['pred_boxes'],y['pred_boxes'];diff(1/(1+np.exp(-lx.astype(np.float64))),1/(1+np.exp(-ly.astype(np.float64))))
            f=layout if grp!='tatr' else tatr
            A,B=f(lx[0],bx[0],sz[i]),f(ly[0],by[0],sz[i]);n+=1
            u,v,s=match(A,B);shift=max(shift,s);sub+=len(A)
            if s>1: extra['moved_gt1']=extra.get('moved_gt1',0)+1
            if u or v: ch+=1;ex.append((i,[(t[0],round(t[1],3)) for t in u],[(t[0],round(t[1],3)) for t in v]))
        elif grp=='det':
            A,B=[('t',1,q) for q in x['boxes']],[('t',1,q) for q in y['boxes']];n+=1
            if 'map' in x: diff(x['map'],y['map'])
            u,v,s=match(A,B);shift=max(shift,s);sub+=len(A);extra['boxes_changed']=extra.get('boxes_changed',0)+len(u)+len(v)
            if x['boxes']!=y['boxes']: extra['pages_any_px']=extra.get('pages_any_px',0)+1
            if u or v: ch+=1;ex.append((i,len(A),len(B),len(u),len(v)))
        elif grp=='rec':
            for j in range(len(x['arg'])):
                def dec(o):
                    p=o['arg'][j];q=o['max'][j];k=(p!=0)&np.concatenate([[True],p[1:]!=p[:-1]])
                    return ''.join(chars[c] if c<len(chars) else '?' for c in p[k]),float(q[k].mean()) if k.any() else 0.
                (s,c),(t,d)=dec(x),dec(y);n+=1;mx=max(mx,abs(c-d));ms.append(abs(c-d));sub+=len(s)
                if s!=t: ch+=1;ex.append((s[:80],t[:80],round(c,3)))
                elif (c>=.5)!=(d>=.5): extra['gate']=extra.get('gate',0)+1
        elif grp in('cls','pic','orient'):
            p,q=x[list(x)[0]],y[list(y)[0]];diff(p,q)
            for g,h in zip(p,q):
                n+=1
                if grp=='pic':
                    s=lambda z:np.exp(z-z.max())/np.exp(z-z.max()).sum()
                    g,h=s(g),s(h);dg,dh=(int(g.argmax()),bool(g.max()>=.5)),(int(h.argmax()),bool(h.max()>=.5))
                elif grp=='orient': dg,dh=[(int(z.argmax()) if z.max()>=.75 else 0) for z in(g,h)]
                else: dg,dh=[bool(z[1]>z[0] and z[1]>.9) for z in(g,h)]
                if dg!=dh: ch+=1;ex.append((i,str(dg),str(dh),round(float(g.max()),3),round(float(h.max()),3)))
        elif grp=='tf':
            n+=1;diff(x['enc_out'],y['enc_out']);sub+=len(x['otsl'])
            if x['otsl'].tolist()!=y['otsl'].tolist(): ch+=1;ex.append((i,len(x['otsl']),len(y['otsl'])))
            elif x['classes'].argmax(-1).tolist()!=y['classes'].argmax(-1).tolist(): ch+=1;ex.append((i,'cell class'))
            elif len(x['boxes']): shift=max(shift,float(np.abs(x['boxes']-y['boxes']).max()*448))
        elif grp=='mfr':
            n+=1;diff(x['hidden'],y['hidden']);sub+=len(x['ids'])
            if x['ids'].tolist()!=y['ids'].tolist(): ch+=1;ex.append((i,len(x['ids']),len(y['ids'])))
    return dict(items=n,changed=ch,max_diff=mx,mean_diff=float(np.mean(ms)) if ms else 0.,shift=shift,units=sub,examples=ex[:25],**extra)

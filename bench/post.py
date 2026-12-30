import numpy as np
LABELS=["caption","footnote","formula","list_item","page_footer","page_header","picture","section_header","table","text","title","document_index","code","checkbox_selected","checkbox_unselected","form","key_value_region"]
LOW={"section_header","title","code","checkbox_selected","checkbox_unselected","form","key_value_region","document_index"}
def det_boxes(pm,thr=0.3,box=0.5):
    import cv2
    seg=(pm>thr).astype(np.uint8)
    cs,_=cv2.findContours(seg,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    out=[];sc=[]
    for c in cs[:1000]:
        x,y,w,h=cv2.boundingRect(c)
        if min(w,h)<3: continue
        m=np.zeros((h,w),np.uint8);cv2.fillPoly(m,[c-[x,y]],1)
        s=float((pm[y:y+h,x:x+w]*m).sum()/max(1,m.sum()))
        if s<box: continue
        d=w*h*1.6/(2*(w+h))
        out.append((max(0,int(x-d)),max(0,int(y-d)),min(pm.shape[1],int(x+w+d)),min(pm.shape[0],int(y+h+d))));sc.append(s)
    o=sorted(range(len(out)),key=lambda i:(out[i][1],out[i][0]))
    return [out[i] for i in o],[sc[i] for i in o]
def layout(lg,bx,size):
    q,c=lg.shape
    p=1/(1+np.exp(-lg.astype(np.float64)));f=p.ravel()
    top=np.argsort(-f,kind='stable')[:q]
    r=[]
    for i in top:
        k=int(i%c);s=float(f[i])
        if s<=(0.45 if LABELS[k] in LOW else 0.5): continue
        x,y,w,h=[float(v) for v in bx[i//c]]
        r.append((LABELS[k],s,((x-w/2)*size[0],(y-h/2)*size[1],(x+w/2)*size[0],(y+h/2)*size[1])))
    return r
def iou(a,b):
    w=min(a[2],b[2])-max(a[0],b[0]);h=min(a[3],b[3])-max(a[1],b[1])
    if w<=0 or h<=0: return 0.
    i=w*h;return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i)
def match(A,B,lab=lambda x:x[0],box=lambda x:x[2]):
    un=[];used=set();shift=0.
    for a in A:
        best=None
        for j,b in enumerate(B):
            if j in used or lab(a)!=lab(b): continue
            v=iou(box(a),box(b))
            if best is None or v>best[0]: best=(v,j)
        if best and best[0]>0.9: used.add(best[1]);shift=max(shift,max(abs(x-y) for x,y in zip(box(a),box(B[best[1]]))))
        else: un.append(a)
    return un,[b for j,b in enumerate(B) if j not in used],shift
def tatr(lg,bx,size):
    e=np.exp(lg-lg.max(-1,keepdims=True));p=e/e.sum(-1,keepdims=True);k=p.argmax(-1);r=[]
    for i in range(len(k)):
        if k[i]>=6 or p[i,k[i]]<0.5: continue
        x,y,w,h=[float(v) for v in bx[i]]
        r.append((int(k[i]),float(p[i,k[i]]),((x-w/2)*size[0],(y-h/2)*size[1],(x+w/2)*size[0],(y+h/2)*size[1])))
    return r
class Book:
    def __init__(s):
        s.tags=[2];s.otsl=[];s.h=[];s.skip=True;s.fl=True;s.pu=False;s.row=0
    def step(s,raw,h):
        t=raw
        if t==8: t=6
        if s.pu and t==6: t=5
        if t==3: return False
        if not s.skip and t in(5,4,10,11,12,9,7): s.h.append(h)
        if t!=6: s.fl=True
        elif s.fl: s.h.append(h);s.fl=False
        s.skip=t in(9,7,8);s.pu=t==7;s.otsl.append(t);s.tags.append(t)
        s.row=0 if t==9 else s.row+1
        return s.row<256

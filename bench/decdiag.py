import sys,os,json,pickle
import numpy as np
sys.argv=[sys.argv[0],json.dumps(dict(models=os.path.abspath('models'),data=os.path.abspath('data'),group='tf',threads=2,engine='ort',opt={'cfg':{}}))]
sys.path.insert(0,'bench')
import bench as B
from post import Book
X,mk,build,go,ST=B.setup('tf',12)
B.E=B.Ort;eo,do,bo=build()
B.O['cfg']={'INFERENCE_PRECISION_HINT':'f32'};B.E=B.Ov;ev,dv,bv=build()
import openvino as ov
tot=0;bad=0;mxs=[];first=[];mode={}
for share in(True,False,'fresh'):
    first.clear()
    tot=bad=0;mx=0.;by={}
    for x in X[:8]:
        o=eo.run({'image':mk(x)});f={k:v for k,v in o.items() if k in do.inp}
        for i in range(6): f[f'cache_kt_{i}']=np.zeros((1,8,64,0),np.float32)
        for k in do.inp:
            if k.startswith('cache_v'): f[k]=np.zeros((1,8,0,64),np.float32)
        bk=Book();st=0
        while len(bk.otsl)<200:
            f['tag']=np.array([[bk.tags[-1]]],np.int64);r=do.run(f)
            if share=='fresh': dv.r=dv.c.create_infer_request()
            dv.r.infer(f,share_inputs=share is True);q={n:dv.r.get_output_tensor(k).data.copy() for k,n in enumerate(dv.names)}
            d=float(np.abs(r['logits']-q['logits']).max());mx=max(mx,d);tot+=1;b=int(r['logits'].argmax()!=q['logits'].argmax());bad+=b
            by.setdefault(st,[]).append(d)
            if st==1 and x is X[0]: print('step1 per output',{n:(r[n].shape==q[n].shape,float(np.abs(r[n]-q[n]).max()) if r[n].shape==q[n].shape else q[n].shape) for n in r})
            if d>0.01 and x is not None and id(x) not in first: first.append(id(x));print('first difference > 0.01: table',X.index(x) if False else len(first),'step',st,'diff',d)
            st+=1
            if not bk.step(int(r['logits'][0].argmax()),r['hidden'][0].copy()): break
            for k,v in r.items():
                if k.startswith('out_cache'): f[k[4:]]=v
    print('teacher-forced share_inputs',share,'steps',tot,'argmax differs',bad,'max logit diff',mx,'by step',{k:round(max(v),4) for k,v in list(by.items())[:6]})

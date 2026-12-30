import json,os,sys,pickle,subprocess,time,glob
import numpy as np
import onnxruntime as ort
M,D,OUT=[os.path.abspath(p) for p in sys.argv[1:4]];BIN=sys.argv[4]
EXE='.exe' if os.name=='nt' else '';NC=os.cpu_count()
ld=lambda n:pickle.load(open(os.path.join(D,n+'.pkl'),'rb'));f=lambda a:np.ascontiguousarray(a.astype(np.float32))
mean=np.array([.485,.456,.406],np.float32)[:,None,None];S1=np.array([.229,.224,.225],np.float32)[:,None,None];S2=np.array([.47853944,.4732864,.47434163],np.float32)[:,None,None]
mm=os.path.join
K=int(os.environ.get('ITEMS','30'))
ly=[[('pixel_values',f(a)[None]/255)] for a,_ in ld('layout')[:K]]
tab=[]
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
for im in ld('tables')[:K]:
    a=np.asarray(Image.fromarray(im).resize((448,448),Image.BILINEAR)).astype(np.float32)/255
    tab.append([('image',f(((a-np.float32([.9424785,.9425468,.9429261]))/np.float32([.1791096,.179404,.1793166])).transpose(2,1,0)[None]))])
rec=[b for p in ld('rec') for b in p];rec=[rec[i] for i in np.random.RandomState(1).permutation(len(rec))[:K*2]]
C={'layout_int8':('layout_heron_int8.onnx',ly,4),'layout_fp32':('layout_heron.onnx',ly,4),
'det':('ocr_det.onnx',[[('x',f(d[:,:,::-1].transpose(2,0,1)[None])/np.float32(127.5)-1)] for d in ld('det')[:max(4,K//3)]],4),
'rec':('ocr_rec_v6.onnx',[[('x',f(b)/np.float32(127.5)-1)] for b in rec],1),
'cls':('ocr_textline_ori.onnx',[[('x',np.stack(ld('cls')[i:i+6]))] for i in range(0,min(len(ld('cls')),6*K),6)],1),
'pic':('picture_classifier.onnx',[[('input',f((f(x)/255-mean)/S2)[None])] for x in ld('pics')],4),
'orient':('pp_lcnet_doc_ori.onnx',[[('x',f((f(x)/255-mean)/S1)[None])] for x in ld('orient')[:K*2]],1),
'tatr':('tatr_mm32.onnx' if sys.platform.startswith('linux') and os.uname().machine=='aarch64' else 'tatr_structure_v1.1_fp16.onnx',[[('pixel_values',f((f(x)/255-mean)/S1)[None])] for x,_ in ld('tatr')[:K]],4),
'tf_enc':('tableformer/encoder.onnx',tab,4),
'mfr_enc':('pix2text_mfr/encoder_model.onnx',[[('pixel_values',f(x)[None]/np.float32(127.5)-1)] for x in ld('forms')[:K]],4)}
rng=np.random.RandomState(0);C['tf_bbox']=('tableformer/bbox.onnx',[[('enc_out',f(rng.randn(1,28,28,256))),('tag_h',f(rng.randn(60,512)))] for _ in range(10)],4)
dead=set()
import onnx
from onnx import helper as h,numpy_helper as nh,TensorProto as TP
def opm(name,node,inits,ins,outs):
    g=h.make_graph([node],name,[h.make_tensor_value_info(n,TP.FLOAT,s) for n,s in ins],[h.make_tensor_value_info(n,TP.FLOAT,s) for n,s in outs],[nh.from_array(v,k) for k,v in inits.items()])
    m=h.make_model(g,opset_imports=[h.make_opsetid('',17)],ir_version=8);p=mm(M,name+'.onnx');onnx.save(m,p);return name+'.onnx'
def R_(*s): return rng.randn(*s).astype(np.float32)
def conv(name,ci,co,k,sz,grp=1):
    f_=opm(name,h.make_node('Conv',['x','w','b'],['y'],kernel_shape=[k,k],pads=[k//2]*4,strides=[1,1],dilations=[1,1],group=grp),{'w':R_(co,ci//grp,k,k),'b':R_(co)},[('x',[1,ci,sz,sz])],[('y',[1,co,sz,sz])])
    C[name]=(f_,[[('x',R_(1,ci,sz,sz))] for _ in range(6)],4)
conv('op_conv3x3_128',128,128,3,80);conv('op_conv1x1_256',256,256,1,80);conv('op_dwconv5x5_192',192,192,5,80,192)
C['op_matmul_batched']=(opm('op_matmul_batched',h.make_node('MatMul',['a','b'],['y']),{},[('a',[8,784,64]),('b',[8,64,784])],[('y',[8,784,784])]),[[('a',R_(8,784,64)),('b',R_(8,64,784))] for _ in range(6)],4)
C['op_linear_512']=(opm('op_linear_512',h.make_node('MatMul',['a','w'],['y']),{'w':R_(512,1024)},[('a',[1,784,512])],[('y',[1,784,1024])]),[[('a',R_(1,784,512))] for _ in range(6)],4)
ONLY=os.environ.get('GROUPS_','').split()
R=open(mm(OUT,'rust.jsonl'),'a')
def emit(**k): R.write(json.dumps(k)+'\n');R.flush();print(json.dumps(k)[:700],flush=True)
def run(c,env=None,to=1500):
    e=dict(os.environ);e.update(env or {})
    try: p=subprocess.run(c,capture_output=True,text=True,timeout=to,env=e)
    except subprocess.TimeoutExpired: return {'error':'timeout'}
    for l in p.stdout.splitlines():
        if l.startswith('RESULT '): return json.loads(l[7:])
    return {'error':(p.stderr or p.stdout)[-400:],'code':p.returncode}
def summ(r):
    if 'error' in r: return r
    return {'load_s':round(r['load_s'],3),'med':float(np.median(r['ms'])),'p95':float(np.percentile(r['ms'],95)),'n':len(r['ms'])}
def outs(d,tag,r): return [[np.fromfile(mm(d,f'{tag}_{i}_{k}.bin'),np.float32).reshape(o['shape']) for k,o in enumerate(it)] for i,it in enumerate(r['outs'])]
for g,(mod,items,th) in C.items():
    if ONLY and g not in ONLY: continue
    th=min(th,NC);d=mm(OUT,'c_'+g);os.makedirs(d,exist_ok=True);path=mm(M,*mod.split('/'));it=[]
    for i,x in enumerate(items):
        q=[]
        for j,(n,a) in enumerate(x): fn=f'in_{i}_{j}.bin';a.tofile(mm(d,fn));q.append(dict(name=n,shape=list(a.shape),file=fn))
        it.append(q)
    json.dump(dict(model=path,items=it,pin='layout' in g),open(mm(d,'meta.json'),'w'))
    def sess(threads):
        so=ort.SessionOptions();so.intra_op_num_threads=threads;so.inter_op_num_threads=1;so.enable_cpu_mem_arena=False;so.log_severity_level=3
        so.add_session_config_entry('session.use_device_allocator_for_initializers','1')
        if 'layout' in g: so.add_free_dimension_override_by_name('batch',1)
        return ort.InferenceSession(path,so,providers=['CPUExecutionProvider'])
    base=None
    for rd in range(int(os.environ.get('ROUNDS','2'))):
        for t in sorted({1,th}):
            s=sess(t);w=[];o=[]
            for x in items: o.append(s.run(None,dict(x)))
            for x in items:
                z=dict(x);t0=time.perf_counter();s.run(None,z);w.append((time.perf_counter()-t0)*1e3)
            if base is None: base=o
            del s
            emit(group=g,arm='ort-python-wheel',threads=t,round=rd,med=float(np.median(w)),p95=float(np.percentile(w,95)),n=len(w))
            r=run([mm(BIN,'ortb'+EXE),d,str(t),'1'])
            z=summ(r)
            if 'error' not in r:
                b=outs(d,'ortb',r);z['maxdiff']=max(float(np.abs(p-q).max()) for u,v in zip(base,b) for p,q in zip(u,v) if p.shape==q.shape and p.size)
            emit(group=g,arm='ort-rust-static',threads=t,round=rd,**z)
            for cb in sorted(glob.glob(mm(BIN,'candleb*'))):
                if cb.endswith(('.d','.pdb')): continue
                if rd and g in dead: continue
                r=run([cb,d,'1'],{'RAYON_NUM_THREADS':str(t),'CANDLE_NUM_THREADS':str(t),'OMP_NUM_THREADS':str(t),'MKL_NUM_THREADS':str(t),'VECLIB_MAXIMUM_THREADS':str(t)});z=summ(r)
                if 'error' in r: dead.add(g)
                else:
                    b=outs(d,'candle',r);z['maxdiff']=max(float(np.abs(p-q).max()) for u,v in zip(base,b) for p,q in zip(u,v) if p.shape==q.shape and p.size);z['argmax_same']=all((p.argmax(-1)==q.argmax(-1)).all() for u,v in zip(base,b) for p,q in list(zip(u,v))[:1])
                emit(group=g,arm=os.path.basename(cb),threads=t,round=rd,**z)

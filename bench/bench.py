import json,os,sys,time,pickle,platform
import numpy as np
A=json.loads(sys.argv[1])
M,D=A['models'],A['data'];grp=A['group'];T=A['threads'];O=A.get('opt',{});eng=A['engine']
if sys.platform.startswith('linux'):
    def rss(): return int([l for l in open('/proc/self/status') if l.startswith('VmRSS')][0].split()[1])/1024
    def peak(): return int([l for l in open('/proc/self/status') if l.startswith('VmHWM')][0].split()[1])/1024
    def reset():
        try: open('/proc/self/clear_refs','w').write('5')
        except Exception: pass
else:
    import psutil;P=psutil.Process()
    def rss(): return P.memory_info().rss/2**20
    if os.name=='nt':
        def peak(): return P.memory_info().peak_wset/2**20
    else:
        import resource
        def peak(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
    def reset(): pass
arm_linux=sys.platform.startswith('linux') and platform.machine()=='aarch64'
class Ort:
    reg=False;gp=False
    def __init__(s,path,threads,role=''):
        import onnxruntime as ort
        so=ort.SessionOptions();so.intra_op_num_threads=threads;so.inter_op_num_threads=1;so.log_severity_level=3
        so.enable_cpu_mem_arena=bool(O.get('arena',0));so.enable_mem_pattern=role not in('dec','bbox') if O.get('mempat',1) else False
        if O.get('envarena'):
            if not Ort.reg:
                Ort.reg=True
                ort.create_and_register_allocator(ort.OrtMemoryInfo('Cpu',ort.OrtAllocatorType.ORT_ARENA_ALLOCATOR,0,ort.OrtMemType.DEFAULT),ort.OrtArenaCfg({'max_mem':0,'arena_extend_strategy':O['envarena']-1,'initial_chunk_size_bytes':-1,'max_dead_bytes_per_chunk':-1}))
            so.enable_cpu_mem_arena=True;so.add_session_config_entry('session.use_env_allocators','1')
        if O.get('pool') and threads>1:
            if not Ort.gp: Ort.gp=True;ort.set_global_thread_pool_sizes(threads,1)
            so.use_per_session_threads=False
        s.ro=None
        if O.get('shrink'): s.ro=ort.RunOptions();s.ro.add_run_config_entry('memory.enable_memory_arena_shrinkage','cpu:0')
        lv={'all':99,'basic':1,'ext':2,'none':0}[O.get('level','all')]
        so.graph_optimization_level=ort.GraphOptimizationLevel(lv) if lv!=99 else ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if not O.get('arena',0) or O.get('devinit'): so.add_session_config_entry('session.use_device_allocator_for_initializers','1')
        for k,v in O.get('cfg',{}).items(): so.add_session_config_entry(k,v)
        if 'layout' in path and O.get('batch',1)==1: so.add_free_dimension_override_by_name('batch',1)
        if O.get('par'): so.execution_mode=ort.ExecutionMode.ORT_PARALLEL;so.inter_op_num_threads=O['par']
        if O.get('cache'):
            c=os.path.join(O['cache'],os.path.basename(path)+f'.{threads}.opt.onnx')
            if os.path.exists(c): path=c;so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            else: so.optimized_model_filepath=c;so.add_session_config_entry('session.optimized_model_external_initializers_file_name',os.path.basename(c)+'.data')
        prov=O.get('providers') or ['CPUExecutionProvider']
        prov=[tuple(p) if isinstance(p,list) else p for p in prov]
        if O.get('xnn'): prov=[('XnnpackExecutionProvider',{'intra_op_num_threads':str(threads)}),'CPUExecutionProvider'];so.intra_op_num_threads=threads if O['xnn']==2 else 1;so.add_session_config_entry('session.intra_op.allow_spinning','0')
        if O.get('profile'): so.enable_profiling=True;so.profile_file_prefix=O['profile']+'_'+os.path.basename(path)
        s.ort=ort;s.s=ort.InferenceSession(path,so,providers=prov);s.names=[o.name for o in s.s.get_outputs()];s.inp=[i.name for i in s.s.get_inputs()]
        s.providers=s.s.get_providers()
    def run(s,f,want=None):
        n=want or s.names;return dict(zip(n,s.s.run(n,f,s.ro)))
    def runv(s,f,want=None):
        n=want or s.names
        return dict(zip(n,s.s.run_with_ort_values(n,f,s.ro)))
    def val(s,a): return s.ort.OrtValue.ortvalue_from_numpy(a)
    @staticmethod
    def num(v): return v.numpy()
class Ov:
    core=None
    def __init__(s,path,threads,role=''):
        import openvino as ov
        if Ov.core is None:
            Ov.core=ov.Core()
            if O.get('cache'): Ov.core.set_property({'CACHE_DIR':O['cache']})
        m=Ov.core.read_model(path)
        if 'layout' in path and O.get('batch',1)==1: m.reshape({m.input(0):[1,3,640,640]})
        c={'INFERENCE_NUM_THREADS':threads,'PERFORMANCE_HINT':'LATENCY','NUM_STREAMS':1}
        c.update({'INFERENCE_PRECISION_HINT':'f32'} if O.get('mix') else O.get('cfg',{}))
        if O.get('perf'): c['PERF_COUNT']=True
        s.c=Ov.core.compile_model(m,'CPU',c);s.r=s.c.create_infer_request();s.inp=[]
        import onnx;g=onnx.load(path,load_external_data=False).graph;ini={i.name for i in g.initializer};s.inp=[i.name for i in g.input if i.name not in ini];assert all(any(n in i.get_names() for i in s.c.inputs) for n in s.inp);s.names=[o.name for o in g.output];assert len(s.names)==len(s.c.outputs);s.providers=['OV '+str(s.c.get_property('INFERENCE_PRECISION_HINT'))]
    def run(s,f,want=None):
        s.r.infer(f,share_inputs=True)
        return {n:s.r.get_output_tensor(k).data.copy() for k,n in enumerate(s.names) if want is None or n in want}
    runv=run
    def val(s,a): return a
    @staticmethod
    def num(v): return v
E=Ort if eng=='ort' else Ov
def load(n): return pickle.load(open(os.path.join(D,n+'.pkl'),'rb'))
mp=lambda *a: os.path.join(M,*a)
f32=lambda a:a.astype(np.float32)
n=A.get('n')
from post import Book
def setup(grp,n):
    ST=None
    if grp.startswith('layout'):
        items=[a for a,_ in load('layout')[:n]];B=O.get('batch',1)
        X=[np.stack(items[i:i+B]) for i in range(0,len(items)-B+1,B)];mk=lambda x:f32(x)/255
        def build(): return E(mp('layout_heron_int8.onnx' if grp.endswith('int8') else 'layout_heron.onnx'),T)
        def go(m,x): return m.run({'pixel_values':x})
    elif grp=='det':
        X=load('det')[:n];mk=lambda d:f32(d[:,:,::-1].transpose(2,0,1)[None])/np.float32(127.5)-1
        def build(): return E(mp('ocr_det.onnx'),T)
        def go(m,x): return m.run({m.inp[0]:x})
    elif grp=='rec':
        X=[b for p in load('rec') for b in p];
        if n:
            r=np.random.RandomState(1).permutation(len(X))[:n*4];X=[X[i] for i in r]
        mk=lambda b:f32(b)/np.float32(127.5)-1
        def build(): return E(mp('ocr_rec_v6.onnx'),T)
        def go(m,x): return m.run({m.inp[0]:x})
    elif grp=='cls':
        z=load('cls');z=z[:n*6] if n else z;X=[np.stack(z[i:i+6]) for i in range(0,len(z),6)];mk=lambda x:x
        def build(): return E(mp('ocr_textline_ori.onnx'),T)
        def go(m,x): return m.run({m.inp[0]:x})
    elif grp in('pic','orient'):
        X=load('pics' if grp=='pic' else 'orient')[:n]
        mean=np.array([.485,.456,.406],np.float32)[:,None,None];std=np.array([.47853944,.4732864,.47434163] if grp=='pic' else [.229,.224,.225],np.float32)[:,None,None]
        mk=lambda x:((f32(x)/255-mean)/std)[None]
        def build(): return E(mp('picture_classifier.onnx' if grp=='pic' else 'pp_lcnet_doc_ori.onnx'),T)
        def go(m,x): return m.run({m.inp[0]:x})
    elif grp=='tatr':
        X=[a for a,_ in load('tatr')[:n]]
        mean=np.array([.485,.456,.406],np.float32)[:,None,None];std=np.array([.229,.224,.225],np.float32)[:,None,None]
        mk=lambda x:((f32(x)/255-mean)/std)[None]
        alt=os.path.join(M,'tatr_mm32.onnx')
        def build(): return E(alt if arm_linux and os.path.exists(alt) and not O.get('raw_tatr') else mp('tatr_structure_v1.1_fp16.onnx'),T)
        def go(m,x): return m.run({'pixel_values':x})
    elif grp=='tf':
        X=load('tables')[:n]
        MEAN=np.array([0.94247851,0.94254675,0.94292611],np.float32);STD=np.array([0.17910956,0.17940403,0.17931663],np.float32)
        def mk(im):
            h,w,_=im.shape
            def ax(k):
                f=(np.arange(448,dtype=np.float32)+.5)*np.float32(k/448)-np.float32(.5);fl=np.floor(f);return np.clip(fl.astype(int),0,k-1),np.clip(fl.astype(int)+1,0,k-1),(f-fl)
            y0,y1,wy=ax(h);x0,x1,wx=ax(w);I=f32(im);wx=wx[None,:,None];wy=wy[:,None,None]
            v=(I[y0][:,x0]*(1-wx)+I[y0][:,x1]*wx)*(1-wy)+(I[y1][:,x0]*(1-wx)+I[y1][:,x1]*wx)*wy
            return np.ascontiguousarray((((v/255)-MEAN)/STD).transpose(2,1,0)[None].astype(np.float32))
        DT=O.get('dec_threads',1)
        def build(): return (E(mp('tableformer','encoder.onnx'),T,'enc'),E(mp('tableformer','decoder_kv_layers.onnx'),min(DT,T),'dec'),E(mp('tableformer','bbox.onnx'),T,'bbox'))
        ST={'enc':[], 'step':[], 'bbox':[], 'dec':[]}
        def go(m,x):
            e,d,b=m;t=time.perf_counter()
            o=e.runv({'image':e.val(x)},[k for k in e.names if k.startswith(('cross_kt','cross_v_')) or k=='enc_out'])
            t1=time.perf_counter();ST['enc'].append(t1-t)
            f={k:v for k,v in o.items() if k in d.inp}
            for i in range(6): f[f'cache_kt_{i}']=d.val(np.zeros((1,8,64,0),np.float32))
            for k in d.inp:
                if k.startswith('cache_v'): f[k]=d.val(np.zeros((1,8,0,64),np.float32))
            bk=Book();raws=[]
            while len(bk.otsl)<1024:
                f['tag']=d.val(np.array([[bk.tags[-1]]],np.int64))
                r=d.runv(f)
                raw=int(d.num(r['logits'])[0].argmax());raws.append(raw)
                if not bk.step(raw,d.num(r['hidden'])[0].copy()): break
                for k,v in r.items():
                    if k.startswith('out_cache'): f[k[4:]]=v
            t2=time.perf_counter();ST['dec'].append(t2-t1);ST['step'].append((t2-t1)/max(1,len(raws)))
            bx=[];cl=[];H=np.stack(bk.h) if bk.h else np.zeros((0,512),np.float32)
            for i in range(0,len(H),256):
                r=b.runv({'enc_out':o['enc_out'],'tag_h':b.val(H[i:i+256])});bx.append(b.num(r['boxes']));cl.append(b.num(r['classes']))
            ST['bbox'].append(time.perf_counter()-t2)
            return {'otsl':np.array(bk.otsl),'boxes':np.concatenate(bx) if bx else H[:,:4],'classes':np.concatenate(cl) if cl else H[:,:3],'enc_out':np.array(e.num(o['enc_out']))}
    elif grp=='mfr':
        X=load('forms')[:n];mk=lambda x:((f32(x)/255-np.float32(.5))/np.float32(.5))[None]
        ST={'enc':[], 'step':[], 'dec':[]};CAP=O.get('cap',1024)
        def build(): return (E(mp('pix2text_mfr','encoder_model.onnx'),T,'menc'),E(mp('pix2text_mfr','decoder_model.onnx'),O.get('dec_threads') or T,'mdec'))
        def go(m,x):
            e,d=m;t=time.perf_counter();o=e.runv({'pixel_values':e.val(x)});h=o['last_hidden_state'];t1=time.perf_counter();ST['enc'].append(t1-t)
            ids=[1]
            while len(ids)<CAP:
                r=d.runv({'input_ids':d.val(np.array([ids],np.int64)),'encoder_hidden_states':h})
                k=int(d.num(r['logits'])[0,-1].argmax())
                if k==2: break
                ids.append(k)
            t2=time.perf_counter();ST['dec'].append(t2-t1);ST['step'].append((t2-t1)/len(ids))
            return {'ids':np.array(ids[1:]),'hidden':np.array(e.num(h))}
    return X,mk,build,go,ST
X,mk,build,go,ST=setup(grp,n) if __name__=='__main__' else (0,0,0,0,0)
def main():
    XI=[mk(x) for x in X[:1]]
    r0=rss();c0=time.process_time();t0=time.perf_counter()
    m=build();load_s=time.perf_counter()-t0;load_cpu=time.process_time()-c0;r1=rss()
    t=time.perf_counter();go(m,XI[0]);first=time.perf_counter()-t
    if ST:
        for v in ST.values(): v.clear()
    if len(X)>1: go(m,mk(X[1]))
    if ST:
        for v in ST.values(): v.clear()
    if A.get('gate'):
        open(A['gate']+f".r{A['id']}",'w').close()
        while not os.path.exists(A['gate']+'.go'): time.sleep(.002)
    fh=open(A['save'],'wb') if A.get('save') else None
    W=[];cpu=0.;tb=time.perf_counter()
    warm=A.get('repeat',1)
    for rep in range(warm):
        for i,x in enumerate(X):
            a=mk(x);c=time.process_time();t=time.perf_counter();o=go(m,a);W.append(time.perf_counter()-t);cpu+=time.process_time()-c
            if fh and rep==0:
                if grp=='det':
                    from post import det_boxes
                    k=list(o)[0];p=o[k][0,0];o={'boxes':det_boxes(p)[0]}
                    if i<30: o['map']=p.astype(np.float32)
                if grp=='rec':
                    p=o[list(o)[0]];o={'arg':p.argmax(-1).astype(np.int32),'max':p.max(-1)}
                pickle.dump(o,fh,protocol=5)
    wall=time.perf_counter()-tb
    q=lambda v,p:float(np.percentile(np.array(v)*1000,p))
    R=dict(load_s=load_s,load_cpu=load_cpu,first_ms=first*1000,med_ms=q(W,50),p95_ms=q(W,95),mean_ms=float(np.mean(W)*1000),cpu_ms=cpu/len(W)*1000,n=len(W),rss_load=r1-r0,rss_base=r0,peak=peak(),rss_end=rss(),busy_s=float(np.sum(W)),wall=wall)
    if ST: R['stages']={k:q(v,50) for k,v in ST.items()};R['stage_mean']={k:float(np.mean(v)*1000) for k,v in ST.items()}
    mm=m[0] if isinstance(m,tuple) else m;R['prov']=mm.providers
    if O.get('perf'):
        import collections
        R['perf']=[]
        for z in(m if isinstance(m,tuple) else (m,)):
            q=collections.Counter();N=collections.Counter()
            for i in z.r.get_profiling_info(): q[i.node_type+' '+i.exec_type]+=i.real_time.total_seconds()*1000;N[i.node_type+' '+i.exec_type]+=1
            R['perf'].append([(k,round(v,1),N[k]) for k,v in q.most_common(8)])
    if O.get('profile'):
        for z in(m if isinstance(m,tuple) else (m,)): z.s.end_profiling()
    print('RESULT '+json.dumps(R))
if __name__=='__main__': main()

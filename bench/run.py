import json,os,sys,subprocess,time,platform,shutil
import numpy as np
C=json.load(open(sys.argv[1]));H=os.path.dirname(os.path.abspath(__file__))
M,D,OUT=[os.path.abspath(p) for p in sys.argv[2:5]];os.makedirs(OUT,exist_ok=True)
GR=os.environ.get('GROUPS_','').split() or C['groups']
TL=float(os.environ.get('LIMIT_MIN','300'))*60;T0=time.time()
LOG=open(os.path.join(OUT,'results.jsonl'),'a')
NC=os.cpu_count();LIN=sys.platform.startswith('linux')
def cmd(arm,grp,th,**k):
    a=C['arms'][arm]
    if 'only' in a and not any(z in PLAT for z in a['only']): return None
    if 'groups' in a and grp not in a['groups']: return None
    if any(x[0] in PLAT and x[1]==grp and arm.startswith(x[2]) for x in C.get('skip',[])): return None
    opt=dict(a.get('opt',{}))
    if opt.get('cache'): opt['cache']=os.path.join(OUT,'cache_'+arm);os.makedirs(opt['cache'],exist_ok=True)
    if opt.get('profile'): opt['profile']=os.path.join(OUT,'prof_'+arm)
    s=dict(models=M,data=D,group=grp,threads=th,opt=opt,engine=a.get('engine','ort'),**k)
    e=dict(os.environ)
    if LIN and not a.get('stockmalloc'): e['MALLOC_MMAP_THRESHOLD_']=str(4<<20)
    e.update(a.get('env',{}))
    if a.get('pkg')=='custom': e['LD_LIBRARY_PATH']=os.path.join(H,'..','solibs');e['OMP_NUM_THREADS']=str(th)
    pp=[os.path.join(H,'..','pkgs',a['pkg'])] if a.get('pkg') else [];e['PYTHONPATH']=os.pathsep.join(pp+[H])
    return [sys.executable,os.path.join(H,'page.py' if grp.startswith('page') else 'bench.py'),json.dumps(s)],e
PLAT=(sys.platform+'-'+platform.machine()).lower()
def parse(p,to):
    try: o,er=p.communicate(timeout=to)
    except subprocess.TimeoutExpired: p.kill();p.communicate();return {'error':'timeout'}
    for l in o.splitlines():
        if l.startswith('RESULT '): return json.loads(l[7:])
    return {'error':(er or o)[-700:],'code':p.returncode}
def emit(**k):
    k['t']=round(time.time()-T0);LOG.write(json.dumps(k)+'\n');LOG.flush()
    print(json.dumps({x:(round(v,2) if isinstance(v,float) else v) for x,v in k.items() if x not in('rss_base','rss_end','wall','busy_s','prov')})[:900],flush=True)
def one(arm,grp,th,**k):
    c=cmd(arm,grp,th,**k)
    if not c: return None
    p=subprocess.Popen(c[0],env=c[1],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True);return parse(p,1500 if k.get('save') else 420)
def two(arm,grp,th,n,procs=2):
    g=os.path.join(OUT,f'gate{time.time_ns()}');ps=[]
    for i in range(procs):
        c=cmd(arm,grp,th,n=n,gate=g,id=i)
        if not c: return None
        ps.append(subprocess.Popen(c[0],env=c[1],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True))
    t=time.time()
    while not all(os.path.exists(f'{g}.r{i}') for i in range(procs)) and time.time()-t<600 and all(p.poll() is None for p in ps): time.sleep(.01)
    open(g+'.go','w').close();rs=[parse(p,420) for p in ps]
    if any('error' in r for r in rs): return {'error':[r.get('error') for r in rs]}
    return dict(items_s=sum(r['n']/r['busy_s'] for r in rs),med_ms=float(np.mean([r['med_ms'] for r in rs])),p95_ms=max(r['p95_ms'] for r in rs),cpu_ms=float(np.mean([r['cpu_ms'] for r in rs])),peak=max(r['peak'] for r in rs))
OURS={'cls':1,'orient':1,'rec':1}
from compare import compare
for grp in GR:
    # accuracy
    base=None
    for arm in C.get('acc',[]):
        if time.time()-T0>TL: break
        sv=os.path.join(OUT,f'{grp}_{arm}.pkl');th=C['arms'][arm].get('threads') or OURS.get(grp,4)
        r=one(arm,grp,min(th,NC),save=sv,n=C['arms'][arm].get('acc_n',{}).get(grp))
        if r is None: continue
        if 'error' not in r:
            if base is None: base=sv
            else:
                try: r['cmp']=compare(grp,base,sv,D)
                except Exception as e: r['cmp']={'error':repr(e)}
                os.remove(sv)
        emit(kind='acc',group=grp,arm=arm,threads=min(th,NC),**r)
    if base: os.remove(base)
    for rd in range(C.get('rounds',2)):
        for th in C.get('threads',[]):
            if th>NC: continue
            arms=C['time'] if rd%2==0 else C['time'][::-1]
            if th!=min(OURS.get(grp,4),NC): arms=[a for a in arms if a in C.get('sweep',C['time'])]
            for arm in arms:
                if time.time()-T0>TL: break
                r=one(arm,grp,th,n=C['n'].get(grp,20))
                if r: emit(kind='time',group=grp,arm=arm,threads=th,round=rd,**r)
        for th in C.get('pair',[]):
            for arm in C.get('pair_arms',[]):
                if time.time()-T0>TL: break
                r=two(arm,grp,th,C['n'].get(grp,20))
                if r: emit(kind='pair',group=grp,arm=arm,threads=th,round=rd,**r)

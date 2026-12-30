import io,os,sys,json,math,urllib.request
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import pypdfium2 as pdfium
import cv2
out,models=sys.argv[1],sys.argv[2]
NP=int(os.environ.get('N_PAGES','220'));NC=int(os.environ.get('N_CROPS','210'))
os.makedirs(out,exist_ok=True)
SHA='0daf93102e2efce76c3e11a274a5e0d0969391d3'
shard='data/test-00001-of-00006.parquet'
p=os.path.join(out,'shard.parquet')
if not os.path.exists(p):
    urllib.request.urlretrieve(f'https://huggingface.co/datasets/docling-project/DocLayNet-v1.2/resolve/{SHA}/{shard}',p)
f=pq.ParquetFile(p)
N=f.metadata.num_rows
def rgb(im): return np.asarray(im.convert('RGB'),dtype=np.uint8)
def chw(a): return np.ascontiguousarray(a.transpose(2,0,1))
pages=[];tables=[];tatr=[];forms=[];pics=[];orient=[];counts=[]
rowi=0
np.random.seed(0)
order=set(np.random.permutation(N)[:NP].tolist())
def cat(name): return name
CAT={1:'Caption',2:'Footnote',3:'Formula',4:'List-item',5:'Page-footer',6:'Page-header',7:'Picture',8:'Section-header',9:'Table',10:'Text',11:'Title'}
def render(pg,scale): return pg.render(scale=scale).to_pil().convert('RGB')
def tatr_crop(img2,b,k,W,H):
    m=4.0
    c=img2.crop((max(0,int((b[0]-m)*k)),max(0,int((b[1]-m)*k)),min(img2.width,math.ceil((b[2]+m)*k)),min(img2.height,math.ceil((b[3]+m)*k))))
    q=Image.new('RGB',(c.width+40,c.height+40),(255,255,255));q.paste(c,(20,20));return c,q
for batch in f.iter_batches(batch_size=16,columns=['bboxes','category_id','metadata','pdf']):
    for r in batch.to_pylist():
        i=rowi;rowi+=1
        cats=[CAT.get(c,'?') for c in r['category_id']]
        want=i in order
        if not want and not((len(tables)<NC and 'Table' in cats)or(len(forms)<NC and 'Formula' in cats)or(len(pics)<NC and 'Picture' in cats)): continue
        try:
            doc=pdfium.PdfDocument(r['pdf']);pg=doc[0];W,H=pg.get_size()
            if max(W,H)>1400 or min(W,H)<200: continue
            img=render(pg,2.0)
        except Exception as e:
            print('skip',i,e);continue
        sx,sy=W/r['metadata']['coco_width'],H/r['metadata']['coco_height']
        boxes=[(b[0]*sx,b[1]*sy,(b[0]+b[2])*sx,(b[1]+b[3])*sy) for b in r['bboxes']]
        if want:
            one=render(pg,1.5).resize((max(1,round(W)),max(1,round(H))),Image.BICUBIC)
            la=chw(rgb(one.resize((640,640),Image.BILINEAR)))
            w,h=img.size;ratio=736/min(w,h) if min(w,h)<736 else 1.0
            if max(w,h)*ratio>2000: ratio=2000/max(w,h)
            dw,dh=[int(round(int(v*ratio)/32)*32) for v in(w,h)]
            d=rgb(img.resize((dw,dh),Image.BILINEAR))
            pages.append((la,(W,H),d,rgb(img)))
            counts.append({k:cats.count(k) for k in('Table','Picture','Formula')})
        for b,c in zip(boxes,cats):
            if b[2]-b[0]<12 or b[3]-b[1]<8: continue
            if c=='Table' and len(tables)<NC:
                s=1024/img.height;p1=img.resize((int(img.width*s),1024),Image.BOX)
                k=1024/H
                cr=p1.crop((max(0,int(b[0]*k)),max(0,int(b[1]*k)),min(p1.width,int(b[2]*k)),min(1024,int(b[3]*k))))
                if min(cr.size)<8: continue
                tables.append(rgb(cr))
                raw,q=tatr_crop(img,b,2.0,W,H)
                f0=1000/max(q.size);tatr.append((chw(rgb(q.resize((max(1,round(q.width*f0)),max(1,round(q.height*f0))),Image.BILINEAR))),q.size))
                if len(orient)<4*60:
                    for a in(0,90,180,270):
                        t=raw.rotate(a,expand=True);g=256/min(t.size)
                        t=t.resize((max(224,round(t.width*g)),max(224,round(t.height*g))),Image.BILINEAR)
                        l,tp=(t.width-224)//2,(t.height-224)//2
                        orient.append(chw(rgb(t.crop((l,tp,l+224,tp+224)))[:,:,::-1]))
            elif c=='Formula' and len(forms)<NC:
                im3=render(pg,3.0)
                cr=im3.crop((max(0,int(b[0]*3-6)),max(0,int(b[1]*3-6)),int(b[2]*3+6),int(b[3]*3+6))).convert('L').convert('RGB')
                forms.append(chw(rgb(cr.resize((384,384),Image.BICUBIC))))
            elif c=='Picture' and len(pics)<NC and min(b[2]-b[0],b[3]-b[1])>=16:
                pics.append(chw(rgb(img.crop(tuple(int(v*2) for v in b)).resize((224,224),Image.BILINEAR))))
    if len(pages)>=NP and min(len(tables),len(forms),len(pics))>=NC: break
import onnxruntime as ort
so=ort.SessionOptions();det=ort.InferenceSession(os.path.join(models,'ocr_det.onnx'),so,providers=['CPUExecutionProvider'])
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from post import det_boxes
rec=[];cls=[];nl=0;NL=int(os.environ.get('N_LINES','700'))
for la,_,d,im in pages:
    if nl>=NL: break
    x=(d[:,:,::-1].transpose(2,0,1)[None]/127.5-1).astype(np.float32)
    pm=det.run(None,{'x':x})[0][0,0]
    bs,_=det_boxes(pm)
    kx,ky=im.shape[1]/d.shape[1],im.shape[0]/d.shape[0]
    lines=[]
    for (l,t,r,b) in bs:
        c=im[int(t*ky):int(math.ceil(b*ky)),int(l*kx):int(math.ceil(r*kx))]
        if c.shape[0]<6 or c.shape[1]<6: continue
        if c.shape[0]>1.5*c.shape[1]: c=np.rot90(c)
        lines.append(np.ascontiguousarray(c))
    groups={}
    for c in lines:
        w=int(min(16384,max(8,round(c.shape[1]*48/c.shape[0]))))
        groups.setdefault(w,[]).append(chw(np.asarray(Image.fromarray(c).resize((w,48),Image.BILINEAR))))
        if len(cls)<600:
            q=c if len(cls)%2==0 else np.ascontiguousarray(c[::-1,::-1])
            rw=min(160,max(1,math.ceil(80*q.shape[1]/q.shape[0])))
            z=np.zeros((3,80,160),np.float32);a=np.asarray(Image.fromarray(q).resize((rw,80),Image.BILINEAR))
            z[:,:,:rw]=(a[:,:,::-1]/127.5-1).transpose(2,0,1);cls.append(z)
    page=[]
    for w in sorted(groups):
        g=groups[w]
        for j in range(0,len(g),16): page.append(np.stack(g[j:j+16]))
    rec.append(page);nl+=len(lines)
import pickle
def dump(n,o):
    with open(os.path.join(out,n+'.pkl'),'wb') as fh: pickle.dump(o,fh,protocol=5)
dump('layout',[(a,s) for a,s,_,_ in pages]);dump('det',[d for _,_,d,_ in pages])
dump('tables',tables);dump('tatr',tatr);dump('forms',forms);dump('pics',pics);dump('orient',orient);dump('rec',rec);dump('cls',cls)
info=dict(rows=N,pages=len(pages),tables=len(tables),formulas=len(forms),pictures=len(pics),orient=len(orient),rec_lines=nl,rec_pages=len(rec),cls=len(cls),counts=counts)
json.dump(info,open(os.path.join(out,'info.json'),'w'));print({k:v for k,v in info.items() if k!='counts'})
print('per page',{k:sum(c[k] for c in counts)/max(1,len(counts)) for k in('Table','Picture','Formula')})
f.close()
try: os.remove(p)
except OSError: pass

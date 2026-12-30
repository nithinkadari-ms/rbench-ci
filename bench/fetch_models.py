import json,hashlib,os,sys,urllib.request
m=json.load(open(sys.argv[1])); d=sys.argv[2]
for f in m['files']:
    p=os.path.join(d,f['path']); os.makedirs(os.path.dirname(p) or '.',exist_ok=True)
    if not (os.path.exists(p) and os.path.getsize(p)==f['size']):
        urllib.request.urlretrieve(f['url'],p)
    h=hashlib.sha256(open(p,'rb').read()).hexdigest()
    assert h==f['sha256'],(f['path'],h)
print('ok')

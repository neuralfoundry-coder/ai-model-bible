import re,sys,json,time,urllib.request,urllib.parse,xml.etree.ElementTree as ET,unicodedata
src=sys.argv[1]
lines=[l.strip() for l in open(src) if l.startswith('- [')]
def norm(s):
    s=unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode().lower()
    return re.findall(r'[a-z0-9]+',s)
def overlap(t,line):
    w=[x for x in norm(t) if len(x)>2]; L=set(norm(line))
    return sum(x in L for x in w)/max(1,len(w))
ents=[]
for l in lines:
    m=re.match(r'- \[([^\]]+)\]\s*(.*)',l); key,rest=m.groups()
    ax=re.search(r'arXiv:(\d{4}\.\d{4,5})',rest)
    yr=re.findall(r'(19|20)(\d\d)',rest); 
    ents.append(dict(key=key,line=rest,ax=ax.group(1) if ax else None))
out=[]
axs=[e for e in ents if e['ax']]
NS={'a':'http://www.w3.org/2005/Atom'}
for i in range(0,len(axs),40):
    b=axs[i:i+40]
    url='http://export.arxiv.org/api/query?max_results=50&id_list='+','.join(e['ax'] for e in b)
    x=ET.fromstring(urllib.request.urlopen(url,timeout=60).read())
    got={}
    for en in x.findall('a:entry',NS):
        id_=en.find('a:id',NS).text.split('/abs/')[-1].split('v')[0]
        got[id_]=(en.find('a:title',NS).text.replace('\n',' '),[a.find('a:name',NS).text for a in en.findall('a:author',NS)],en.find('a:published',NS).text[:4])
    for e in b:
        g=got.get(e['ax'])
        if not g: out.append(('AX-NOTFOUND',e['key'],e['ax'],'')); continue
        t,au,y=g; ov=overlap(t,e['line'])
        fa=norm(au[0].split()[-1])[0] if au else ''
        kf=norm(e['key'].split()[0])[0]
        ok_a = fa in norm(e['line'][:80]) or kf in norm(' '.join(au))
        st='OK' if ov>=0.6 and (ok_a or len(au)>30 or 'team' in e['line'][:40].lower()) else 'AX-MISMATCH'
        out.append((st,e['key'],e['ax'],f'{t} | {au[0] if au else ""} | {y} | ov={ov:.2f}'))
    time.sleep(3)
for e in ents:
    if e['ax']: continue
    q=urllib.parse.quote(e['line'][:300])
    try:
        r=json.load(urllib.request.urlopen(urllib.request.Request(f'https://api.crossref.org/works?rows=3&query.bibliographic={q}',headers={'User-Agent':'refcheck/0.1'}),timeout=60))
        its=r['message']['items']
    except Exception as ex: out.append(('CR-ERR',e['key'],'',str(ex))); continue
    best=max(its,key=lambda it:overlap((it.get('title') or [''])[0],e['line']),default=None)
    if not best: out.append(('CR-NOTFOUND',e['key'],'','')); continue
    t=(best.get('title') or [''])[0]; ov=overlap(t,e['line'])
    y=str((best.get('issued',{}).get('date-parts') or [[None]])[0][0])
    st='OK' if ov>=0.7 and y in e['line'] else ('CR-WEAK' if ov>=0.7 else 'CR-NOTFOUND')
    out.append((st,e['key'],'',f'{t} | {y} | ov={ov:.2f}'))
json.dump(out,open('result.json','w'),ensure_ascii=False,indent=0)
from collections import Counter; print(Counter(o[0] for o in out))
for o in out:
    if o[0]!='OK': print(o)

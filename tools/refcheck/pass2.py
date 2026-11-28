import re,sys,json,time,urllib.request,urllib.parse,xml.etree.ElementTree as ET,unicodedata
res=json.load(open('result.json'))
src=[l.strip() for l in open(sys.argv[1]) if l.startswith('- [')]
line={re.match(r'- \[([^\]]+)\]',l).group(1):l for l in src}
def norm(s):
    s=unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode().lower(); return re.findall(r'[a-z0-9]+',s)
def ov(a,b):
    w=[x for x in norm(a) if len(x)>2]; L=set(norm(b)); return sum(x in L for x in w)/max(1,len(w))
def title(l):
    l=re.sub(r'^- \[[^\]]+\]\s*','',l); l=re.sub(r'\([^)]*\)','',l)
    segs=[s for s in re.split(r'\.\s+|\*',l) if len(norm(s))>=3 and not re.search(r'외$|^[A-Z][a-z]+, [A-Z]',s)]
    return max(segs,key=len) if segs else l
NS={'a':'http://www.w3.org/2005/Atom'}
out=[]
for st,key,ax,info in res:
    if st=='OK' or ax: out.append([st,key,ax,info,'']); continue
    l=line[key]; t=title(l); best=None
    try:
        q=urllib.parse.quote('ti:"'+' '.join(norm(t)[:12])+'"')
        x=ET.fromstring(urllib.request.urlopen(f'http://export.arxiv.org/api/query?max_results=3&search_query={q}',timeout=60).read())
        for en in x.findall('a:entry',NS):
            tt=en.find('a:title',NS).text.replace('\n',' ')
            if ov(t,tt)>=0.8 and ov(tt,l)>=0.6: best=('AX',tt,en.find('a:published',NS).text[:4],en.find('a:id',NS).text); break
    except Exception as e: pass
    time.sleep(3)
    if not best:
        try:
            r=json.load(urllib.request.urlopen(urllib.request.Request('https://api.crossref.org/works?rows=5&query.bibliographic='+urllib.parse.quote(t),headers={'User-Agent':'refcheck/0.1 (mailto:none@example.org)'}),timeout=60))
            for it in r['message']['items']:
                tt=(it.get('title') or [''])[0]
                if tt and ov(t,tt)>=0.8 and ov(tt,l)>=0.6:
                    best=('CR',tt,str(it['issued']['date-parts'][0][0]),it.get('DOI')); break
        except Exception as e: print('err',key,e,file=sys.stderr)
        time.sleep(1.2)
    if best:
        yrs=re.findall(r'(?:19|20)\d\d',l)
        s2='OK2' if best[2] in yrs else 'YEARDIFF'
        out.append([s2,key,'',' | '.join(best),t])
    else: out.append(['NOTFOUND',key,'','',t])
json.dump(out,open('result2.json','w'),ensure_ascii=False,indent=0)
from collections import Counter; print(Counter(o[0] for o in out))
for o in out:
    if o[0] not in('OK','OK2'): print(o)

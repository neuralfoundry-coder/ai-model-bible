import re,sys,json,time,urllib.request,urllib.parse,xml.etree.ElementTree as ET,unicodedata
r2=json.load(open('result2.json'))
src=[l.strip() for l in open(sys.argv[1]) if l.startswith('- [')]
line={re.match(r'- \[([^\]]+)\]',l).group(1):l for l in src}
def norm(s):
    s=unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode().lower(); return re.findall(r'[a-z0-9]+',s)
NS={'a':'http://www.w3.org/2005/Atom'}
for o in r2:
    if o[0]!='NOTFOUND': continue
    key=o[1]; l=line[key]; au=norm(key.split()[0])
    t=re.sub(r'\([^)]*\)','',o[4]); w=[x for x in norm(t) if len(x)>2][:6]
    if not au or not w: print('SKIP',key); continue
    q='au:'+au[0]+' AND '+' AND '.join('ti:'+x for x in w)
    try:
        x=ET.fromstring(urllib.request.urlopen('http://export.arxiv.org/api/query?max_results=3&search_query='+urllib.parse.quote(q),timeout=60).read())
        es=x.findall('a:entry',NS)
        if es:
            en=es[0]; print('FOUND',key,'|',en.find('a:title',NS).text.replace('\n',' '),'|',en.find('a:published',NS).text[:4],'|',en.find('a:id',NS).text)
        else: print('NONE',key)
    except Exception as e: print('ERR',key,e)
    time.sleep(3)

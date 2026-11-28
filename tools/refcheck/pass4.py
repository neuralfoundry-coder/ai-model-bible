import sys,json,time,urllib.request,urllib.parse,xml.etree.ElementTree as ET,re
NS={'a':'http://www.w3.org/2005/Atom'}
def n(s): return re.sub(r'[^a-z0-9]','',s.lower())
for l in open('titles.tsv'):
    k,t=l.rstrip('\n').split('\t'); hit=None
    try:
        x=ET.fromstring(urllib.request.urlopen('http://export.arxiv.org/api/query?max_results=5&search_query='+urllib.parse.quote('ti:"'+re.sub(r'[^\w\s]',' ',t)+'"'),timeout=60).read())
        for en in x.findall('a:entry',NS):
            if n(en.find('a:title',NS).text)==n(t): hit=('arXiv',en.find('a:published',NS).text[:4],en.find('a:id',NS).text); break
    except Exception as e: pass
    time.sleep(3)
    if not hit:
        try:
            r=json.load(urllib.request.urlopen(urllib.request.Request('https://api.crossref.org/works?rows=10&query.title='+urllib.parse.quote(t),headers={'User-Agent':'refcheck/0.1 (mailto:none@example.org)'}),timeout=60))
            for it in r['message']['items']:
                if n((it.get('title') or [''])[0])==n(t): hit=('crossref',str(it['issued']['date-parts'][0][0]),it.get('container-title',[''])[0][:40]+' '+it.get('DOI','')); break
        except Exception as e: hit=('ERR',str(e),'')
        time.sleep(1.5)
    print(k,'|',hit)

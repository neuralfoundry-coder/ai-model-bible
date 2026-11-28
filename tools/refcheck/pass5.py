import json,urllib.request,urllib.parse,re,time
def n(s): return re.sub(r'[^a-z0-9]','',(s or '').lower())
T=dict(l.rstrip('\n').split('\t') for l in open('titles.tsv'))
for k in [l.strip() for l in open('redo.txt')]:
    t=T[k]
    r=json.load(urllib.request.urlopen('https://api.openalex.org/works?per-page=10&search='+urllib.parse.quote(t),timeout=60))
    hit=[(w['publication_year'],(w.get('primary_location') or {}).get('source') and w['primary_location']['source']['display_name']) for w in r['results'] if n(w['title'])==n(t)]
    print(k,'|',hit[:3]); time.sleep(0.5)

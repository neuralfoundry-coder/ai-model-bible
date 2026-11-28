# SVG generators for chapters 44-52
import html
E=html.escape
PAL=["#2563EB","#F59E0B","#10B981","#7C3AED","#DC2626","#64748B","#0891B2","#DB2777"]
LIGHT={"#2563EB":"#DBEAFE","#F59E0B":"#FEF3C7","#10B981":"#D1FAE5","#7C3AED":"#EDE9FE","#DC2626":"#FEE2E2","#64748B":"#E2E8F0","#0891B2":"#CFFAFE","#DB2777":"#FCE7F3"}
def head(h,title,sub=None):
    s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {h}" font-family="Pretendard, sans-serif">\n<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#475569"/></marker></defs>\n<rect width="760" height="{h}" fill="#F8FAFC"/>\n<text x="380" y="30" text-anchor="middle" font-size="18" font-weight="700" fill="#0F172A">{E(title)}</text>\n'
    if sub: s+=f'<text x="380" y="50" text-anchor="middle" font-size="12" fill="#64748B">{E(sub)}</text>\n'
    return s
def tw(t,fs):
    return sum((fs*0.98 if ord(ch)>0x1100 else fs*0.6) for ch in t)
def lineage(path,title,y0,y1,lanes,links=(),sub=None,boxw=None):
    L=112;R=748;top=70
    X=lambda t:L+12+(t-y0)/(y1-y0)*(R-L-40)
    # placement
    plan=[]
    for (ll,c,items) in lanes:
        placed=[]
        for it in sorted(items,key=lambda z:z[0]):
            t,lab=it[0],it[1]; sl=it[2] if len(it)>2 else ""
            w=max(tw(lab,11),tw(sl,9))+14; x=X(t)
            x=min(max(x,L+w/2+2),R-w/2)
            for off in (0,-1,1,-2,2):
                if all(not(abs(off-o)==0 and abs(x-px)<(w+pw)/2+4) for (px,pw,o,*_) in placed): break
            placed.append((x,w,off,lab,sl,t))
        used=sorted(set(p[2] for p in placed)); lo=min(used);hi=max(used)
        plan.append((ll,c,placed,lo,hi))
    BH=32;STEP=36
    ys=[];y=top
    for (ll,c,placed,lo,hi) in plan:
        lh=(hi-lo)*STEP+BH+18
        ys.append(y+(-lo)*STEP+BH/2+9); y+=lh
    h=y+40
    s=head(h,title,sub)
    for yr in range(int(y0),int(y1)+1):
        x=X(yr); s+=f'<line x1="{x:.1f}" y1="{top-6}" x2="{x:.1f}" y2="{h-34}" stroke="#E2E8F0" stroke-width="1"/>\n<text x="{x:.1f}" y="{h-16}" text-anchor="middle" font-size="11" fill="#64748B">{yr}</text>\n'
    pos={}
    for (ll,c,placed,lo,hi),cy in zip(plan,ys):
        mid=cy+(lo+hi)/2*STEP
        s+=f'<rect x="8" y="{mid-16}" width="96" height="32" rx="8" fill="{c}"/><text x="56" y="{mid+5}" text-anchor="middle" font-size="12" font-weight="700" fill="#fff">{E(ll)}</text>\n'
        s+=f'<line x1="{L}" y1="{cy}" x2="{R}" y2="{cy}" stroke="{c}" stroke-width="2" stroke-opacity="0.35"/>\n'
        for (x,w,off,lab,sl,t) in placed:
            yy=cy+off*STEP
            if off: s+=f'<line x1="{X(t):.1f}" y1="{cy}" x2="{x:.1f}" y2="{yy}" stroke="{c}" stroke-width="1.2" stroke-opacity="0.5"/>\n'
            s+=f'<rect x="{x-w/2:.1f}" y="{yy-BH/2}" width="{w:.1f}" height="{BH}" rx="8" fill="{LIGHT.get(c,"#fff")}" stroke="{c}" stroke-width="2"/>\n'
            s+=f'<text x="{x:.1f}" y="{yy+(-1 if sl else 4)}" text-anchor="middle" font-size="11" font-weight="700" fill="#0F172A">{E(lab)}</text>\n'
            if sl: s+=f'<text x="{x:.1f}" y="{yy+11}" text-anchor="middle" font-size="9" fill="#475569">{E(sl)}</text>\n'
            pos[lab]=(x,yy)
    for a,b in links:
        if a in pos and b in pos:
            xa,ya=pos[a];xb,yb=pos[b]
            if ya==yb: continue
            d=1 if yb>ya else -1
            s+=f'<path d="M{xa:.1f},{ya+d*BH/2:.1f} C{xa:.1f},{(ya+yb)/2:.1f} {xb:.1f},{(ya+yb)/2:.1f} {xb:.1f},{yb-d*(BH/2+2):.1f}" fill="none" stroke="#94A3B8" stroke-width="1.6" stroke-dasharray="5 4" marker-end="url(#ar)"/>\n'
    s+='</svg>\n'; open(path,"w").write(s)
def pipeline(path,title,rows,sub=None,note=None):
    """rows: list of (rowlabel,[ (stage,detail,color) ])"""
    top=70; rh=110
    h=top+rh*len(rows)+(40 if note else 15)
    s=head(h,title,sub)
    for i,(rl,stages) in enumerate(rows):
        y=top+rh*i
        s+=f'<text x="16" y="{y+16}" font-size="13" font-weight="700" fill="#334155">{E(rl)}</text>\n'
        n=len(stages); gap=14; w=(728-gap*(n-1))/n
        for j,(st,det,c) in enumerate(stages):
            x=16+j*(w+gap)
            s+=f'<rect x="{x:.1f}" y="{y+26}" width="{w:.1f}" height="72" rx="10" fill="{LIGHT.get(c,"#fff")}" stroke="{c}" stroke-width="2"/>\n'
            s+=f'<text x="{x+w/2:.1f}" y="{y+48}" text-anchor="middle" font-size="13" font-weight="700" fill="#0F172A">{E(st)}</text>\n'
            for k,line in enumerate(det.split("|")):
                s+=f'<text x="{x+w/2:.1f}" y="{y+67+k*14}" text-anchor="middle" font-size="10.5" fill="#334155">{E(line)}</text>\n'
            if j<n-1:
                s+=f'<line x1="{x+w+1:.1f}" y1="{y+62}" x2="{x+w+gap-1:.1f}" y2="{y+62}" stroke="#475569" stroke-width="2" marker-end="url(#ar)"/>\n'
    if note: s+=f'<text x="380" y="{h-14}" text-anchor="middle" font-size="11" fill="#64748B">{E(note)}</text>\n'
    s+='</svg>\n'; open(path,"w").write(s)

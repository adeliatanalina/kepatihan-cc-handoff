import pdfplumber, sys, os, collections, json, re
d=sys.argv[1]; rows=[]; allcodes=collections.Counter()
for f in sorted(os.listdir(d)):
    p=os.path.join(d,f)
    try:
        pdf=pdfplumber.open(p)
    except Exception as e:
        rows.append({'file':f,'error':str(e)}); continue
    title=(pdf.metadata.get('Title') or '')
    codes=collections.Counter(); fonts=set(); w=h=None
    for pg in pdf.pages:
        w,h=pg.width,pg.height
        for c in pg.chars:
            fn=c['fontname'].split('+')[-1]; fonts.add(fn)
            if 'Balungan' in fn: codes[c['text']]+=1
    allcodes.update(codes)
    t=title.lower()
    laras='pelog' if 'pélog' in t or 'pelog' in t else ('slendro' if 'sléndro' in t or 'slendro' in t else '?')
    form=next((k for k in ['lancaran','bubaran','ketawang','ladrang','srepegan','sampak','ayak','gendhing','jineman','langgam','playon'] if k in t),'?')
    rows.append({'file':f,'pages':len(pdf.pages),'size':(round(w),round(h)),'title':title,'laras':laras,'form':form,
                 'n_bal':sum(codes.values()),'fonts':sorted(fonts)})
json.dump(rows,open('inventory.json','w'),indent=1,ensure_ascii=False)
ok=[r for r in rows if r.get('n_bal',0)>0]
print('files',len(rows),'with Balungan text',len(ok),'errors',sum('error' in r for r in rows))
print('no balungan:',[r['file'] for r in rows if r.get('n_bal',0)==0][:20])
print('pages',collections.Counter(r.get('pages') for r in rows))
print('sizes',collections.Counter(r.get('size') for r in rows))
print('laras',collections.Counter(r.get('laras') for r in rows))
print('form',collections.Counter(r.get('form') for r in rows))
print('codes',sorted(allcodes.items()))
print('fonts',collections.Counter(f for r in rows for f in r.get('fonts',[])))

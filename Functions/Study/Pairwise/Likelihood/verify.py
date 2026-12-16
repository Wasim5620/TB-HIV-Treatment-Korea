"""Verify the extra bivariate profiles and rebuild the aggregate after grid.py finishes.
Run with no arguments during computation for a read-only inspection, then with --finalize.
Source grids and the original fitting routine are never overwritten.
"""
from pathlib import Path
from itertools import combinations
from collections import Counter, defaultdict
import csv, json, math, sys

HERE=Path(__file__).resolve().parent
PROFILES=HERE.parents[1]/'Profiles'/'Deliverables'
CUT=5.99
FRACTION='initial_untreated_tb_fraction'
LOWER={FRACTION:.005,'reactivation_decay':0.,'beta_T':.001}
LOGS={'phi_tb','phi_hiv'}
def readcsv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def expected():
    featured=json.loads((HERE.parent/'Joint'/'contours.json').read_text(encoding='utf8'))
    parameters=defaultdict(dict)
    for row in readcsv(PROFILES/'Profile_ranges.csv'):
        if row['model'] in featured and row['status']=='estimated':
            parameters[row['model']][row['parameter']]=float(row['estimate'])
    jobs={}
    for model, pair in featured.items():
        params=parameters[model]
        for x,y in combinations(params,2):
            if {x,y}!={pair['x'],pair['y']}:
                jobs[model,x,y]=(params[x],params[y])
    assert len(jobs)==178,len(jobs)
    return jobs

def check(condition,message):
    if not condition:raise ValueError(message)

def join(lines):
    # Every contour segment has two distinct endpoints. The starting edge of
    # a closed ring can be visited once more as a singleton in the raw output.
    graph=defaultdict(list)
    singles=[]
    for raw in lines:
        chain=list(map(tuple,raw))
        check(chain,"empty path")
        if len(chain)==1:singles.append(chain[0])
        for a,b in zip(chain,chain[1:]):
            check(a!=b and b not in graph[a],"repeated or degenerate edge")
            graph[a].append(b)
            graph[b].append(a)
    check(graph and max(map(len,graph.values()))<=2,"branch or empty contour")
    stitched=[]
    while graph:
        start=next((k for k in graph if len(graph[k])==1),next(iter(graph)))
        path=[start]
        while path[-1] in graph:
            p=path[-1]
            q=graph[p][0]
            graph[p].remove(q)
            graph[q].remove(p)
            if not graph[p]:del graph[p]
            if not graph[q]:del graph[q]
            path.append(q)
        check(len(path)>=2,"unexpected singleton after joining")
        stitched.append(path)
    closed={p[0] for p in stitched if p[0]==p[-1]}
    check(set(singles)<=closed and len(set(singles))==len(singles),"unverified singleton")
    return stitched,len(singles)

def inside(pt,poly):
    x,y=pt
    parity=False
    for (a,b),(c,d) in zip(poly,poly[1:]+poly[:1]):
        if min(a,c)-1e-9<=x<=max(a,c)+1e-9 and min(b,d)-1e-9<=y<=max(b,d)+1e-9:
            if abs((x-a)*(d-b)-(y-b)*(c-a))<=1e-9*math.hypot(a-c,b-d):return True
        if (b>y)!=(d>y) and x<(c-a)*(y-b)/(d-b)+a:parity=not parity
    return parity

def verify_edges(grid,norm,curves):
    # Match each interpolated point to an edge across the LR threshold in
    # the same coordinates as grid.py. A segment joins two edges of one
    # triangle, so the edges must have a common vertex.
    lo,hi=[],[]
    for index,r in enumerate(grid):
        (lo if r[2]<CUT else hi).append((index,*norm(r),r[2]))
    def cell(x,y):return math.floor(x*1e8),math.floor(y*1e8)
    targets={p:norm(p) for curve in curves for p in curve}
    buckets=defaultdict(list)
    for key,(x,y) in targets.items():
        a,b=cell(x,y)
        for i in range(a-1,a+2):
            for j in range(b-1,b+2):buckets[i,j].append(key)
    edges=defaultdict(set)
    for i,x,y,z in lo:
        for j,u,v,r in hi:
            t=(CUT-z)/(r-z)
            s=x+t*(u-x); h=y+t*(v-y)
            for p in buckets.get(cell(s,h),()):
                if math.dist((s,h),targets[p])<1e-8: edges[p].add((i,j))
    check(set(edges)==set(targets),'unmatched LR crossing')
    for curve in curves:
        for p,q in zip(curve,curve[1:]):
            check(any((i==k)^(j==l) for i,j in edges[p] for k,l in edges[q]),
                  'segment endpoints do not belong to a triangle')
    def orient(p,q,r):
        return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])
    segs=[(targets[p],targets[q]) for curve in curves for p,q in zip(curve,curve[1:])]
    for j,(p,q) in enumerate(segs):
        for r,s in segs[:j]:
            if q==r or p==s: continue
            if orient(p,q,r)*orient(p,q,s)<0 and orient(r,s,p)*orient(r,s,q)<0:
                raise ValueError('contour crosses itself')

def test(job,fit,q):
    m,x,y=job
    check((q['model'],q['x'],q['y'])==job,'mismatched job')
    check(all(math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-10) for a,b in zip(fit,q['fit'])),'mismatched fit')
    grid=q['grid']
    check(len(grid)==q['points']>q['reuse']>0,'grid count')
    check(all(len(row)==3 and all(map(math.isfinite,row)) and row[2]>=0 for row in grid),'invalid grid')
    check(min(p[2] for p in grid)==0 and max(p[2] for p in grid)>CUT,'missing contour level')
    fnx, fny=(math.log if k in LOGS else float for k in (x,y))
    tx=[fnx(p[0]) for p in grid];ty=[fny(p[1]) for p in grid]
    x0=min(tx);y0=min(ty);w=max(tx)-x0;h=max(ty)-y0
    def norm(p):return ((fnx(p[0])-x0)/w,(fny(p[1])-y0)/h)
    center=norm(q['fit'])
    check(any(r[2]==0 and math.dist(center,norm(r))<1e-8 for r in grid),'optimum absent')
    curves,dup=join(q['contours']['5.99'])
    bounds=[]
    polygons=[]
    adjacent=[]
    for line in curves:
        coords=list(map(norm,line))
        check(all(-1e-8<=c<=1+1e-8 for p in coords for c in p),"outside grid")
        if line[0]!=line[-1]:
            sides=[]
            for p in (line[0],line[-1]):
                side=next((i for i,k in enumerate((x,y)) if k in LOWER and abs(p[i]-LOWER[k])<1e-9),None)
                check(side is not None,'open contour away from parameter bound '+str(p))
                sides.append(side)
                bounds.append((x,y)[side])
            if sides[0]!=sides[1]:
                adjacent.append(coords if sides[0]==0 else coords[::-1])
                continue
        polygons.append(coords)
    if adjacent:
        # The 12-state unrestricted fraction vs decay surface intersects
        # both parameter bounds twice. Join arcs **only** for containment
        # testing. Both arcs must remain open in the data for the plots.
        check(len(adjacent)==2,'unexpected number of open arcs across two boundaries')
        polygons.append(adjacent[0]+adjacent[1][::-1])
    check(any(inside(center,c) for c in polygons),'fit outside contours')
    verify_edges(grid,norm,curves)
    q['contours']['5.99']=curves
    return dict(model=m,x=x,y=y,points=len(grid),reuse=q['reuse'],paths=len(curves),removed=dup,
                closed=sum(a[0]==a[-1] for a in curves),open_bounds=' '.join(sorted(set(bounds))),
                segments=sum(len(a)-1 for a in curves))

def main():
    jobs=expected()
    clean=[]
    checks=[]
    failures=[]
    for job,fit in jobs.items():
        fp=HERE/'raw'/('_'.join(job)+'.json')
        if not fp.exists():continue
        try:
            q=json.loads(fp.read_text(encoding='utf8'))
            alt=HERE/'refined'/fp.name
            if alt.exists():
                updated=json.loads(alt.read_text(encoding='utf8'))
                check(updated['grid'][:q['points']]==q['grid'],'refined mesh does not retain source')
                q=updated
            checks.append(test(job,fit,q))
            clean.append(q)
        except Exception as exc:
            failures.append((job,repr(exc)))
    for issue in failures:print('ISSUE',issue)
    print(f"{len(clean)}/{len(jobs)} verified, {len(failures)} issues, {len(jobs)-len(clean)-len(failures)} pending")
    print(Counter(q['model'] for q in clean))
    print(Counter((r['closed'],r['paths'],r['open_bounds']) for r in checks))
    print({key:sum(r[key] for r in checks) for key in ['points','reuse','paths','removed','segments']})
    if '--finalize' in sys.argv:
        check(len(clean)==len(jobs),'incomplete')
        output=HERE/'all_contours.json'
        previous=json.loads(output.read_text(encoding='utf8'))
        check(len(previous)==len(jobs),'grid.py aggregate incomplete')
        def byjob(q):return q['model'],q['x'],q['y']
        order={byjob(q):i for i,q in enumerate(previous)}
        check(set(order)==set(jobs),'unexpected job in aggregate')
        clean.sort(key=lambda z:order[byjob(z)])
        counts={byjob(z):z['points'] for z in previous}
        points_file=HERE/'joint_points.csv'
        rows=defaultdict(list)
        for r in readcsv(points_file):
            rows[byjob(r)].append([float(r[k]) for k in ['x_value','y_value','LR']])
        check(set(rows)==set(jobs),'CSV job mismatch')
        tmp=points_file.with_suffix('.tmp')
        with tmp.open('w',newline='',encoding='utf8') as f:
            w=csv.writer(f)
            w.writerow(('model','x','y','x_value','y_value','LR'))
            for q in clean:
                job=byjob(q)
                values=q.pop('grid')
                check(len(rows[job])==counts[job] and rows[job]==values[:counts[job]],'CSV mismatch '+str(job))
                for xy in values:w.writerow((*job,*xy))
        tmp.replace(points_file)
        with (HERE/'verified_pairs.csv').open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=list(checks[0]))
            w.writeheader();w.writerows(checks)
        f=output.with_suffix('.tmp')
        f.write_text(json.dumps(clean,allow_nan=False,separators=(',',':')),encoding='utf8')
        f.replace(output)
        print('Saved verified aggregate and diagnostic table')
    if failures:sys.exit(1)
if __name__=='__main__': main()

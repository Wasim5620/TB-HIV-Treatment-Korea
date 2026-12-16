"""Adaptive 2-D likelihood profiles. Run with the project environment. All units in outputs are raw."""
from core import *
CUT=5.99
T='initial_untreated_tb_fraction'
chosen={'10-free':{'beta_T',T},'10-stock':{'hiv_beta_0','hiv_pressure_decay'},'11-free':{'beta_T','r0'},'12-free':{'beta_T','r0'},'11-korea':{'beta_T','reactivation_decay'},'12-korea':{'beta_T','reactivation_decay'},'12-stock_korea':{'beta_T','reactivation_decay'}}
def tasks():
    return [(m,x,y) for m,pair in chosen.items() for x,y in itertools.combinations(RANGE.loc[(RANGE.model==m)&(RANGE.status=='estimated'),'parameter'],2) if {x,y}!=pair]
def coord(k,v):
    return math.log(v) if k in SIZES else float(v)
def raw(k,v):
    if k in SIZES:return max(.5,min(50000.,math.exp(v)))
    return float(v)
def get_range(g,mid):
    lim=[]
    for direction in [-1,1]:
        half=sorted((z for z in g if (z[0]-mid)*direction>=-1e-11),key=lambda q:direction*q[0])
        if not half:lim.append(mid);continue
        k=max([i for i,p in enumerate(half) if p[1]<CUT]+[0])
        if k==len(half)-1:lim.append(half[k][0]);continue
        a,b=half[k:k+2]
        h=(CUT-a[1])/(b[1]-a[1])
        end=a[0]+(b[0]-a[0])*h
        lim.append(mid+direction*min(abs(half[-1][0]-mid),1.14*abs(end-mid)))
    return lim
def radius(a,b,mid):
    # Allocate intervals to the two sides in proportion to their lengths.
    n=8
    if abs(a-mid)<1e-9*(b-a):return np.linspace(mid,b,n+1)
    if abs(b-mid)<1e-9*(b-a):return np.linspace(a,mid,n+1)
    below=max(1,min(n-1,round(n*(mid-a)/(b-a))))
    return np.r_[np.linspace(a,mid,below+1),np.linspace(mid,b,n-below+1)[1:]]
def tri(data,origin,width):
    a=np.array(list(data))
    u=np.array([v[0] for v in data.values()])
    norm=(a-origin)/width
    cells=Delaunay(norm).simplices
    edges=set()
    vertices=[]
    for i,j,k in cells:
        seg=[]
        for l,r in ((i,j),(j,k),(k,i)):
            if (u[l]<CUT)!=(u[r]<CUT):
                p,q=sorted((int(l),int(r)))
                edges.add((p,q))
                seg.append((p,q))
        if len(seg)==2:vertices.append(seg)
    return a,u,norm,sorted(edges),vertices
def stitch(a,u,vertices):
    connect={}
    for e,f in vertices:
        connect.setdefault(e,[]).append(f)
        connect.setdefault(f,[]).append(e)
    out=[]
    while connect:
        start=next((k for k,v in connect.items() if len(v)==1),next(iter(connect)))
        path=[]
        here=start
        while True:
            i,j=here
            path.append(a[i]+(a[j]-a[i])*(CUT-u[i])/(u[j]-u[i]))
            if not connect[here]:
                del connect[here];break
            nxt=connect[here].pop()
            connect[nxt].remove(here)
            if not connect[here]:del connect[here]
            here=nxt
            if here==start:
                path.append(path[0]);break
        out.append(path)
    return out
def compute(job):
    m,x,y=job
    fp=HERE/'raw'/('_'.join(job)+'.json')
    if fp.exists():return fp.stem+' cached'
    time0=time.time()
    s,t=m.split('-');s=int(s)
    keys=ex.Problem(s,t).keys
    r=REF.loc[s,t]
    best=r[keys].to_numpy(float)
    g=PTS[PTS.model==m]
    origin=np.array([coord(x,r[x]),coord(y,r[y])])
    bounds=[get_range([(coord(k,q.target),q.LR) for q in g[g.parameter==k].itertuples()],v) for k,v in zip([x,y],origin)]
    low,high=np.array(bounds).T
    width=high-low
    data={}
    def index(X,Y):return tuple(np.round((np.array([X,Y])-origin)/width,9))
    seen=set()
    def add(X,Y,L,z):
        token=index(X,Y)
        if token in seen:return
        if L<-.0001 or not np.isfinite(L):raise ArithmeticError((job,X,Y,L))
        seen.add(token);data[(X,Y)]=(max(0.,L),z)
    add(*origin,0.,best)
    # An optimum when only x is fixed is also optimal for the pair (x,y_hat(x)).
    for row in g[g.parameter.isin([x,y])].sort_values('LR').to_dict('records'):
        X,Y=coord(x,row[x]),coord(y,row[y])
        if np.all(np.array([X,Y])>=low-1e-12) and np.all(np.array([X,Y])<=high+1e-12):
            add(X,Y,row['LR'],np.array([row[k] for k in keys]))
    n0=len(data)
    def evaluate2(X,Y):
        if index(X,Y) in seen:return
        near=min(data,key=lambda q:((X-q[0])/width[0])**2+((Y-q[1])/width[1])**2)
        starts=[data[near][1]]
        if m=='12-free' and x not in ['beta_T','r0'] and y not in ['beta_T','r0']:
            starts.append(REF.loc[12,'korea'][keys].to_numpy(float) if starts[0][0]>245 else best)
        obj,z=evaluate(s,t,{x:raw(x,X),y:raw(y,Y)},starts)
        add(X,Y,2*(obj-r.objective),z)
    grid=itertools.product(*[radius(a,b,c) for (a,b),c in zip(bounds,origin)])
    for X,Y in sorted(grid,key=lambda row:sum(((np.array(row)-origin)/width)**2)):
        evaluate2(X,Y)
    # Refine at edges that cross the contour. Avoid extrapolation beyond parameter bounds.
    for it in range(2):
        a,u,norm,edges,vertices=tri(data,origin,width)
        todo=[]
        for i,j in edges:
            size=np.linalg.norm(norm[j]-norm[i])
            if size<(.128 if not it else .16) and max(u[i],u[j])<15:continue
            frac=np.clip((CUT-u[i])/(u[j]-u[i]),.3,.7)
            todo.append((size*(1+min(abs(u[j]-u[i]),50)/10),a[i]+frac*(a[j]-a[i])))
        if not todo:break
        for _,q in sorted(todo,key=lambda z:-z[0])[:28]:evaluate2(*q)
    a,u,norm,edges,vertices=tri(data,origin,width)
    paths=stitch(a,u,vertices)
    lines=[[[raw(x,X),raw(y,Y)] for X,Y in path] for path in paths]
    assert lines and max(u)>CUT
    obj=dict(model=m,x=x,y=y,fit=[float(r[x]),float(r[y])],points=len(data),reuse=n0,contours={'5.99':lines},
        grid=[[raw(x,X),raw(y,Y),float(lr)] for (X,Y),lr in zip(a,u)])
    fp.write_text(json.dumps(obj),encoding='utf8')
    return (m,x,y,len(data),len(lines),round(time.time()-time0,1))
def aggregate():
    allgrids=[]
    with open(HERE/'joint_points.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(('model','x','y','x_value','y_value','LR'))
        for job in tasks():
            fp=HERE/'raw'/('_'.join(job)+'.json')
            if not fp.exists():continue
            q=json.loads(fp.read_text())
            for xy in q.pop('grid'):w.writerow((*job,*xy))
            allgrids.append(q)
    (HERE/'all_contours.json').write_text(json.dumps(allgrids),encoding='utf8')
    print('profiles',len(allgrids),'points',sum(g['points'] for g in allgrids),flush=True)
if __name__=='__main__':
    (HERE/'raw').mkdir(exist_ok=True)
    jobs=tasks()
    if len(sys.argv)>1 and sys.argv[1]=='collect':aggregate();sys.exit()
    todo=[q for q in jobs if not (HERE/'raw'/('_'.join(q)+'.json')).exists()]
    import random
    random.Random(407).shuffle(todo)
    print(len(todo),'new pairs',flush=True)
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv)>1 else 6) as pool:
        future={pool.submit(compute,job):job for job in todo}
        for z in as_completed(future):
            try:print(z.result(),flush=True)
            except Exception as e:raise RuntimeError(f'Paired profile failed: {future[z]}') from e
    aggregate()

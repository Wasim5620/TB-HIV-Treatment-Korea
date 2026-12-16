"""Refine the narrow upper edge of the 12-free initial reactivation and TB dispersion pair."""
from grid import *
job=('12-free','r0','phi_tb')
fp='_'.join(job)+'.json'
keys=ex.Problem(12,'free').keys
r=REF.loc[12,'free']
best=r[keys].to_numpy(float)
g=PTS[(PTS.model=='12-free')&(PTS.parameter=='r0')]
vals=g['r0'].to_numpy(float)
solutions=g[keys].to_numpy(float)
def point(q):
    X,Y=q
    initial=solutions[np.argmin(np.abs(vals-X))]
    f,z=evaluate(12,'free',{'r0':X,'phi_tb':math.exp(Y)},[initial])
    lr=2*(f-r.objective)
    assert lr>=-.0001 and math.isfinite(lr)
    return X,Y,max(0.,float(lr))
def run():
    out=HERE/'refined'
    out.mkdir(exist_ok=True)
    obj=json.loads((HERE/'raw'/fp).read_text(encoding='utf8'))
    data={(x,math.log(y)):(l,None) for x,y,l in obj['grid']}
    pts=np.array(list(data))
    origin=np.array([r.r0,math.log(r.phi_tb)])
    width=pts.max(0)-pts.min(0)
    results=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for stage in range(4):
            if stage==0:
                add=[(x*1e-6,math.log(y)) for x in [46,49,52,55,57,60,64,68,73,80,90,105] for y in [2500,2600,2680,2730,2763,2800,2880,2960,3030]]
            else:
                a,u,norm,edges,vertices=tri(data,origin,width)
                candidates=[]
                for i,j in edges:
                    dx,dy=abs(a[i]-a[j])
                    frac=np.clip((CUT-u[i])/(u[j]-u[i]),.31,.69)
                    p=a[i]+frac*(a[j]-a[i])
                    fine=p[0]<.00013 and p[1]>math.log(2200)
                    size=math.hypot(dx/(3e-6 if fine else width[0]*.07),dy/(.016 if fine else width[1]*.07))
                    if size>.55:candidates.append((size*(1+min(abs(u[j]-u[i]),25)/10),tuple(p)))
                add=[p for val,p in sorted(candidates,reverse=True)[:60]]
            added={tuple(np.round((np.array(q)-origin)/width,9)) for q in data}
            new=[]
            for q in add:
                token=tuple(np.round((np.array(q)-origin)/width,9))
                if token not in added:
                    new.append(q);added.add(token)
            cache=out/f'stage_{stage}.json'
            rows=json.loads(cache.read_text()) if cache.exists() else list(pool.map(point,new))
            checkpts=np.array([p[:2] for p in rows])
            assert len(rows)==len(new) and np.allclose(checkpts,new,rtol=0,atol=1e-11)
            cache.write_text(json.dumps(rows))
            for x,y,l in rows:
                data[x,y]=(l,None)
                results.append([x,math.exp(y),l])
            a,u,norm,edges,vertices=tri(data,origin,width)
            paths=stitch(a,u,vertices)
            print('stage',stage,'additional points',len(rows),'nontrivial path lengths',[len(p) for p in paths if len(p)>1],flush=True)
    obj['grid'].extend(results)
    obj['points']=len(obj['grid'])
    obj['contours']['5.99']=[[[float(x),math.exp(y)] for x,y in p] for p in paths]
    (out/fp).write_text(json.dumps(obj),encoding='utf8')
if __name__=='__main__':run()

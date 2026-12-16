"""Recover profile contours on a common scale from the seven fit-specific joint grids.

Run after compute.py. Uses only the Python standard library. Parameter values stay in original model units.
"""
import csv, math, json, itertools, statistics
from collections import defaultdict
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parents[2]
data=root/'Model'/'Results'
def read(path):
    with path.open('r',encoding='utf-8-sig',newline='') as file:return list(csv.DictReader(file))
def write(path,rows):
    with path.open('w',encoding='utf8',newline='') as file:
        output=csv.DictWriter(file,list(rows[0]))
        output.writeheader()
        output.writerows(rows)
summary={r['states']+'-'+r['trial']:r for r in read(data/'summary.csv')}
B='beta_T'
R='r0'
K='reactivation_decay'
X={'10-free':(B,'initial_untreated_tb_fraction'),'10-stock':('hiv_beta_0','hiv_pressure_decay'),
   '11-free':(B,R),'11-korea':(B,K),'12-free':(B,R),'12-korea':(B,K),'12-stock_korea':(B,K)}
levels=(2.30,5.99,9.21)
def getrows(m):
    if m=='12-free':
        identified=root/'FreeSurface'/'Results'
        base=next(r for r in read(identified/'anchors.csv') if r['spec']=='12_free')
        for k in ['objective','beta_T','r0','reactivation_decay','hiv_beta_0','hiv_pressure_decay','undiagnosed_hiv_0','initial_untreated_tb_fraction','phi_tb','phi_hiv']:
            assert math.isclose(float(base[k]),float(summary[m][k]),abs_tol=1.e-12,rel_tol=1.e-10),(k,base[k],summary[m][k])
        vals=read(identified/'surface.csv')
        assert len(vals)==1180
        return vals
    files=sorted((here/'rows').glob(m+'_*.csv'))
    needed={'10-free':29,'11-free':40}.get(m,19)
    assert len(files)>=needed,(m,len(files),needed)
    return list(itertools.chain.from_iterable(read(file) for file in files))
def cross(a,b,level):
    """Linear interpolation between points toward a likelihood level."""
    u=(level-a[2])/(b[2]-a[2])
    assert -1e-9<=u<=1+1e-9
    return [a[0]+u*(b[0]-a[0]),a[1]+u*(b[1]-a[1])]
def paths(rows,level,m):
    # Along each x value, both contour branches lie where the joint LR crosses the chosen level.
    # Connect branches only where the profiled ridge reaches that level, never along a fitting bound.
    active=[];ridge=[]
    for x,items in rows:
        ridge.append(min(items,key=lambda q:q[2]))
        yy=[cross(q,t,level) for q,t in zip(items,items[1:]) if (q[2]<level)!=(t[2]<level)]
        if not yy:
            assert ridge[-1][2]>=level,(m,x,level,'missing y crossings',ridge[-1],items[0],items[-1])
            active.append(None)
        else:
            assert len(yy)==2,(m,x,level,len(yy))
            active.append(yy)
    out=[]
    i=0
    while i<len(rows):
        if not active[i]:i+=1;continue
        j=i
        while j+1<len(rows) and active[j+1]:j+=1
        lower=[a[0] for a in active[i:j+1]]
        upper=[a[1] for a in active[i:j+1]]
        left=cross(ridge[i-1],ridge[i],level) if i>0 else None
        right=cross(ridge[j],ridge[j+1],level) if j+1<len(rows) else None
        if left and right:out.append([left]+lower+[right]+upper[::-1]+[left])
        elif left:out.append(upper[::-1]+[left]+lower)
        elif right:out.append(lower+[right]+upper[::-1])
        else:out.extend([lower,upper])
        i=j+1
    assert out,(m,level)
    return out
def main():
    out={}
    checks=[];points=[]
    for m,(x,y) in X.items():
        rows=getrows(m)
        s=summary[m];fit=[float(s[x]),float(s[y])]
        group=defaultdict(list)
        for z in rows:
            assert z['converged'].lower()=='true'
            lr=2*(float(z['objective'])-float(s['objective']))
            assert lr>-1.e-5 and abs(lr-float(z['LR']))<1.e-5,(m,lr,z['LR'])
            a,b=float(z[x]),float(z[y])
            group[a].append((a,b,max(0.,lr)))
            points.append(dict(model=m,x=x,y=y,x_value=a,y_value=b,LR=max(0.,lr)))
        grid=sorted((t,sorted(a)) for t,a in group.items())
        closest=min(grid,key=lambda q:abs(q[0]-fit[0]))
        ridge=[min(a,key=lambda q:q[2]) for t,a in grid]
        head=min(closest[1],key=lambda q:q[2])
        assert abs(head[0]-fit[0])<1.e-8 and abs(head[1]-fit[1])<1.e-8 and head[2]<1.e-5,(m,head,fit)
        obj=dict(x=x,y=y,fit=fit,points=len(rows),ridge=[[q[0],q[1]] for q in ridge],contours={})
        for level in levels:
            z=paths(grid,level,m)
            obj['contours'][f'{level:.2f}']=z
            closed=all(line[0]==line[-1] for line in z)
            if not closed:
                print('OPEN',m,level,[(line[0],line[-1]) for line in z])
            lim=[q[0] for line in z for q in line]
            assert min(lim)<fit[0]<max(lim)
            checks.append(dict(model=m,x=x,y=y,level=level,points=len(rows),rows=len(grid),LR_at_center=head[2],closed=closed,segments=len(z),min_x=min(lim),max_x=max(lim)))
        out[m]=obj
        print(m,x,y,len(grid),len(rows),head[2])
    (here/'contours.json').write_text(json.dumps(out,allow_nan=False, separators=(',',':')),encoding='utf-8')
    write(here/'contour_checks.csv',checks)
    write(here/'featured_points.csv',points)
if __name__=='__main__':main()

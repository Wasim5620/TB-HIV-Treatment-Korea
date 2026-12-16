"""Theory and next-generation matrix checks imported by indices.py."""
import numpy as np
import model as m

def theory(cfg,bt,bh,r,mu,a):
    """Accept scalars or arrays. All rates are per year."""
    p=cfg.rapid_fraction
    survival=1/(1+mu*cfg.recent_years)
    q=survival*(p+(1-p)*r/(r+mu)) if cfg.latency else np.ones_like(mu)
    duration=1/(mu+cfg.tb_start*(1-cfg.tb_failure_fraction))
    d,h,rho=cfg.diagnosis,cfg.hiv_death,cfg.art_relative_pressure
    weighted=(1+d/(a+h)*(1+rho*a/h))/(d+h)
    return bt*duration*q,bh*weighted,q,duration,weighted


def ngm(cfg,bt,bh,mu,a):
    """Differentiate the implemented flows, then form the next-generation matrix.

    At S/N=1, move h of S to each infected state. N stays 1. The RHS is
    quadratic along that direction, so the two-point forward derivative is
    exact up to rounding. J(0,0)=-V keeps all non-transmission transitions.
    """
    tb=[(m.IT,m.U),(m.TT,m.U)]
    if cfg.latency:tb.append((m.LT,m.NEG))
    if cfg.recent_years:tb.append((m.ET,m.NEG))
    hiv=[(m.IH,m.U),(m.IH,m.D),(m.AH,m.U),(m.AH,m.D),(m.TH,m.ART)]
    mixed=[(m.ITH,j) for j in (m.U,m.D,m.ART)]+[(m.TTH,m.ART)]
    for stage,label in [(m.LT,cfg.latency),(m.ET,cfg.recent_years>0)]:
        if label:mixed.extend((stage,j) for j in range(6) if j!=m.NEG)
    infected=tb+hiv+mixed
    coords=tuple(np.asarray(infected).T)
    rates=cfg.rates()
    def jac(t,h):
        out=np.zeros((len(infected),len(infected)))
        for j,ij in enumerate(infected):
            def slope(eps):
                x=np.zeros((12,6))
                x[m.S,m.U]=1-eps
                x[ij]=eps
                dx=m.flows(x,t,h,mu,mu,a,rates,0.)[0]
                return dx[coords]/eps
            out[:,j]=2*slope(.001)-slope(.002)
        return out
    v=-jac(0.,0.)
    f=jac(bt,bh)+v
    if np.min(f)<-1.e-9 or np.linalg.eigvals(v).real.min()<=0:raise ArithmeticError("Invalid F,V")
    k=np.linalg.solve(v.T,f.T).T
    def radius(z):return np.max(np.abs(np.linalg.eigvals(z)))
    j=len(tb)
    end=j+len(hiv)
    np.testing.assert_allclose(k[end:,:],0,atol=1.e-9)
    return np.array([radius(k[:j,:j]),radius(k[j:end,j:end]),radius(k)])



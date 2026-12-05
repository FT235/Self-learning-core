"""Dimensionless synthetic tasks and strict, additive operation ledger.
One work unit per candidate attempt, objective query, RHS call or scalar AST
node visit. Reference generation, fitting and held-out verification are charged.
Work is a reproducible proxy, not FLOPs or wall time.
"""
from dataclasses import dataclass, field
from functools import lru_cache
import numpy as np
from scipy.integrate import solve_ivp
from .foundation import BudgetExceeded, DomainError, normalize_objective, interval, check_complexity

COUNTERS = ('N_attempt','N_f','N_ODE','N_AST')

@lru_cache(maxsize=512)
def _task_parameters(seed):
    # Simulator-only deterministic parameter memoization; never a discovered rule.
    # Callers receive a fresh array, so mutation cannot poison other tasks.
    return tuple(np.random.default_rng(seed).uniform(.75,1.25,size=4))


def separated_ode_starts(rng, outputs, split):
    """Two deliberately separated ICs; independent split RNGs. For 2-D
    systems fit uses opposing mixed corners, selection opposing same-sign
    corners. No access to simulator parameters or test trajectories."""
    if split not in ('fit','select') or outputs not in (1,2):
        raise ValueError('unsupported ODE design')
    lo=rng.uniform(.12,.38,size=outputs)
    hi=rng.uniform(.65,.95,size=outputs)
    swap=np.arange(outputs)%2==1 if split=='fit' else np.zeros(outputs,dtype=bool)
    a,b=np.where(swap,hi,lo),np.where(swap,lo,hi)
    return np.stack((a,b))


def trajectory_mse(task, residuals):
    """One MSE per complete trajectory (including initial observation)."""
    r=np.asarray(residuals,float)
    if not task.ode or r.ndim!=1 or r.size!=2*5*task.outputs or not np.isfinite(r).all():
        raise ValueError('expected two complete finite ODE trajectories')
    return np.mean(r.reshape(2,5,task.outputs)**2,axis=(1,2))


@dataclass
class Ledger:
    limit: int
    caps: dict = field(default_factory=dict)
    counts: dict = field(default_factory=lambda: dict.fromkeys(COUNTERS,0), init=False)
    def __post_init__(self):
        if type(self.limit) is not int or self.limit < 0 or any(k not in COUNTERS or type(v) is not int or v < 0 for k,v in self.caps.items()):
            raise ValueError('invalid caps')
        self.caps = dict(self.caps)
    @property
    def spent(self): return sum(self.counts.values())
    @property
    def remaining(self): return self.limit-self.spent
    def charge(self,key,n=1):
        if key not in COUNTERS or type(n) is not int or n<=0: raise ValueError('invalid charge')
        if self.spent+n>self.limit or self.counts[key]+n>self.caps.get(key,self.limit):
            raise BudgetExceeded(key)
        self.counts[key]+=n
    def merge(self,other):
        if self.spent+other.spent>self.limit or any(self.counts[k]+other.counts[k]>self.caps.get(k,self.limit) for k in COUNTERS): raise BudgetExceeded('merge')
        for k in COUNTERS: self.counts[k]+=other.counts[k]

@dataclass(frozen=True)
class Task:
    family: str
    seed: int
    objective_scale: float=1.
    objective_offset: float=0.
    state_scale: tuple=()
    time_scale: float=1.
    dimension: int=2
    def __post_init__(self):
        if self.family not in ('logistic','lotka','sphere','rosenbrock'): raise ValueError('unknown family')
        if self.dimension<2 or not np.isfinite([self.objective_scale,self.objective_offset,self.time_scale]).all() or min(self.objective_scale,self.time_scale)<=0 or any(not np.isfinite(x) or x<=0 for x in self.state_scale): raise ValueError('bad task scale')
        if self.state_scale and len(self.state_scale)!=self.outputs: raise ValueError('bad state scales')
    @property
    def ode(self): return self.family in ('logistic','lotka')
    @property
    def outputs(self): return 1 if self.family!='lotka' else 2
    @property
    def terminals(self): return ('x',) if self.family=='logistic' else ('x','y') if self.family=='lotka' else ('g','m','d')
    @property
    def domain(self): return {k:(-4,4) for k in self.terminals} if self.ode else {'g':(-32,32),'m':(-4,4),'d':(-32,32)}
    @property
    def threshold(self): return .001 if self.ode else .08
    def starts(self,split):
        if split not in ('fit','select','test'): raise ValueError('unknown split')
        r=np.random.default_rng(np.random.SeedSequence([self.seed,{'fit':11,'select':22,'test':33}[split]]))
        if self.ode and split!='test': return separated_ode_starts(r,self.outputs,split)
        return r.uniform(.2,.85,size=(2,self.outputs)) if self.ode else r.uniform(-.8,.8,size=(2,self.dimension))
    def parameters(self):
        return np.array(_task_parameters(self.seed))
    def truth_rhs(self,z):
        a,b,c,d=self.parameters(); x=z[0]
        if self.family=='logistic': return np.array([a*x*(1-x)])
        y=z[1]; return np.array([a*x-b*x*y,c*x*y-d*y])
    def observations(self,split,ledger):
        if not self.ode: raise ValueError('not an ODE')
        scales=np.array(self.state_scale or (1.,)*self.outputs)
        t=np.linspace(0,.6,5)
        out=[]
        # integrate in nondimensional coordinates, then emulate physical units
        for start in self.starts(split):
            def rhs(t,z):
                ledger.charge('N_ODE'); return self.truth_rhs(z)
            sol=solve_ivp(rhs,(0,.6),start,t_eval=t,rtol=1e-9,atol=1e-11)
            if not sol.success: raise DomainError('reference solver failure')
            physical=sol.y.T*scales
            physical_t=t*self.time_scale
            if not np.isfinite(physical).all() or not np.isfinite(physical_t).all() or np.any(np.diff(physical_t)<=0): raise DomainError('unrepresentable units')
            out.append(physical/scales)
        return np.array(out)
    def objective(self,z,ledger):
        if self.ode: raise ValueError('not an objective')
        ledger.charge('N_f')
        z=np.asarray(z,float)
        if z.shape!=(self.dimension,) or not np.isfinite(z).all(): raise DomainError('bad objective point')
        # normalized coordinates; rotated/translated tasks are future extensions.
        p=self.parameters(); x=z-p[0]*.1
        if self.family=='sphere': v=np.mean(x*x)
        else: v=np.mean(100*(x[1:]-x[:-1]**2)**2+(1-x[:-1])**2)/100
        v=self.objective_scale*v+self.objective_offset
        if not np.isfinite(v): raise DomainError('objective overflow')
        return float(v)

@dataclass(frozen=True)
class Prepared:
    task: Task
    fit: object
    select: object
    # test observations are generated only during final verification.

def prepare(task,ledger):
    if task.ode:
        a,b=(task.observations(s,ledger) for s in ('fit','select'))
        a.setflags(write=False); b.setflags(write=False)
        return Prepared(task,a,b)
    return Prepared(task,None,None)

def ast_value(expr,points,domain,ledger):
    """Vector evaluation; charge each node for each scalar point before visiting.
    Original trees are executed; no approximate rewrite or protected division.
    """
    arrays={k:np.asarray(v,float) for k,v in points.items()}
    shape=np.broadcast_shapes(*(v.shape for v in arrays.values()))
    n=int(np.prod(shape)) if shape else 1
    for k,v in arrays.items():
        lo,hi=domain[k]
        if not np.isfinite(v).all() or np.any(v<lo) or np.any(v>hi): raise DomainError('outside certified domain')
    def rec(e):
        ledger.charge('N_AST',n)
        if e.op=='var': return np.broadcast_to(arrays[e.value],shape)
        if e.op=='const':
            v=float(e.value)
            if not np.isfinite(v) or (v==0 and e.value!=0): raise DomainError('constant not representable')
            return np.full(shape,v)
        a,b=map(rec,e.args)
        if e.op=='+': return a+b
        if e.op=='*': return a*b
        return a/b
    try:
        with np.errstate(all='raise'): out=rec(expr)
    except (FloatingPointError,OverflowError) as ex: raise DomainError('invalid arithmetic') from ex
    if not np.isfinite(out).all(): raise DomainError('nonfinite AST')
    return out

def certify(task,rules):
    if len(rules)!=task.outputs: raise DomainError('incorrect rule arity')
    for expr in rules:
        if not check_complexity(expr): raise DomainError('bloat cap')
        try: interval(expr,task.domain)
        except KeyError as ex: raise DomainError('illegal terminal') from ex

def ode_residual(task,rules,obs,ledger):
    """Fixed-step RK4 on the same dimensionless observation grid, 4 RHS per step.
    Batched trajectories are charged separately. SciPy is the reference solver.
    """
    z=obs[:,0,:].copy(); preds=[z.copy()]; h=.15
    def rhs(x):
        ledger.charge('N_ODE',len(x))
        pts={k:x[:,i] for i,k in enumerate(task.terminals)}
        return np.column_stack([ast_value(e,pts,task.domain,ledger) for e in rules])
    for _ in range(4):
        k1=rhs(z); k2=rhs(z+h*k1/2); k3=rhs(z+h*k2/2); k4=rhs(z+h*k3)
        z=z+h*(k1+2*k2+2*k3+k4)/6
        if not np.isfinite(z).all() or np.any(abs(z)>4): raise DomainError('trajectory left domain')
        preds.append(z.copy())
    return (np.stack(preds,axis=1)-obs).ravel()

def optimization_errors(task,rules,split,ledger,steps=5):
    """Gradient-free oracle access via budgeted central differences. Candidate
    is a coordinate-shared update, not an objective surrogate. Score is final
    best-so-far improvement relative to a fixed probe scale, no hidden optimum.
    """
    errors=[]
    for z in task.starts(split):
        f0=task.objective(z,ledger); probes=[f0,task.objective(np.zeros_like(z),ledger),task.objective(np.ones_like(z),ledger)]
        def norm(v): return float(normalize_objective([v],probes)[0])
        cur=norm(f0); best=cur; m=np.zeros_like(z); d=0.
        for _ in range(steps):
            g=[]
            for j in range(len(z)):
                step=np.zeros_like(z); step[j]=.01
                g.append((norm(task.objective(z+step,ledger))-norm(task.objective(z-step,ledger)))/.02)
            u=ast_value(rules[0],{'g':g,'m':m,'d':d},task.domain,ledger)
            trial=z+u
            # explicit rejection, never clipping a symbolic rule.
            if np.any(abs(trial)>2) or np.any(abs(u)>4): m=np.zeros_like(z); d=0.; continue
            value=norm(task.objective(trial,ledger)); d=cur-value; cur=value; z=trial; m=u; best=min(best,cur)
        # require a meaningful fraction of the observed probe range improvement;
        # target is fixed independently of candidate; not an oracle optimum.
        target=min(-.15,min(norm(v) for v in probes))
        errors.append(max(0.,best-target))
    return np.array(errors)

def residual(prepared,rules,split,ledger):
    task=prepared.task; certify(task,rules)
    if task.ode:
        obs=task.observations('test',ledger) if split=='test' else getattr(prepared,split)
        return ode_residual(task,rules,obs,ledger)
    return optimization_errors(task,rules,split,ledger)

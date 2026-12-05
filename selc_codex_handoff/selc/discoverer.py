"""Bounded grammar-guided discovery; no persistent expression cache."""
from dataclasses import dataclass, field
from fractions import Fraction
import math
from itertools import combinations_with_replacement
from scipy.stats import qmc
import numpy as np
from .foundation import Expr, var, const, binary, check_complexity, DomainError, BudgetExceeded
from .testbeds import Ledger, prepare, residual, certify, COUNTERS, ast_value, trajectory_mse

ACTIONS=('replace','point','delete','crossover','restart')
UNIFORM=np.full(len(ACTIONS),1/len(ACTIONS))
GRID=tuple(sorted({Fraction(i,4) for i in range(-8,9)} | {Fraction(i,32) for i in range(-8,9)}))
OPS=('+','*','/')

def terminal(names,rng):
    return var(names[int(rng.integers(len(names)))]) if rng.random()<.55 else const(GRID[int(rng.integers(len(GRID)))])

def random_tree(names,rng,depth=3):
    if depth<=1 or rng.random()<.40: return terminal(names,rng)
    return binary(OPS[int(rng.integers(3))],random_tree(names,rng,depth-1),random_tree(names,rng,depth-1))

def polynomial_tree(names,rng):
    """Generic grammar production: one or two weighted degree 1/2 monomials.
    No target family, true parameters, or optimum enters this generator."""
    linear=[var(v) for v in names]
    quadratic=[binary('*',var(a),var(b)) for a,b in combinations_with_replacement(names,2)]
    monomials=linear+quadratic
    if rng.random()<.4:
        chosen=[pick(linear if rng.random()<.8 else quadratic,rng)]
    elif rng.random()<.8:
        chosen=[pick(linear,rng),pick(quadratic,rng)]
    else:
        chosen=[monomials[int(i)] for i in rng.choice(len(monomials),size=2,replace=False)]
    terms=[binary('*',const(pick(GRID,rng)),m) for m in chosen]
    return terms[0] if len(terms)==1 else binary('+',*terms)

# Step 3.6: a common fixed-coordinate decoder for uniform and Sobol sampling.
# The AST support is identical to the legacy restart grammar. Uniform means
# equal local production choices, not equal mass on all complete trees.
GRAMMAR_DIM=36
ARBITRATION_MODES=('uniform','sobol','mutation','crossover','prior','gp')

def _index(u,n):
    return int(u*n)

def decode_grammar(names,coordinates):
    """Decode a fixed-width unit-cube block, no rejection or hidden RNG.
    Slots 1..28 are assigned to the seven potential binary tree nodes;
    slots 29..35 are assigned to the weighted-monomial production.
    Unused coordinates never shift the meanings of subsequent slots.
    """
    u=np.asarray(coordinates,float)
    if u.shape!=(GRAMMAR_DIM,) or not np.isfinite(u).all() or np.any(u<0) or np.any(u>=1):
        raise ValueError('invalid grammar coordinates')
    if not names: raise ValueError('empty terminal set')
    def tree(i,depth):
        stop,op,kind,value=u[1+4*i:5+4*i]
        if depth==1 or stop<.5:
            return var(names[_index(value,len(names))]) if kind<.5 else const(GRID[_index(value,len(GRID))])
        return binary(OPS[_index(op,len(OPS))],tree(2*i+1,depth-1),tree(2*i+2,depth-1))
    if u[0]<.5: return tree(0,3)
    linear=[var(v) for v in names]
    quadratic=[binary('*',var(a),var(b)) for a,b in combinations_with_replacement(names,2)]
    chosen=[]
    for j in range(1 if u[29]<.5 else 2):
        groups=[[m for m in group if m not in chosen] for group in (linear,quadratic)]
        groups=[g for g in groups if g]
        g=groups[_index(u[30+3*j],len(groups))]
        m=g[_index(u[31+3*j],len(g))]; chosen.append(m)
    terms=[binary('*',const(GRID[_index(u[32+3*j],len(GRID))]),m) for j,m in enumerate(chosen)]
    return terms[0] if len(terms)==1 else binary('+',*terms)

def decode_rules(task,point):
    p=np.asarray(point,float)
    if p.shape!=(GRAMMAR_DIM*task.outputs,): raise ValueError('wrong Sobol dimension')
    return tuple(decode_grammar(task.terminals,p[i*GRAMMAR_DIM:(i+1)*GRAMMAR_DIM]) for i in range(task.outputs))

def sobol_points(seed,outputs,attempt_limit):
    """Seeded scrambled Sobol net; generate a complete power-of-two block.
    The benchmark consumes a prefix if it stops early or runs out of budget.
    """
    if outputs<1 or attempt_limit<1: raise ValueError('invalid Sobol size')
    return qmc.Sobol(d=GRAMMAR_DIM*outputs,scramble=True,seed=seed).random_base2((attempt_limit-1).bit_length())[:attempt_limit]

def uniform_restart(task,rng,k):
    return decode_rules(task,rng.random(GRAMMAR_DIM*task.outputs))

def arbitration_action(state,method):
    if method in ('random','prior','uniform','sobol'): return 'restart',UNIFORM
    if method=='mutation':
        return ('restart' if not state.population else None),np.array([1/3,1/3,1/3,0.,0.])
    if method=='crossover':
        return ('restart' if len(state.population)<2 else 'crossover'),UNIFORM
    if method=='gp': return None,UNIFORM
    raise ValueError('unknown arbitration mode')

# Step 3.7: probability-only arms over the exact legacy restart grammar.
@dataclass(frozen=True)
class GrammarPrior:
    polynomial: float
    single_term: float
    single_linear: float
    mixed_pair: float
    def __post_init__(self):
        if not all(np.isfinite(p) and 0 < p < 1 for p in self.weights.values()):
            raise ValueError('prior must preserve full production support')
    @property
    def weights(self):
        return dict(polynomial=self.polynomial, single_term=self.single_term,
                    single_linear=self.single_linear, mixed_pair=self.mixed_pair)
    @property
    def distributions(self):
        return {k:(p,1-p) for k,p in self.weights.items()}

from types import MappingProxyType
PRIOR_PROFILES=MappingProxyType({
    'fixed': GrammarPrior(.65,.40,.80,.80),
    'sparse_linear': GrammarPrior(.65,.70,.90,.80),
    'quadratic_pair': GrammarPrior(.65,.20,.50,.50),
})

def prior_restart(profile):
    """Same terminals, coefficients, max two monomials of degree <=2 and
    recursive depth=3 as legacy. Only four binary production probabilities vary.
    The fixed arm calls the original generator, preserving exact seeded parity.
    """
    p=PRIOR_PROFILES[profile]
    def sample(task,rng,k):
        if profile=='fixed': return generate(SearchState(),task,'restart',rng)
        names=task.terminals
        def one():
            if rng.random()>=p.polynomial: return random_tree(names,rng)
            linear=[var(v) for v in names]
            quadratic=[binary('*',var(a),var(b)) for a,b in combinations_with_replacement(names,2)]
            monomials=linear+quadratic
            if rng.random()<p.single_term:
                chosen=[pick(linear if rng.random()<p.single_linear else quadratic,rng)]
            elif rng.random()<p.mixed_pair:
                chosen=[pick(linear,rng),pick(quadratic,rng)]
            else:
                chosen=[monomials[int(i)] for i in rng.choice(len(monomials),size=2,replace=False)]
            terms=[binary('*',const(pick(GRID,rng)),m) for m in chosen]
            return terms[0] if len(terms)==1 else binary('+',*terms)
        return tuple(one() for _ in range(task.outputs))
    return sample

def paths(e):
    yield ()
    for j,ch in enumerate(e.args):
        for p in paths(ch): yield (j,)+p

def at(e,p):
    for j in p: e=e.args[j]
    return e

def replace(e,p,v):
    if not p: return v
    a=list(e.args); a[p[0]]=replace(a[p[0]],p[1:],v)
    return binary(e.op,*a)

def pick(seq,rng): return seq[int(rng.integers(len(seq)))]

def code_length(e,nvars):
    """Prefix code: 3-bit node tag, fixed variable index; signed numerator
    and positive denominator encoded using Elias gamma of positive integers.
    The fixed arity and known number of output trees delimit the model.
    """
    if e.op=='var': return 3+math.ceil(math.log2(nvars))
    if e.op=='const':
        n,d=e.value.numerator,e.value.denominator
        return 4+(2*(abs(n)+1).bit_length()-1)+(2*d.bit_length()-1)
    return 3+sum(code_length(x,nvars) for x in e.args)

@dataclass(frozen=True)
class Candidate:
    rules: tuple
    error: float
    bits: int
    mdl: float
    run_work: int
    @property
    def quality(self): return 1/(1+self.error)
    @property
    def objectives(self): return (self.error,self.bits,self.run_work)

@dataclass
class SearchState:
    population: list=field(default_factory=list)
    history: list=field(default_factory=list)
    best: object=None
    step: int=0
    @property
    def quality(self): return 0. if self.best is None else self.best.quality


def dominates(a,b):
    return all(x<=y for x,y in zip(a.objectives,b.objectives)) and any(x<y for x,y in zip(a.objectives,b.objectives))

def pareto_front(pop):
    return [a for a in pop if not any(dominates(b,a) for b in pop if b is not a)]

def legal_actions(state):
    # deletion needs an internal node, crossover needs two candidates.
    if not state.population: return ('restart',)
    out=['replace','point','restart']
    if any(e.args for c in state.population for e in c.rules): out.append('delete')
    if len(state.population)>=2: out.append('crossover')
    return tuple(a for a in ACTIONS if a in out)

def generate(state,task,action,rng):
    if action not in legal_actions(state): raise ValueError('illegal action')
    if action=='restart': return tuple(polynomial_tree(task.terminals,rng) if rng.random()<.65 else random_tree(task.terminals,rng) for _ in range(task.outputs))
    pool=state.population
    if action=='delete': pool=[c for c in pool if any(e.args for e in c.rules)]
    parent=min((pick(pool,rng) for _ in range(3)),key=lambda c:parent_rank(task,c)); rules=list(parent.rules)
    j=pick([i for i,e in enumerate(rules) if e.args] if action=='delete' else list(range(len(rules))),rng)
    e=rules[j]; ps=list(paths(e))
    if action=='delete': ps=[p for p in ps if at(e,p).args]
    p=pick(ps,rng); node=at(e,p)
    if action=='replace': v=random_tree(task.terminals,rng,3)
    elif action=='point':
        if node.args: v=binary(pick([o for o in OPS if o!=node.op],rng),*node.args)
        else: v=terminal(task.terminals,rng)
    elif action=='delete': v=pick(node.args,rng)
    else:
        donor=pick([c for c in state.population if c is not parent],rng)
        d=pick(donor.rules,rng); v=at(d,pick(list(paths(d)),rng))
    rules[j]=replace(e,p,v)
    return tuple(rules)

def parent_rank(task,c):
    # Fixed, dimensionless complexity price for ODE tournament selection.
    return (c.error/task.threshold+.005*c.bits,c.mdl,c.bits) if task.ode else (c.error,c.mdl,c.bits)


def coefficient_variant(rules,rng):
    slots=[(i,p) for i,e in enumerate(rules) for p in paths(e) if at(e,p).op=='const']
    if not slots: return None
    i,p=pick(slots,rng); r=list(rules); old=at(r[i],p).value
    # Coordinate perturbation on a bounded exact dyadic grid; occasional restart.
    nearby=[v for v in GRID if v!=old and abs(v-old)<=Fraction(1,4)]
    choices=nearby if nearby and rng.random()<.8 else [v for v in GRID if v!=old]
    r[i]=replace(r[i],p,const(pick(choices,rng)))
    return tuple(r)

def linear_seed(prepared,rules,ledger):
    """Fit weighted-monomial ASTs from observed midpoint slopes, not the RHS.
    The seed is an approximation; actual fit/selection still uses RK4.
    Caller charges an additional attempt before invoking this routine."""
    if not prepared.task.ode: return None
    obs=prepared.fit; mid=(obs[:,1:,:]+obs[:,:-1,:])/2
    slopes=(obs[:,1:,:]-obs[:,:-1,:])/.15
    pts={v:mid[:,:,i].ravel() for i,v in enumerate(prepared.task.terminals)}
    out=[]
    for i,e in enumerate(rules):
        terms=e.args if e.op=='+' else (e,)
        if not all(t.op=='*' and t.args[0].op=='const' and all(at(t.args[1],p).op in ('var','*') for p in paths(t.args[1])) for t in terms):
            out.append(e); continue
        certify_monomials=[t.args[1] for t in terms]
        D=np.column_stack([ast_value(m,pts,prepared.task.domain,ledger) for m in certify_monomials])
        if np.linalg.matrix_rank(D)<len(terms): out.append(e); continue
        beta=np.linalg.lstsq(D,slopes[:,:,i].ravel(),rcond=None)[0]
        if not np.isfinite(beta).all(): out.append(e); continue
        # Finite coefficient grid, not clipping an evaluated symbolic expression.
        vals=[min(GRID,key=lambda v:abs(float(v)-b)) for b in beta]
        fitted=[binary('*',const(v),m) for v,m in zip(vals,certify_monomials)]
        out.append(fitted[0] if len(fitted)==1 else binary('+',*fitted))
    return tuple(out)

def ranked_population(pop,limit,key):
    """Keep nondominated candidates first, fill spare slots by Pareto rank."""
    remaining=list(pop); selected=[]
    while remaining and len(selected)<limit:
        front=pareto_front(remaining)
        selected.extend(sorted(front,key=key)[:limit-len(selected)])
        remaining=[x for x in remaining if x not in front]
    return selected

def error(task,r): return float(np.mean(r*r)) if task.ode else float(np.max(r))

def search_error(task,r):
    # Both ODE trajectories must be modeled well; do not average away a miss.
    # Held-out error retains the original pooled-MSE success definition.
    return float(np.max(trajectory_mse(task,r))) if task.ode else error(task,r)


def ode_regularized_mdl(bits,r):
    # An explicitly penalized description length: two times the model code,
    # fixed original residual code. Not an unpenalized likelihood/MDL claim.
    return 2*bits+len(r)*math.log2(9)+float(np.abs(np.rint(r/.01)).sum())*(-math.log2(.8))


def fit_candidate(prepared,rules,rng,ledger,fit_trials=2):
    """First structural proposal already charged. Each additional coefficient
    trial is a new candidate attempt. Fit on fit split only; select once.
    Invalid proposals are charged and never rewarded. No simplification is
    executed: original ASTs retain the exact certified domain.
    """
    task=prepared.task; best=None; best_error=math.inf
    for j in range(fit_trials):
        if j:
            if ledger.counts['N_attempt']>=ledger.caps.get('N_attempt',ledger.limit): break
            base=best if best is not None else rules
            if j==1 and task.ode and any(e.op in ('+','*') for e in base):
                ledger.charge('N_attempt')
                try: v=linear_seed(prepared,base,ledger)
                except DomainError: continue
                if v is None or v==base: v=coefficient_variant(base,rng)
                if v is None: continue
            else:
                v=coefficient_variant(base,rng)
                if v is None: break
                ledger.charge('N_attempt')
            candidate=v
        else: candidate=rules
        try:
            r=residual(prepared,candidate,'fit',ledger); e=search_error(task,r)
            if np.isfinite(e) and e<best_error: best,best_error=candidate,e
        except DomainError: continue
    if best is None: return None
    before=ledger.spent
    try: r=residual(prepared,best,'select',ledger)
    except DomainError: return None
    e=search_error(task,r)
    if not np.isfinite(e): return None
    bits=sum(code_length(x,len(task.terminals)) for x in best)
    # two-sided geometric code for residuals quantized to 0.01; fixed r=.8.
    mdl=ode_regularized_mdl(bits,r) if task.ode else float(bits)
    return Candidate(best,e,bits,mdl,ledger.spent-before)

def choose_action(state,policy,rng):
    p=np.asarray(policy(state) if callable(policy) else policy,float)
    if p.shape!=(5,) or not np.isfinite(p).all() or np.any(p<0) or not np.isclose(p.sum(),1): raise ValueError('invalid policy')
    legal=legal_actions(state); ix=[ACTIONS.index(a) for a in legal]; weights=p[ix]
    if weights.sum()==0: raise ValueError('no mass on legal actions')
    return legal[int(rng.choice(len(legal),p=weights/weights.sum()))]

def step(state,prepared,policy,rng_factory,ledger,forced=None,population_size=12,fit_trials=2,restart_sampler=None):
    if population_size<2 or fit_trials<1: raise ValueError('invalid search configuration')
    if forced is not None and forced not in legal_actions(state): raise ValueError('illegal forced action')
    k=state.step; action=forced if forced is not None else choose_action(state,policy,rng_factory(0,k))
    ledger.charge('N_attempt'); state.step+=1
    rules=(restart_sampler(prepared.task,rng_factory(1,k),k) if action=='restart' and restart_sampler is not None else generate(state,prepared.task,action,rng_factory(1,k)))
    candidate=None; status='invalid'
    try:
        candidate=fit_candidate(prepared,rules,rng_factory(2,k),ledger,fit_trials)
        if candidate is not None:
            status='valid'; pool=state.population+[candidate]
            # Deduplicate exact trees within task only. All attempts remain charged.
            unique={}
            for c in pool:
                if c.rules not in unique or c.error<unique[c.rules].error: unique[c.rules]=c
            front=pareto_front(list(unique.values()))
            key=lambda c:(c.mdl,c.error,c.bits) if prepared.task.ode else (c.error,c.bits,c.run_work)
            state.population=ranked_population(list(unique.values()),population_size,key)
            # Track best error among admissible Pareto candidates; MDL breaks ties.
            b=min(front,key=lambda c:(c.error,c.mdl,c.bits,c.run_work))
            if state.best is None or (b.error,b.mdl)<(state.best.error,state.best.mdl): state.best=b
    except BudgetExceeded:
        status='budget'; state.history.append((action,status)); raise
    state.history.append((action,status)); return candidate

@dataclass(frozen=True)
class Result:
    success: bool
    error: float
    heldout_error: float
    counts: dict
    actual_work: int
    discovery_cost: int
    attempt_cost: int
    state: SearchState


def rng_factory(seed):
    return lambda mechanism,k: np.random.default_rng(np.random.SeedSequence([seed,mechanism,k]))

def run_task(task,seed,policy=UNIFORM,method='gp',work_limit=50000,attempt_limit=24,verify_reserve=6000,prior_profile=None):
    """First selection success stops search; one independent verification; no
    test feedback. Failures receive full caps in primary censored metrics.
    """
    if method not in ('random',*ARBITRATION_MODES) or not 0<verify_reserve<work_limit: raise ValueError('bad run settings')
    search=Ledger(work_limit-verify_reserve,{'N_attempt':attempt_limit}); state=SearchState(); verified=False; test_error=math.inf
    if prior_profile is not None and method!='prior': raise ValueError('prior profile requires independent prior mode')
    sampler=uniform_restart if method=='uniform' else None
    if prior_profile is not None: sampler=prior_restart(prior_profile)
    if method=='sobol':
        points=sobol_points(seed,task.outputs,attempt_limit)
        sampler=lambda t,r,k: decode_rules(t,points[k])
    try:
        data=prepare(task,search)
        while search.counts['N_attempt']<attempt_limit:
            forced,active_policy=arbitration_action(state,method)
            if method=='gp': active_policy=policy  # original GP/meta interface
            step(state,data,active_policy,rng_factory(seed),search,forced=forced,restart_sampler=sampler)
            if state.best is not None and state.best.error<=task.threshold: break
    except (BudgetExceeded,DomainError): pass
    verify=Ledger(verify_reserve,{'N_attempt':0})
    if state.best is not None and state.best.error<=task.threshold:
        try:
            test_error=error(task,residual(data,state.best.rules,'test',verify)); verified=test_error<=task.threshold
        except (BudgetExceeded,DomainError): pass
    total=Ledger(work_limit,{'N_attempt':attempt_limit}); total.merge(search); total.merge(verify)
    return Result(verified,math.inf if state.best is None else state.best.error,test_error,dict(total.counts),total.spent,total.spent if verified else work_limit,total.counts['N_attempt'] if verified else attempt_limit,state)

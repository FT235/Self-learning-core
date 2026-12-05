"""Causal meta-policy, task-independent evidence and conservative promotion.
No candidate or previous population persists in the MetaEvolver.
"""
from dataclasses import dataclass, field
from copy import deepcopy
import numpy as np
from .foundation import Budget, BudgetExceeded, DomainError
from .causal import paired_rollout, bounded_ci, empirical_bernstein_ci, transfer_eligible, robust_policy_gain, propose_policy, verify_policy, deployment_policy
from .testbeds import Ledger, prepare, COUNTERS
from .discoverer import ACTIONS, UNIFORM, SearchState, legal_actions, step, rng_factory, run_task

REFERENCE='restart'

GLOBAL_CONTEXT=(ACTIONS,0,0)

def context(state):
    # A single transferable context, restricted to snapshots with all actions
    # legal. Unsupported legal masks use the unchanged baseline (not pooled).
    legal=legal_actions(state)
    return GLOBAL_CONTEXT if legal==ACTIONS else (legal,0,0)

def population_quality(state,threshold):
    """Top-three threshold-normalized quality; empty slots have zero quality.
    Uses selection errors only; no oracle or final test outcomes."""
    if not np.isfinite(threshold) or threshold<=0: raise ValueError('positive threshold required')
    values=sorted((1/(1+c.error/threshold) for c in state.population),reverse=True)[:3]
    return float(sum(values)/3)

class BranchLedger(Ledger):
    """Bridge causal.py's branch budget and the exact operation ledger."""
    def __init__(self,budget,attempt_cap):
        super().__init__(budget.limit,{'N_attempt':attempt_cap}); self.budget=budget
    def charge(self,key,n=1):
        super().charge(key,n)
        self.budget.charge(n) # both ledgers have the same spent and limit

@dataclass(frozen=True)
class Audit:
    contrast: float
    counts: dict
    reserved: int
    actual: int
    branch_work: tuple


def audit_pair(state,prepared,action,reference,policy,seed,horizon,outer,attempt_cap=8):
    if action not in legal_actions(state) or reference not in legal_actions(state): raise ValueError('unsupported contrast')
    counts=dict.fromkeys(COUNTERS,0)
    def rollout(clone,forced,rng,budget):
        ledger=BranchLedger(budget,attempt_cap)
        try:
            step(clone,prepared,policy,rng,ledger,forced=forced)
            # Continue under the same frozen policy while work/attempts remain.
            while ledger.counts['N_attempt']<attempt_cap:
                step(clone,prepared,policy,rng,ledger)
        except BudgetExceeded: pass
        for k in COUNTERS: counts[k]+=ledger.counts[k]
        # Final bounded quality yields the same paired contrast as signed
        # progress from the shared initial snapshot. No clipping of rewards.
        return population_quality(clone,prepared.task.threshold)
    d,work=paired_rollout(state,action,reference,rollout,seed,horizon,outer)
    return Audit(d,counts,2*horizon,sum(work),work)

@dataclass
class MetaEvolver:
    environments: tuple=('logistic','lotka','sphere','rosenbrock')
    alpha: float=.05
    min_gain: float=.02
    tolerance: float=.05
    exploration: float=.10
    eta: float=.10
    interval_method: str="hoeffding"
    evidence: dict=field(default_factory=dict,init=False)
    policies: dict=field(default_factory=dict,init=False)
    seen_tasks: set=field(default_factory=set,init=False)
    rounds: int=field(default=0,init=False)
    validation_tasks: set=field(default_factory=set,init=False)
    training_tasks: set=field(default_factory=set,init=False)
    _pending: dict=field(default_factory=dict,init=False)
    def __post_init__(self):
        if len(set(self.environments))!=len(self.environments) or len(self.environments)<2 or not 0<self.alpha<1 or not 0<self.exploration<1: raise ValueError('invalid meta configuration')
        if self.interval_method not in ('hoeffding','bernstein'): raise ValueError('unknown interval method')
    def policy(self,state): return self.policies.get(context(state),UNIFORM).copy()
    def policy_for(self,task):
        # A new family is outside the approved transfer domain by definition.
        return self.policy if task.family in self.environments else lambda state: UNIFORM.copy()
    def effect_interval(self,values,alpha):
        if self.interval_method=='bernstein': return empirical_bernstein_ci(values,alpha)
        return bounded_ci(values,alpha) if len(values) else (-1.,1.)
    def record(self,task_id,env,z,a,d):
        if task_id in self.seen_tasks or task_id in self.validation_tasks or env not in self.environments or a==REFERENCE or a not in z[0] or REFERENCE not in z[0] or not np.isfinite(d) or abs(d)>1: raise ValueError('invalid or repeated task evidence')
        self.seen_tasks.add(task_id)
        self.evidence.setdefault((z,a,env),[]).append(float(d))
    def propose(self):
        """Simultaneous intervals and practical equivalence, not ICP non-rejection.
        Restricted to supported legal-action contexts. Full ICP on continuous
        search-state mechanisms is not claimed (foundation linear ICP remains).
        Unknown effects are [-1,1]. Reference effect is exactly zero.
        """
        self.rounds+=1
        proposals={}; diagnostics={}
        contexts=sorted({k[0] for k in self.evidence},key=repr)
        # alpha spending across adaptive rounds and prespecified action/env tests
        alpha=self.alpha/(self.rounds*(self.rounds+1)*max(1,len(contexts))*len(ACTIONS)*len(self.environments))
        for z in contexts:
            legal=z[0]; ix=[ACTIONS.index(a) for a in legal]
            old=self.policies.get(z,UNIFORM).copy(); sub=old[ix]/old[ix].sum()
            bounds=[]; scores=[]; eligible=[]
            for a in legal:
                if a==REFERENCE: intervals=[(0.,0.)]*len(self.environments)
                else: intervals=[self.effect_interval(self.evidence.get((z,a,e),[]),alpha) for e in self.environments]
                ok=a!=REFERENCE and transfer_eligible(intervals,self.min_gain,self.tolerance)
                bounds.append((min(x[0] for x in intervals),max(x[1] for x in intervals)))
                scores.append(bounds[-1][0]); eligible.append(ok)
            p=propose_policy(sub,scores,np.array(eligible),self.eta,self.exploration)
            gain=robust_policy_gain(sub,p,bounds)
            diagnostics[z]={'eligible':sum(eligible),'robust_gain':gain}
            # Preserve the original probability mass on currently illegal actions.
            if any(eligible) and gain>0:
                full=old.copy(); full[ix]=p*old[ix].sum()
                if np.min(full)>=self.exploration/len(ACTIONS)-1e-12: proposals[z]=full
        self._pending=deepcopy(proposals)
        return proposals,diagnostics
    def verify_and_commit(self,proposals,validation,work_limit,attempt_limit,runner=run_task):
        """Full-policy paired interventions on independent tasks per environment.
        validation: iterable (task, seed). Commit atomically only if every
        environment meets the original strict success gate. No test feedback.
        """
        if not proposals: return False,[],[]
        if set(proposals)!=set(self._pending) or any(not np.array_equal(p,self._pending[z]) for z,p in proposals.items()): raise ValueError('proposal lacks fresh causal authorization')
        validation=list(validation); ids=[(t.family,t.seed) for t,_ in validation]
        if len(set(ids))!=len(ids) or set(ids)&(self.seen_tasks|self.training_tasks|self.validation_tasks) or set(t.family for t,_ in validation)!=set(self.environments): raise ValueError('validation must be fresh and cover environments')
        self.validation_tasks.update(ids)
        self._pending.clear()
        old=deepcopy(self.policies); new={**old,**deepcopy(proposals)}
        def policy_from(p): return lambda s:p.get(context(s),UNIFORM).copy()
        pairs=[]; details=[]
        for t,seed in validation:
            a=runner(t,seed,policy_from(old),work_limit=work_limit,attempt_limit=attempt_limit)
            b=runner(t,seed,policy_from(new),work_limit=work_limit,attempt_limit=attempt_limit)
            pairs.append((t.family,a,b))
        accepted=True
        for e in self.environments:
            ps=[(a,b) for env,a,b in pairs if env==e]
            ok,ci=verify_policy([(a.attempt_cost-b.attempt_cost)/attempt_limit for a,b in ps],[(a.discovery_cost-b.discovery_cost)/work_limit for a,b in ps],[int(b.success)-int(a.success) for a,b in ps],alpha=self.alpha/(max(1,self.rounds)*(max(1,self.rounds)+1)*len(self.environments)))
            accepted &= ok; details.append((e,ok,ci))
        for z,p in proposals.items():
            selected=deployment_policy(old.get(z,UNIFORM),p,True,True,accepted)
            if accepted: self.policies[z]=selected
        return bool(accepted),pairs,details


def training_probe(task,seed,meta,work_limit=50000,attempt_limit=24,horizon=5000):
    """One prospective audit per independent task; branch reservations and
    real operation counts separately reported. No experimental winner committed.
    """
    if work_limit<=2*horizon or attempt_limit<6: raise ValueError('insufficient training cap')
    tid=(task.family,task.seed)
    if tid in meta.training_tasks or tid in meta.validation_tasks or tid in meta.seen_tasks: raise ValueError('training task already used')
    meta.training_tasks.add(tid)
    ledger=Ledger(work_limit-2*horizon,{'N_attempt':attempt_limit-4}); outer=Budget(2*horizon); state=SearchState(); audit=None
    try:
        data=prepare(task,ledger)
        # Fixed warmup, independent of observed effects. Audit at most once.
        for _ in range(4): step(state,data,meta.policy,rng_factory(seed),ledger)
        legal=legal_actions(state); actions=[a for a in legal if a!=REFERENCE]
        if actions:
            a=actions[int(np.random.default_rng(np.random.SeedSequence([seed,99])).integers(len(actions)))]; z=context(state)
            audit=audit_pair(state,data,a,REFERENCE,meta.policy,seed+100000,horizon,outer,attempt_cap=2)
            meta.record((task.family,task.seed),task.family,z,a,audit.contrast)
        while ledger.counts['N_attempt']<ledger.caps['N_attempt']:
            step(state,data,meta.policy,rng_factory(seed),ledger)
    except (BudgetExceeded,DomainError): pass
    counts={k:ledger.counts[k]+(audit.counts[k] if audit else 0) for k in COUNTERS}
    return counts,ledger.spent+outer.spent,audit


def balanced_training_probe(task,seed,meta,action,work_limit=80000,attempt_limit=32,horizon=9000,branch_attempts=8):
    """Preassigned treatment; no outcome-dependent replacement or resampling.
    One audit per independent task; reserve both branch caps before warmup.
    Unsupported snapshots are recorded as missing rather than forced illegally.
    """
    if action not in ('point','delete','crossover') or work_limit<=2*horizon or attempt_limit<=2*branch_attempts+10: raise ValueError('invalid design')
    tid=(task.family,task.seed)
    if tid in meta.training_tasks or tid in meta.validation_tasks or tid in meta.seen_tasks: raise ValueError('training task already used')
    meta.training_tasks.add(tid)
    ledger=Ledger(work_limit-2*horizon,{'N_attempt':attempt_limit-2*branch_attempts})
    outer=Budget(2*horizon); state=SearchState(); audit=None
    try:
        data=prepare(task,ledger)
        for _ in range(6): step(state,data,meta.policy,rng_factory(seed),ledger)
        if context(state)==GLOBAL_CONTEXT:
            audit=audit_pair(state,data,action,REFERENCE,meta.policy,seed+100000,horizon,outer,attempt_cap=branch_attempts)
            meta.record(tid,task.family,GLOBAL_CONTEXT,action,audit.contrast)
        while ledger.counts['N_attempt']<ledger.caps['N_attempt']:
            step(state,data,meta.policy,rng_factory(seed),ledger)
    except (BudgetExceeded,DomainError): pass
    counts={k:ledger.counts[k]+(audit.counts[k] if audit else 0) for k in COUNTERS}
    return counts,ledger.spent+outer.spent,audit

# Step 3.7: one prespecified round of discrete, whole-prior interventions.
# Legacy operator MetaEvolver remains unchanged.
from .discoverer import PRIOR_PROFILES, prior_restart
from types import MappingProxyType

PRIOR_ENVIRONMENTS=('logistic','lotka','sphere')
PRIOR_ARMS=('sparse_linear','quadratic_pair')
PRIOR_REFERENCE='fixed'

@dataclass(frozen=True)
class PriorAudit:
    contrast: float
    counts: dict
    actual: int
    charged: int
    reserved: int
    branch_work: tuple


def prior_audit(task,seed,arm,work_limit=80000,attempt_limit=28,horizon=9000,branch_attempts=8):
    """Intervene on the complete restart distribution for both short branches.
    Empty cloned state, common exogenous streams, fit/select only; one task is
    one independent unit. Preparation is charged once and never uses test data.
    """
    if task.family not in PRIOR_ENVIRONMENTS or arm not in PRIOR_ARMS:
        raise ValueError('unsupported prior audit')
    if not 0<2*horizon<work_limit or not 0<2*branch_attempts<=attempt_limit:
        raise ValueError('insufficient audit budget')
    prep=Ledger(work_limit-2*horizon,{'N_attempt':0}); data=prepare(task,prep)
    outer=Budget(2*horizon); counts=dict(prep.counts)
    def rollout(state,profile,rng,budget):
        ledger=BranchLedger(budget,branch_attempts); sampler=prior_restart(profile)
        try:
            while ledger.counts['N_attempt']<branch_attempts:
                step(state,data,UNIFORM,rng,ledger,forced='restart',restart_sampler=sampler)
        except BudgetExceeded: pass
        for k in COUNTERS: counts[k]+=ledger.counts[k]
        return population_quality(state,task.threshold)
    d,work=paired_rollout(SearchState(),arm,PRIOR_REFERENCE,rollout,seed,horizon,outer)
    actual=sum(counts.values()); charged=prep.spent+outer.spent
    assert actual==prep.spent+sum(work)<=charged<=work_limit
    assert counts['N_attempt']<=attempt_limit
    return PriorAudit(d,counts,actual,charged,outer.spent,work)


class PriorMetaEvolver:
    """Single-round discrete profile selection; no ASTs or populations persist.
    Predeclared arms and environments. All candidates have simultaneous EB
    intervals; choose at most one qualified arm, then validate on fresh tasks.
    Original strict policy validation (Hoeffding, all metrics and families).
    """
    alpha=.05
    min_gain=.02
    tolerance=.05
    environments=PRIOR_ENVIRONMENTS
    arms=PRIOR_ARMS
    @property
    def interval_alpha(self): return self.alpha/(2*len(PRIOR_PROFILES)*len(self.environments))
    def __init__(self):
        self._profile=PRIOR_REFERENCE; self._pending=None; self._closed=False
        self._evidence={}; self._seen=set(); self._validation=set(); self._log=[]
        self._log.append(dict(event='initial',profile=self._profile,weights=PRIOR_PROFILES[self._profile].weights))
    @property
    def profile(self): return self._profile
    @property
    def evidence(self): return MappingProxyType({k:tuple(v) for k,v in self._evidence.items()})
    @property
    def audit_log(self): return deepcopy(self._log)
    def profile_for(self,task):
        return self._profile if task.family in self.environments else PRIOR_REFERENCE
    def record(self,task,arm,contrast):
        tid=(task.family,task.seed)
        if self._closed or tid in self._seen or tid in self._validation or task.family not in self.environments or arm not in self.arms or not np.isfinite(contrast) or abs(contrast)>1:
            raise ValueError('invalid, repeated or late prior evidence')
        self._seen.add(tid); self._evidence.setdefault((arm,task.family),[]).append(float(contrast))
    def propose(self):
        if self._closed: raise ValueError('one preregistered round only')
        self._closed=True; diag={}; eligible=[]
        for a in self.arms:
            intervals=[empirical_bernstein_ci(self._evidence.get((a,e),[]),self.interval_alpha) for e in self.environments]
            ok=transfer_eligible(intervals,self.min_gain,self.tolerance)
            gain=robust_policy_gain([1,0],[0,1],[(0.,0.),(min(x[0] for x in intervals),max(x[1] for x in intervals))])
            diag[a]=dict(intervals=intervals,eligible=bool(ok and gain>0),robust_gain=gain)
            self._log.append(dict(event='candidate',profile=a,weights=PRIOR_PROFILES[a].weights,**diag[a]))
            if ok and gain>0: eligible.append((gain,a))
        self._pending=max(eligible)[1] if eligible else None
        self._log.append(dict(event='proposal' if self._pending else 'abstain',profile=self._pending,weights=PRIOR_PROFILES[self._pending].weights if self._pending else None))
        return self._pending,diag
    def verify_and_commit(self,proposal,validation,work_limit,attempt_limit,runner=run_task):
        if proposal is None or proposal!=self._pending: raise ValueError('proposal lacks fresh causal authorization')
        validation=list(validation); ids=[(t.family,t.seed) for t,_ in validation]
        if len(set(ids))!=len(ids) or set(ids)&(self._seen|self._validation) or set(t.family for t,_ in validation)!=set(self.environments):
            raise ValueError('fresh validation must cover all environments')
        self._validation.update(ids); self._pending=None
        pairs=[]; details=[]
        for t,s in validation:
            a=runner(t,s,method='prior',prior_profile=PRIOR_REFERENCE,work_limit=work_limit,attempt_limit=attempt_limit)
            b=runner(t,s,method='prior',prior_profile=proposal,work_limit=work_limit,attempt_limit=attempt_limit)
            pairs.append((t.family,a,b))
        accepted=True
        for e in self.environments:
            ps=[(a,b) for env,a,b in pairs if env==e]
            ok,ci=verify_policy([(a.attempt_cost-b.attempt_cost)/attempt_limit for a,b in ps],[(a.discovery_cost-b.discovery_cost)/work_limit for a,b in ps],[int(b.success)-int(a.success) for a,b in ps],alpha=self.alpha/(2*len(self.environments)))
            accepted &= ok; details.append((e,ok,ci))
        # Apply the original fail-closed deployment decision as well.
        choice=deployment_policy([1.,0.],[0.,1.],True,True,accepted)
        if choice[1]==1.: self._profile=proposal
        self._log.append(dict(event='commit' if accepted else 'rollback',profile=self._profile,weights=PRIOR_PROFILES[self._profile].weights,validation=details))
        return bool(accepted),pairs,details

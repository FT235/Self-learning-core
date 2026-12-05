"""SELC Step 3.1: conservative arithmetic and numerical contracts.

All expression variables are dimensionless. Exact rational interval arithmetic
certifies domains, not floating-point accuracy. No protected division or clipping.
"""
from dataclasses import dataclass, field
from fractions import Fraction
import math
import numpy as np


class DomainError(ValueError):
    pass


class BudgetExceeded(RuntimeError):
    pass


def normalize_objective(values, probes):
    """Affine-invariant in exact arithmetic; fail closed on unusable probe spread."""
    v, p = np.asarray(values, dtype=float), np.asarray(probes, dtype=float)
    if p.ndim != 1 or p.size < 2 or not np.isfinite(p).all() or not np.isfinite(v).all():
        raise DomainError("finite values and at least two probes required")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="raise"):
            scale = np.max(np.abs(p-p[0]))
            if scale == 0:
                raise DomainError("zero probe spread; objective signal unavailable")
            result = (v-p[0])/scale
    except FloatingPointError as exc:
        raise DomainError("normalization not representable") from exc
    return result


@dataclass
class Budget:
    limit: int
    spent: int = field(default=0, init=False)

    def __post_init__(self):
        if type(self.limit) is not int or self.limit < 0:
            raise ValueError("budget must be a nonnegative integer")

    def charge(self, units=1):
        if type(units) is not int or units <= 0:
            raise ValueError("charge must be positive integer")
        if self.spent+units > self.limit:
            raise BudgetExceeded("work limit")
        self.spent += units


@dataclass(frozen=True)
class Expr:
    op: str
    args: tuple = ()
    value: object = None

    def __post_init__(self):
        if not isinstance(self.args, tuple):
            raise ValueError("immutable tuple required")
        if self.op == "var":
            if self.args or not isinstance(self.value, str) or not self.value:
                raise ValueError("invalid variable")
        elif self.op == "const":
            if self.args or not isinstance(self.value, Fraction):
                raise ValueError("constant must be exact Fraction")
        elif self.op in {"+", "*", "/"}:
            if len(self.args) != 2 or self.value is not None or not all(isinstance(a, Expr) for a in self.args):
                raise ValueError("binary expression required")
        else:
            raise ValueError("unsupported operator")

    @property
    def nodes(self):
        return 1+sum(a.nodes for a in self.args)

    @property
    def depth(self):
        return 1+max((a.depth for a in self.args), default=0)


def var(name):
    return Expr("var", value=name)


def const(value):
    return Expr("const", value=Fraction(value))


def binary(op, a, b):
    return Expr(op, (a, b))


def interval(expr, domain):
    """Sound exact interval enclosure; conservative for correlated subexpressions."""
    if expr.op == "const":
        return expr.value, expr.value
    if expr.op == "var":
        lo, hi = map(Fraction, domain[expr.value])
        if lo > hi:
            raise DomainError("invalid interval")
        return lo, hi
    a, b = (interval(x, domain) for x in expr.args)
    if expr.op == "+":
        return a[0]+b[0], a[1]+b[1]
    if expr.op == "/":
        if b[0] <= 0 <= b[1]:
            raise DomainError("denominator not certified nonzero")
        b = (1/b[1], 1/b[0])
    products = [x*y for x in a for y in b]
    return min(products), max(products)


def exact_eval(expr, point):
    if expr.op == "const":
        return expr.value
    if expr.op == "var":
        return Fraction(point[expr.value])
    a, b = (exact_eval(x, point) for x in expr.args)
    if expr.op == "+":
        return a+b
    if expr.op == "*":
        return a*b
    if not b:
        raise DomainError("zero denominator")
    return a/b


def evaluate(expr, point):
    """Float64 evaluation, rejecting undefined/nonfinite intermediates."""
    def rec(e):
        if e.op == "const":
            v = np.float64(e.value)
            if not np.isfinite(v) or (v == 0 and e.value != 0):
                raise DomainError("constant not representable")
            return v
        if e.op == "var":
            v = np.float64(point[e.value])
            if not np.isfinite(v):
                raise DomainError("nonfinite variable")
            return v
        a,b = map(rec,e.args)
        if e.op == "+":
            return a+b
        if e.op == "*":
            return a*b
        return a/b
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise", under="raise"):
            out = rec(expr)
        if not np.isfinite(out):
            raise DomainError("nonfinite result")
        return float(out)
    except (FloatingPointError, OverflowError) as exc:
        raise DomainError("nonrepresentable expression") from exc


def _canonicalize(expr, domain):
    """Exact identities on certified domain only; no general semantic hashing.

    Return expression plus trace of named rewrite rules. Float evaluation must
    separately be checked where arithmetic ordering or rounding matters.
    """
    interval(expr, domain)  # validate original BEFORE deleting any subtree
    trace = []
    zero, one = const(0), const(1)
    def rec(e):
        if not e.args:
            return e
        a,b = map(rec,e.args)
        if a.op == b.op == "const":
            trace.append("constant_fold")
            return const(exact_eval(binary(e.op,a,b),{}))
        if e.op == "+":
            if a == zero or b == zero:
                trace.append("add_zero")
                return b if a == zero else a
        if e.op == "*":
            if a == one or b == one:
                trace.append("multiply_one")
                return b if a == one else a
        if e.op == "/":
            if b == one:
                trace.append("divide_one")
                return a
            if a == b:
                # Original domain certificate proves denominator is nonzero.
                trace.append("self_division_nonzero")
                return one
        if e.op in {"+","*"} and repr(a)>repr(b):
            trace.append("commute")
            a,b=b,a
        return binary(e.op,a,b)
    result = rec(expr)
    interval(result,domain)
    return result, tuple(trace)


@dataclass(frozen=True)
class CertifiedRewrite:
    original: Expr
    expression: Expr
    domain: tuple
    trace: tuple

    def evaluate(self, point, atol=1e-12, rtol=1e-12):
        """Audit evaluation: enforce the original certified domain and
        compare floating-point results, rejecting numerical disagreement."""
        for name, lo, hi in self.domain:
            try:
                x = Fraction(point[name])
            except (ValueError, OverflowError) as exc:
                raise DomainError("invalid point") from exc
            if not lo <= x <= hi:
                raise DomainError("outside certified domain")
        a,b = evaluate(self.original,point),evaluate(self.expression,point)
        if not math.isclose(a,b,rel_tol=rtol,abs_tol=atol):
            raise DomainError("numerical rewrite disagreement")
        return b


def canonicalize(expr, domain):
    """Return a domain-bound rewrite certificate, not an unguarded rule."""
    bounds=tuple(sorted((name,Fraction(lo),Fraction(hi)) for name,(lo,hi) in domain.items()))
    if any(lo>hi for _,lo,hi in bounds):
        raise DomainError("invalid domain")
    reduced,trace=_canonicalize(expr,{name:(lo,hi) for name,lo,hi in bounds})
    return CertifiedRewrite(expr,reduced,bounds,trace)


def check_complexity(expr, max_nodes=15, max_depth=5):
    return expr.nodes <= max_nodes and expr.depth <= max_depth


def break_even(meta, baseline, evolved):
    """Minimum integer deployments for strict savings; None if no savings."""
    m,b,e = map(Fraction,(meta,baseline,evolved))
    if min(m,b,e)<0:
        raise ValueError("negative cost")
    return None if e>=b else math.floor(m/(b-e))+1

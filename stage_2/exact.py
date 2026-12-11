"""Bounded real-algebraic JSON numbers; no parsing of arbitrary expressions."""
from functools import lru_cache
import re
import sympy as sp

class InputError(ValueError):
    pass
class BudgetError(ValueError):
    pass

MAX_BITS = 4096
MAX_DEGREE = 128
MAX_EXPR_NODES = 1024
X = sp.Symbol('x')
RATIONAL = re.compile(r'-?[0-9]+(?:/[1-9][0-9]*)?\Z')
DECIMAL = re.compile(r'-?[0-9]+\.[0-9]+\Z')

def integer(x):
    if type(x) is not int:
        raise InputError('expected JSON integer')
    if x.bit_length() > MAX_BITS:
        raise BudgetError('integer bit limit')
    return sp.Integer(x)

def rational(x):
    if type(x) is int:
        return integer(x)
    if type(x) is not str or len(x) > 2500 or not (RATIONAL.fullmatch(x) or DECIMAL.fullmatch(x)):
        raise InputError('expected exact rational string or integer')
    y = sp.Rational(x)
    if max(int(y.p).bit_length(), int(y.q).bit_length()) > MAX_BITS:
        raise BudgetError('rational bit limit')
    return y

@lru_cache(maxsize=16384)
def canonical(x):
    """Return exact rational or (irreducible primitive polynomial, real root index).
    same_root uses bounded error evaluation, not a float tolerance.
    """
    if x.is_Rational:
        y = sp.Rational(x)
        if max(int(y.p).bit_length(), int(y.q).bit_length()) > MAX_BITS:
            raise BudgetError('rational bit limit')
        return ('q', int(y.p), int(y.q))
    if x.is_real is not True or x.is_algebraic is False:
        raise InputError('not a real algebraic number')
    try:
        p = sp.Poly(sp.minpoly(x, X), X, domain=sp.QQ).clear_denoms()[1].primitive()[1]
        if p.LC() < 0: p = -p
        if p.degree() > MAX_DEGREE or any(int(c).bit_length() > MAX_BITS for c in p.all_coeffs()):
            raise BudgetError('algebraic degree/coefficient limit')
        if p.degree() == 1:
            return canonical(-p.TC()/p.LC())
        roots = p.real_roots(radicals=False)
        matches = [i for i, root in enumerate(roots) if p.same_root(root, x)]
        if len(matches) != 1:
            raise InputError('cannot identify isolated real root')
        return ('a', tuple(map(int,p.all_coeffs())), matches[0])
    except (BudgetError, InputError):
        raise
    except (ValueError, TypeError, NotImplementedError, sp.PolynomialError) as e:
        raise InputError(f'algebraic normalization failed: {e}') from e

@lru_cache(maxsize=16384)
def normalize(x):
    # Simplify common rational/radical arithmetic without using float.
    x = sp.cancel(sp.expand(x))
    key = canonical(x)
    if key[0] == 'q': return sp.Rational(key[1], key[2])
    return x

@lru_cache(maxsize=16384)
def sign(x):
    x = normalize(x)
    if x.is_Rational: return (1 if x > 0 else -1 if x < 0 else 0)
    k = canonical(x)
    p = sp.Poly.from_list(k[1], gens=X)
    root = p.real_roots(radicals=False)[k[2]]
    if root.is_positive is True: return 1
    if root.is_negative is True: return -1
    if root.is_zero is True: return 0
    raise InputError('exact sign unresolved')

def eq(a,b): return sign(a-b) == 0

class NumberReader:
    def __init__(self): self.nodes = 0
    def read(self, obj, level=0):
        self.nodes += 1
        if self.nodes > MAX_EXPR_NODES or level > 32:
            raise BudgetError('number expression budget')
        if type(obj) in (str,int): return rational(obj)
        if type(obj) is not dict or len(obj) != 1: raise InputError('invalid exact number')
        op, arg = next(iter(obj.items()))
        def child(a): return self.read(a,level+1)
        if op in ('add','mul'):
            if type(arg) is not list or not arg or len(arg)>64: raise InputError('invalid operands')
            vals = [child(a) for a in arg]
            # conservative degree estimate before expensive normalization
            degree = 1
            for a in vals:
                k = canonical(a); degree *= len(k[1])-1 if k[0]=='a' else 1
                if degree>MAX_DEGREE: raise BudgetError('expression degree estimate')
            x = sp.Add(*vals) if op=='add' else sp.Mul(*vals)
        elif op=='neg': x = -child(arg)
        elif op=='div':
            if type(arg) is not list or len(arg)!=2: raise InputError('division needs two operands')
            a,b = map(child,arg)
            if sign(b)==0: raise InputError('division by zero')
            x=a/b
        elif op=='sqrt':
            a=child(arg)
            if sign(a)<0: raise InputError('negative square root')
            k=canonical(a)
            if k[0]=='a' and 2*(len(k[1])-1)>MAX_DEGREE: raise BudgetError('sqrt degree estimate')
            x=sp.sqrt(a)
        elif op=='root':
            if type(arg) is not dict or set(arg)!={'poly','interval'}: raise InputError('root fields')
            coeff, interval=arg['poly'],arg['interval']
            if type(coeff) is not list or not 2<=len(coeff)<=MAX_DEGREE+1: raise InputError('root polynomial degree')
            cc=list(map(integer,coeff))
            if cc[0]==0: raise InputError('zero leading coefficient')
            if type(interval) is not list or len(interval)!=2: raise InputError('root interval')
            lo,hi=map(rational,interval)
            if lo>=hi: raise InputError('unordered root interval')
            poly=sp.Poly.from_list(cc,gens=X)
            if poly.eval(lo)==0 or poly.eval(hi)==0: raise InputError('root interval endpoint')
            roots=[r for r,_ in poly.real_roots(multiple=False,radicals=False) if bool(lo<r) and bool(r<hi)]
            if len(roots)!=1: raise InputError('interval must isolate exactly one real root')
            x=roots[0]
        else: raise InputError('unknown exact-number operator')
        return normalize(x)

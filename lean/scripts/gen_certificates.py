"""Generate the Bernstein-certificate Lean files for the Peano kernels (n = 2, 3).

Run from the `lean/` directory:

    python3 scripts/gen_certificates.py

Requires sympy. Writes

    GaussLobattoBounds/KernelCertificates.lean
    GaussLobattoBounds/KernelBounds.lean

For every piece [a, b] between consecutive nodes, the polynomial K_G (or K_L - K_G) is written in
the Bernstein basis (t - a)^i (b - t)^(N - i). The Bernstein coefficients are exact elements of
Q(sqrt 3) (n = 2) or Q(sqrt 3, sqrt 5) (n = 3). Lean re-checks the identity with
`linear_combination` and the non-negativity of every coefficient from rational enclosures of the
nodes, so nothing computed here is trusted.
"""
import sympy as sp
from fractions import Fraction
t,u=sp.symbols('t u',real=True)

def to_basis(expr, gens):
    """express algebraic number in terms of generator symbols; gens: dict sqrt-> lean expr (sympy)"""
    e=sp.expand(sp.radsimp(sp.expand(expr)))
    out=0
    for term,coef in e.as_coefficients_dict().items():
        if term==1: out+=coef
        else:
            if term not in gens: raise ValueError(f"unknown radical {term} in {e}")
            out+=coef*gens[term]
    return sp.expand(out)

def lean(e):
    s=sp.sstr(sp.expand(e)) if not isinstance(e,str) else e
    s=s.replace('**','^')
    return s

def bern_coeffs(P,a,b,N):
    Q=sp.expand(P.subs(t,a+(b-a)*u))
    poly=sp.Poly(Q,u)
    A=[poly.coeff_monomial(u**j) for j in range(N+1)]
    return [sum(sp.binomial(i,j)/sp.binomial(N,j)*A[j] for j in range(i+1)) for i in range(N+1)]

def gen_piece(name, Pnat_sym, Pnat_rad, a_sym,b_sym,a_rad,b_rad, N, syms, rels, radmap, bounds):
    # Pnat_sym: sympy expr in t and generator symbols; Pnat_rad same with radicals
    B=bern_coeffs(sp.expand(Pnat_rad),a_rad,b_rad,N)
    betas=[]
    for i in range(N+1):
        beta_rad=B[i]*sp.binomial(N,i)/(b_rad-a_rad)**N
        beta=to_basis(beta_rad, radmap)
        num=float(sp.N(beta_rad,40))
        assert num>=-1e-25, (name,i,num)
        betas.append((beta,num))
    T=[(t-a_sym)**i*(b_sym-t)**(N-i) for i in range(N+1)]
    E=sp.expand(Pnat_sym - sum(be*Ti for (be,_),Ti in zip(betas,T)))
    q,rem=sp.reduced(E, [sym**2 - val for sym,val in zip(syms,[sp.Rational(r) for r in bounds['sq']])], t, *syms)
    assert rem==0, (name, rem)
    lc=" + ".join(f"({lean(qq)}) * h{sym}" for qq,sym in zip(q,syms) if sp.expand(qq)!=0)
    rhs=" + ".join(f"({lean(be)}) * ((t - ({lean(a_sym)})) ^ {i} * (({lean(b_sym)}) - t) ^ {N-i})" for i,(be,_) in enumerate(betas))
    hyps=" ".join(f"(h{sym} : {sym} ^ 2 = {sq})" for sym,sq in zip(syms,bounds['sq']))
    bnd=bounds['hyps']
    lines=[f"lemma {name} ({' '.join(str(x) for x in syms)} t : ℝ) {hyps}",
           f"    {bnd}",
           f"    (ht₁ : {lean(a_sym)} ≤ t) (ht₂ : t ≤ {lean(b_sym)}) :",
           f"    0 ≤ {lean(Pnat_sym)} := by",
           f"  have hP : {lean(Pnat_sym)} =",
           f"      {rhs} := by",
           (f"    linear_combination {lc}" if lc else "    ring"),
           f"  rw [hP]",
           f"  have ha : 0 ≤ t - ({lean(a_sym)}) := by linarith",
           f"  have hb : 0 ≤ ({lean(b_sym)}) - t := by linarith"]
    names=[]
    for i,(be,num) in enumerate(betas):
        lines.append(f"  have p{i} : 0 ≤ ({lean(be)}) * ((t - ({lean(a_sym)})) ^ {i} * (({lean(b_sym)}) - t) ^ {N-i}) :=")
        lines.append(f"    mul_nonneg (by linarith) (mul_nonneg (pow_nonneg ha _) (pow_nonneg hb _))")
        names.append(f"p{i}")
    lines.append(f"  linarith [{', '.join(names)}]")
    return "\n".join(lines)

def rat(x, up=False):
    v=sp.N(x,60); k=10**12
    n=sp.ceiling(v*k) if up else sp.floor(v*k)
    return f"{n}/{k}"

out=[]
# ---------------- n = 2 ----------------
s=sp.Symbol('s'); srad=1/sp.sqrt(3)
radmap2={sp.sqrt(3):3*s}
b2={'sq':['1/3'],'hyps':f"(hs₁ : {rat(srad)} ≤ s) (hs₂ : s ≤ {rat(srad,up=True)})"}
I4=(1-t)**4/4
def tp(x,k): return (x-t)**k
pieces2=[ # name, a, b, P (sym)
 ('n2_EG_1',-1,-s, I4 - (tp(-s,3)+tp(s,3))),
 ('n2_EG_2',-s,0, I4 - tp(s,3)),
 ('n2_EG_3',0,s, I4 - tp(s,3)),
 ('n2_EG_4',s,1, I4),
 ('n2_dom_1',-1,-s, (sp.Rational(4,3)*tp(0,3)+sp.Rational(1,3)*tp(1,3)-I4) - (I4 - (tp(-s,3)+tp(s,3)))),
 ('n2_dom_2',-s,0, (sp.Rational(4,3)*tp(0,3)+sp.Rational(1,3)*tp(1,3)-I4) - (I4 - tp(s,3))),
 ('n2_dom_3',0,s, (sp.Rational(1,3)*tp(1,3)-I4) - (I4 - tp(s,3))),
 ('n2_dom_4',s,1, (sp.Rational(1,3)*tp(1,3)-I4) - I4),
]
for name,a,b,P in pieces2:
    sub={s:srad}
    out.append(gen_piece(name,P,P.subs(sub),a,b,sp.sympify(a).subs(sub),sp.sympify(b).subs(sub),4,[s],None,radmap2,b2))
# ---------------- n = 3 ----------------
c,d=sp.symbols('c d'); crad=sp.sqrt(sp.Rational(3,5)); drad=1/sp.sqrt(5)
radmap3={sp.sqrt(15):5*c, sp.sqrt(5):5*d, sp.sqrt(3):5*c*d}
cd=crad*drad
b3={'sq':['3/5','1/5'],'hyps':f"(hc₁ : {rat(crad)} ≤ c) (hc₂ : c ≤ {rat(crad,up=True)}) (hd₁ : {rat(drad)} ≤ d) (hd₂ : d ≤ {rat(drad,up=True)})\n    (hcd₁ : {rat(cd)} ≤ c * d) (hcd₂ : c * d ≤ {rat(cd,up=True)})"}
I6=(1-t)**6/6
Gn=[(-c,sp.Rational(5,9)),(0,sp.Rational(8,9)),(c,sp.Rational(5,9))]
Ln=[(-1,sp.Rational(1,6)),(-d,sp.Rational(5,6)),(d,sp.Rational(5,6)),(1,sp.Rational(1,6))]
bps=[(-1,-1.0),(-c,-0.7746),(-d,-0.4472),(0,0.0),(d,0.4472),(c,0.7746),(1,1.0)]
for j,((a,af),(b,bf)) in enumerate(zip(bps[:-1],bps[1:]),1):
    mid=(af+bf)/2
    sub={c:crad,d:drad}
    gpart=sum(w*tp(x,5) for x,w in Gn if float(sp.N(sp.sympify(x).subs(sub)))>mid)
    lpart=sum(w*tp(x,5) for x,w in Ln if float(sp.N(sp.sympify(x).subs(sub)))>mid)
    EG=I6-gpart; EL=lpart-I6
    for nm,P in [(f'n3_EG_{j}',EG),(f'n3_dom_{j}',EL-EG)]:
        out.append(gen_piece(nm,P,P.subs(sub),a,b,sp.sympify(a).subs(sub),sp.sympify(b).subs(sub),6,[c,d],None,radmap3,b3))
hdr='''/-
Copyright (c) 2026 Tomasz Kania, Szymon Wąsowicz. All rights reserved.
Released under the license described in the repository's LICENSE file.
Authors: Tomasz Kania, Szymon Wąsowicz
-/
module

public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.LinearCombination
public import Mathlib.Tactic.Ring
public import Mathlib.Basic.Real.Basic

/-!
# Bernstein certificates for the Peano kernels (`n = 2, 3`)

**This file is generated by `lean/scripts/gen_certificates.py`; do not edit by hand.**

Each lemma states that one piece of a Peano kernel, `K_G` or `K_L - K_G` for `n = 2` or `n = 3`,
is non-negative on a subinterval `[a, b]` between consecutive nodes. The proof writes the
polynomial in the Bernstein basis `(t - a)^i (b - t)^(N - i)` of `[a, b]`. The identity is checked
by `linear_combination` modulo the defining relations of the irrational nodes:
`s² = 1/3` for `n = 2` (`s = 1/√3`), and `c² = 3/5`, `d² = 1/5` for `n = 3`
(`c = √(3/5)`, `d = 1/√5`). Each Bernstein coefficient is then shown to be non-negative from
rational enclosures of the nodes.
-/

@[expose] public section

-- the bound hypotheses are used by `linarith` through the local context
set_option linter.unusedVariables false

namespace GaussLobatto.Certificates

'''
open('GaussLobattoBounds/KernelCertificates.lean','w').write(hdr+"\n\n".join(out)+"\n\nend GaussLobatto.Certificates\n")
print("ok", len(out))

# ---------------------------------------------------------------------------
# Second output: KernelBounds.lean (case split over pieces, using the certificates)
# ---------------------------------------------------------------------------
import math
def kernel_proof(thm, n, k, Gname, Lname, Gnodes, Lnodes, bps, certpre, certargs, ctx, which):
    # Gnodes/Lnodes: list of (lean_str, float); bps: interior breakpoints list of (lean_str, float)
    lines=[]
    if which=='EG':
        stmt=f"theorem {thm} (t : ℝ) (ht : t ∈ Icc (-1 : ℝ) 1) : 0 ≤ (I - {Gname}).kernel {k} t := by"
        lines.append(stmt)
        lines.append(f"  rw [{Gname}, kernel_I_sub_rule _ _ (by norm_num) ht]")
        nodes=Gnodes
    else:
        stmt=f"theorem {thm} (t : ℝ) (ht : t ∈ Icc (-1 : ℝ) 1) :\n    (I - {Gname}).kernel {k} t ≤ ({Lname} - I).kernel {k} t := by"
        lines.append(stmt)
        lines.append(f"  rw [{Gname}, {Lname}, kernel_I_sub_rule _ _ (by norm_num) ht, kernel_rule_sub_I _ _ (by norm_num) ht]")
        nodes=Gnodes+[x for x in Lnodes if x not in Gnodes]
    lines.append("  simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, Matrix.cons_val_zero, Matrix.cons_val_succ]")
    for c in ctx: lines.append(f"  {c}")
    lines.append("  obtain ⟨ht₁, ht₂⟩ := ht")
    ends=[("-1",-1.0,"ht₁")]+[(b,v,f"h{i+1}") for i,(b,v) in enumerate(bps)]+[("1",1.0,"ht₂")]
    r=len(bps)+1
    for j in range(r):
        a,av,ah=ends[j]; b,bv,bh=ends[j+1]
        body=[]
        rw=[]
        for (x,xv) in nodes:
            if xv<=av+1e-12:
                rw.append(f"tpow_of_le (k := {k}) (by norm_num) (by linarith : {x} ≤ t)")
            else:
                assert xv>=bv-1e-12
                rw.append(f"tpow_of_ge (k := {k}) (by linarith : t ≤ {x})")
        hyp_a = ah if j>0 else "ht₁"
        # lower hypothesis: for j>0 the rcases gave h_j : b_j ≤ t (second branch)
        body.append(f"simp only [{', '.join(rw)}]")
        lo = "ht₁" if j==0 else f"h{j}"
        hi = "ht₂" if j==r-1 else f"h{j+1}"
        body.append(f"have := Certificates.{certpre}_{j+1} {certargs} {lo} {hi}")
        body.append("norm_num")
        body.append("linarith")
        if j<r-1:
            lines.append(f"  rcases le_total t ({b}) with h{j+1} | h{j+1}")
            lines.append("  · "+"\n    ".join(body))
        else:
            lines.append("  "+"\n  ".join(body))
    return "\n".join(lines)

kb=[]
ctx2=["have hs := s₃_sq","have hs₁ := s₃_lo","have hs₂ := s₃_hi"]
G2=[("-s₃",-0.5773502691896258),("s₃",0.5773502691896258)]
L3=[("-1",-1.0),("0",0.0),("1",1.0)]
bps2=[("-s₃",-0.5773502691896258),("0",0.0),("s₃",0.5773502691896258)]
kb.append(kernel_proof("kernelG₂_nonneg",2,3,"G₂","L₃",G2,L3,bps2,"n2_EG","s₃ t hs hs₁ hs₂",ctx2,'EG'))
kb.append(kernel_proof("kernel₂_dominance",2,3,"G₂","L₃",G2,L3,bps2,"n2_dom","s₃ t hs hs₁ hs₂",ctx2,'dom'))
ctx3=["have hc := c₅_sq","have hd := d₅_sq","have hc₁ := c₅_lo","have hc₂ := c₅_hi",
      "have hd₁ := d₅_lo","have hd₂ := d₅_hi","have hcd₁ := cd_lo","have hcd₂ := cd_hi"]
cv=math.sqrt(3/5); dv=1/math.sqrt(5)
G3=[("-c₅",-cv),("0",0.0),("c₅",cv)]
L4=[("-1",-1.0),("-d₅",-dv),("d₅",dv),("1",1.0)]
bps3=[("-c₅",-cv),("-d₅",-dv),("0",0.0),("d₅",dv),("c₅",cv)]
args3="c₅ d₅ t hc hd hc₁ hc₂ hd₁ hd₂ hcd₁ hcd₂"
kb.append(kernel_proof("kernelG₃_nonneg",3,5,"G₃","L₄",G3,L4,bps3,"n3_EG",args3,ctx3,'EG'))
kb.append(kernel_proof("kernel₃_dominance",3,5,"G₃","L₄",G3,L4,bps3,"n3_dom",args3,ctx3,'dom'))
hdr2='''/-
Copyright (c) 2026 Tomasz Kania, Szymon Wąsowicz. All rights reserved.
Released under the license described in the repository's LICENSE file.
Authors: Tomasz Kania, Szymon Wąsowicz
-/
module

public import GaussLobattoBounds.Rules

/-!
# Kernel positivity and kernel dominance for `n = 2, 3` (Lemmas 4.4 and 4.5)

**This file is generated by `lean/scripts/gen_certificates.py`; do not edit by hand.**

For `t ∈ [-1,1]` we split according to the position of `t` among the nodes. On each piece the
truncated powers `(x - t)_+^k` at the nodes become either `0` or `(x - t)^k`, and the resulting
polynomial inequality is a Bernstein certificate from `GaussLobattoBounds.KernelCertificates`.
-/

@[expose] public section

open Set

namespace GaussLobatto

open QFun

'''
open('GaussLobattoBounds/KernelBounds.lean','w').write(hdr2+"\n\n".join(kb)+"\n\nend GaussLobatto\n")
print("kernel bounds written")

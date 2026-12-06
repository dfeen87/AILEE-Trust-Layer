# Deliverable A — Phase 1 Mathematical Research Report: 5D Cut-and-Project Geometry & Canonical Zonotope Acceptance Windows

**Research Attribution:** Krüger–Feeney collaborative mathematical research (*Cryptanalysis of Aperiodic Cut-and-Project Window Maps as Candidate One-Way Functions*, May 2026), extended to 5D canonical hypercube governance (`AILEE-Trust-Layer`).  
**Engineering Principle:** Design down. Prove up.  
**Status:** Experimental Phase 1 mathematical foundation (non-authorizing).

---

## 1. Literature Context & Prior-Art Positioning

Cut-and-project schemes and regular model sets originate in Yves Meyer's harmonic analysis of harmonious sets (1972), N. G. de Bruijn's algebraic construction of Penrose tilings from $\mathbb{Z}^5$ (1981), and the general mathematical theory of aperiodic order (Moody 1997; Lagarias 1999; Baake & Grimm, *Aperiodic Order*, Vol. 1, 2013). In a canonical Euclidean cut-and-project scheme $(\mathbb{R}^d, \mathbb{R}^m, \mathcal{L})$:

$$\mathbb{R}^n = E_\parallel^d \oplus E_\perp^m, \qquad n = d + m,$$

a periodic lattice $\mathcal{L} \subset \mathbb{R}^n$ is projected via orthogonal projections $\pi_\parallel : \mathbb{R}^n \to E_\parallel^d$ and $\pi_\perp : \mathbb{R}^n \to E_\perp^m$. Given a compact acceptance window $W \subset E_\perp^m$ with nonempty interior and measure-zero boundary, the **model set** is:

$$\Lambda(W) = \{ \pi_\parallel(z) : z \in \mathcal{L},\ \pi_\perp(z + \gamma) \in W \}.$$

Krüger & Feeney (May 2026) studied window-predicate maps $f(x) = (Ax \bmod q,\ \chi_W(\pi_\perp(x + \gamma)))$ as candidate cryptographic one-way functions and established a **negative cryptographic result**: no incremental resistance against lattice-reduction recovery was demonstrated. Our research **preserves that negative cryptographic conclusion** and does **not** use cut-and-project geometry as a cryptographic primitive. Instead, we investigate whether the geometric structure of $W$ in $E_\perp$ provides measurable operational security governance advantages over conventional thresholds, radial/ellipsoidal boundaries, and statistical/ML anomaly detectors—while explicitly preserving independent cryptographic validation, authorization, and fail-closed containment:

$$E(x,t) = C(x,t) \land Q(x,t) \land I(x,t) \land P(x,t) \land T(x,t) \land A(x,t) \land \neg K(x,t).$$

---

## 2. Five-Dimensional Superspace Construction: $\mathbb{R}^5 = E_\parallel^2 \oplus E_\perp^3$

PR #103 implemented even-dimensional paired $\mathbb{Q}(\sqrt{2})$ decompositions ($n = 2d$, evaluated at $n=4$). Phase 1 extends this foundation to the **five-dimensional** decomposition $\mathbb{R}^5 = E_\parallel^2 \oplus E_\perp^3$ in `ailee/domains/cybersecurity/geometric/zonotope_5d.py`.

### 2.1 Configuration I-A: Canonical de Bruijn 5-Fold Penrose Basis (`DE_BRUIJN_5D`)
Let $\zeta_5 = e^{2\pi i / 5}$. The orthogonal eigenbasis of the 5-cycle permutation in $\mathbb{R}^5$ splits into:

- **Parallel space $E_\parallel^2$** spanned by orthonormal rows $u_0, u_1$:
  $$(u_0)_k = \sqrt{\frac{2}{5}}\cos\!\left(\frac{2\pi k}{5}\right), \qquad (u_1)_k = \sqrt{\frac{2}{5}}\sin\!\left(\frac{2\pi k}{5}\right), \qquad k \in \{0,1,2,3,4\}.$$
- **Perpendicular space $E_\perp^3$** spanned by orthonormal rows $v_0, v_1, v_2$:
  $$(v_0)_k = \sqrt{\frac{2}{5}}\cos\!\left(\frac{4\pi k}{5}\right), \qquad (v_1)_k = \sqrt{\frac{2}{5}}\sin\!\left(\frac{4\pi k}{5}\right), \qquad (v_2)_k = \frac{1}{\sqrt{5}}.$$

where $\cos(2\pi/5) = \frac{\sqrt{5}-1}{4}$, $\cos(4\pi/5) = -\frac{\sqrt{5}+1}{4}$, $\sin(2\pi/5) = \frac{\sqrt{10+2\sqrt{5}}}{4}$, $\sin(4\pi/5) = \frac{\sqrt{10-2\sqrt{5}}}{4}$.

**Lattice properties of `DE_BRUIJN_5D` on $\mathbb{Z}^5$:**
1. **Orthogonality:** $R_{\text{dB}} R_{\text{dB}}^\top = I_5$ identically (verified symbolically in SymPy and numerically to $< 10^{-75}$ under 80-digit `Decimal`).
2. **Perpendicular lattice injectivity:** $\pi_\perp(z) = 0 \implies \sum_{k=0}^4 z_k = 0$ and $\sum_{k=0}^4 z_k \zeta_5^{2k} = 0$. Since the minimal polynomial of $\zeta_5$ is $1+x+x^2+x^3+x^4$, the second condition forces $z_0 = z_1 = z_2 = z_3 = z_4$, which combined with $\sum z_k = 0$ forces $z = 0$. Thus $\ker(\pi_\perp|_{\mathbb{Z}^5}) = \{0\}$.
3. **Parallel lattice kernel & discrete $v_2$-slicing:** On $\mathbb{Z}^5$, $\ker(\pi_\parallel|_{\mathbb{Z}^5}) = \mathbb{Z}\cdot(1,1,1,1,1)$, which maps orthogonally onto $\frac{1}{\sqrt{5}}\mathbb{Z}\,v_2 \subset E_\perp^3$. Consequently, $\pi_\perp(\mathbb{Z}^5)$ is **not dense in $\mathbb{R}^3$**; it lies on the discrete parallel planes $v_2 \cdot y \in \frac{1}{\sqrt{5}}\mathbb{Z}$ and is dense in $\mathbb{R}^2$ on each active plane (producing the classical 5-level Penrose rhomb vertex set $\Lambda(W)$ with zero nonzero translational periods in $E_\parallel^2$).

### 2.2 Configuration I-B: Bi-Injective Totally-Dense Basis (`BI_INJECTIVE_5D`)
To satisfy the stronger Meyer model-set conditions where **both** $\pi_\parallel|_{\mathbb{Z}^5}$ and $\pi_\perp|_{\mathbb{Z}^5}$ are injective and $\pi_\perp(\mathbb{Z}^5)$ is **dense in all of $\mathbb{R}^3$**, we rotate $(u_0, v_2)$ by the exact algebraic $\pi/3$ matrix $\frac{1}{2}\begin{pmatrix} 1 & \sqrt{3} \\ -\sqrt{3} & 1 \end{pmatrix}$:

$$u_0' = \frac{u_0 + \sqrt{3}\,v_2}{2}, \qquad v_2' = \frac{-\sqrt{3}\,u_0 + v_2}{2}, \qquad R_{\text{bi}} = [u_0'; u_1; v_0; v_1; v_2'].$$

**Theorem (Bi-Injectivity and Full $\mathbb{R}^3$ Density):**
1. $R_{\text{bi}} R_{\text{bi}}^\top = I_5$ exactly, because $(u_0', v_2')$ is an orthogonal rotation inside $\text{span}(u_0, v_2) \perp \{u_1, v_0, v_1\}$.
2. **$\ker(\pi_\parallel'|_{\mathbb{Z}^5}) = \{0\}$:** $u_1 \cdot z = 0$ implies $z_1 = z_4$ and $z_2 = z_3$ (since $\sin(2\pi/5)/\sin(4\pi/5) = \varphi \notin \mathbb{Q}$). Substituting into $u_0' \cdot z = 0$ yields a linear combination over $\mathbb{Q}(\sqrt{5}, \sqrt{6})$ whose $\{1, \sqrt{5}, \sqrt{6}\}$ components vanish only at $z_0 = z_1 = z_2 = 0$, hence $z = 0$.
3. **$\ker(\pi_\perp'|_{\mathbb{Z}^5}) = \{0\}$:** $v_1 \cdot z = 0 \implies z_1 = z_4, z_2 = z_3$; $v_0 \cdot z = 0 \implies z_0 = z_1 = z_2$; then $v_2' \cdot z = \frac{\sqrt{5}}{2} z_0 = 0 \implies z = 0$.
4. Because $\pi_\perp'(\mathbb{Z}^5)$ has rank 5 inside $\mathbb{R}^3$ with trivial kernel and irrational ratios across all three coordinates, $\overline{\pi_\perp'(\mathbb{Z}^5)} = \mathbb{R}^3$ and $\Lambda(W) = \{\pi_\parallel'(z) : z \in \mathbb{Z}^5, \pi_\perp'(z) \in W\}$ is a **genuinely aperiodic regular model set** with zero nonzero translational periods.

---

## 3. Acceptance Window Geometry: $W = \pi_\perp\!\left(\left[-\frac{1}{2}, \frac{1}{2}\right]^5\right)$

Let $V \in \mathbb{R}^{3 \times 5}$ be the orthonormal perpendicular projection matrix with columns $v^{(0)}, \dots, v^{(4)} \in \mathbb{R}^3$ ($v^{(k)} = V e_k$). The projected canonical hypercube is the 3D **zonotope** (for `DE_BRUIJN_5D`, the classical rhombic icosahedron):

$$W = \left\{ \sum_{k=0}^4 t_k v^{(k)} : t_k \in \left[-\frac{1}{2}, \frac{1}{2}\right] \right\} \subset E_\perp^3.$$

### 3.1 Exact 10-Normal H-Representation & Minkowski Gauge
Because $W$ is the Minkowski sum of 5 centered line segments in general 3D position ($\text{rank}(V) = 3$), every 2-face of $W$ is spanned by a pair of generator segments $(v^{(i)}, v^{(j)})$ ($0 \le i < j \le 4$). Thus $W$ has **20 facets** ($\binom{5}{2} = 10$ antipodal pairs) with normals $m_{ij} = v^{(i)} \times v^{(j)}$ and support bounds:

$$h_W(m_{ij}) = \max_{t \in [-\frac{1}{2}, \frac{1}{2}]^5} \langle m_{ij}, V t \rangle = \frac{1}{2} \sum_{k=0}^4 |\langle m_{ij}, v^{(k)} \rangle|.$$

Defining the convex, symmetric, positively homogeneous **zonotope Minkowski gauge**:

$$\mu_W(y) = \max_{0 \le i < j \le 4} \frac{|\langle m_{ij}, y \rangle|}{h_W(m_{ij})},$$

exact membership in the scaled canonical window $\alpha W = \pi_\perp([-\frac{\alpha}{2}, \frac{\alpha}{2}]^5)$ is:

$$y \in \alpha W \iff \mu_W(y) \le \alpha, \qquad \text{signed margin} = \alpha - \mu_W(y).$$

Notice that in exact rational arithmetic (`EXACT_RATIONAL_FRACTION`), using unnormalized $m_{ij} = v^{(i)} \times v^{(j)} \in \mathbb{Q}^3$ keeps both numerator $|\langle m_{ij}, y \rangle|$ and denominator $h_W(m_{ij})$ **100% rational without square roots**. Exact equivalence between this 10-normal H-representation and linear programming feasibility $\exists t \in [-1/2, 1/2]^5,\ Vt=y$ was verified across 500 random 3D points (`0` mismatches for both `de_bruijn` and `bi_injective`) and 250 lifted 5D points (`0` mismatches).

---

## 4. Rational Approximation vs. Controlled-Precision Irrational Implementations

Two independent experimental configurations are implemented in `zonotope_5d.py`:

1. **Deterministic Rational Convergent Reference (`RATIONAL_CONVERGENT_5D`, `EXACT_RATIONAL_FRACTION`):**
   Given $R \in SO(5, \mathbb{R})$ ($\det R = +1$, $\min|\lambda(I+R)| > 1.33$), compute its skew-symmetric Cayley generator $A = (I - R)(I + R)^{-1}$, apply continued-fraction rounding $A^{(k)}_{ij} = \text{round}_{\le D}(A_{ij})$ preserving $A^{(k)} = -(A^{(k)})^\top \in \mathbb{Q}^{5\times 5}$, and invert exactly in `fractions.Fraction`:
   $$R_{\text{rat}}^{(k)} = (I - A^{(k)})(I + A^{(k)})^{-1} \in SO(5, \mathbb{Q}).$$

2. **Controlled-Precision Irrational Experimental Implementation (`CONTROLLED_DECIMAL_80`):**
   Evaluates `DE_BRUIJN_5D` and `BI_INJECTIVE_5D` at 80 decimal digits of precision (`decimal.localcontext(prec=80)`), giving orthogonality residual $\|R R^\top - I_5\|_\infty < 10^{-75}$, contrasted against an `IEEE754_FLOAT64` implementation to quantify floating-point boundary sensitivity.

### 4.1 What Is Preserved vs. Lost Under Rational Approximation
| Mathematical Property | Irrational (`BI_INJECTIVE_5D`, `prec=80`) | Rational Cayley Convergent ($SO(5,\mathbb{Q})$) |
| --- | --- | --- |
| Exact orthogonality $RR^\top = I_5$ | Preserved to $< 10^{-75}$ | **Exact (`0` residual in $\mathbb{Q}$)** |
| Energy conservation $\|x\|_2^2 = \|u\|_2^2 + \|y\|_2^2$ | Preserved to $< 10^{-70}$ | **Exact in $\mathbb{Q}$** |
| 20-facet convex zonotope geometry | Exact | Preserved (entry error $O(1/D)$) |
| $\ker(\pi_\perp|_{\mathbb{Z}^5}) = \{0\}$ | **Preserved** | **LOST** ($\text{rank}(\ker \pi_\perp|_{\mathbb{Z}^5}) = 2$) |
| $\ker(\pi_\parallel|_{\mathbb{Z}^5}) = \{0\}$ | **Preserved** | **LOST** ($\text{rank}(\ker \pi_\parallel|_{\mathbb{Z}^5}) = 3$) |
| Density of $\pi_\perp(\mathbb{Z}^5)$ in $\mathbb{R}^3$ | **Preserved** | **LOST** (discrete 3D sublattice) |
| Aperiodicity of ideal model set $\Lambda(W)$ | **Preserved** | **LOST** (periodic translations exist) |

**Crucial distinction:** A rational Cayley convergent $R_{\text{rat}}^{(k)}$ with $D=4096$ matches $R_{\text{bi}}$ entrywise within $1.41 \times 10^{-6}$ (and $1.80 \times 10^{-7}$ for `de_bruijn`), so on finite bounded operational data at nominal acceptance scales $\alpha \sim 0.7$–$1.5$, rational and irrational projections yield nearly identical classification regions—**yet only the irrational basis yields an ideal aperiodic model set**. A finite rational approximation must never be described as genuinely aperiodic.

---

## 5. Boundary Conditioning, Null-Space Blind Spots, and Numerical Sensitivity

1. **Continuous Null-Space Blind Spot:** Because $\pi_\perp : \mathbb{R}^5 \to \mathbb{R}^3$ has continuous rank $3$ and nullity $2$, any deviation $\Delta x \in E_\parallel^2$ satisfies $\pi_\perp(x + \Delta x) = \pi_\perp(x)$ identically, leaving $\mu_W(\pi_\perp(x))$ invariant. Therefore, **perpendicular-only zonotope membership cannot detect parallel-space attacks or adaptive adversaries that route payloads into $E_\parallel^2$**.
2. **Conditioning & Sensitivity Bound:** By Cauchy–Schwarz on each unit facet normal $n_{ij}$ ($\|n_{ij}\|_2 = 1$) and orthonormal projection $\|V\|_2 = 1$, a floating-point perturbation $\delta x$ or basis error $\delta V$ perturbs $\langle n_{ij}, V x \rangle$ by at most $\|\delta x\|_2 + \|\delta V\|_2 \|x\|_2$, so $\mu_W$ has Lipschitz constant $\le \max_{i<j} h_W(n_{ij})^{-1}$ with respect to perpendicular displacement. Under `IEEE754_FLOAT64` ($\epsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$), boundary decisions at $|\alpha - \mu_W| \le 10^{-15}$ are unstable, whereas `CONTROLLED_DECIMAL_80` resolves boundary margins cleanly down to $10^{-40}$ and beyond.
3. **Relationship to Conventional Security Methods:** The zonotope gauge $\mu_W(\pi_\perp(x))$ is a symmetric **20-facet polyhedral $L_\infty$-like norm in the 3D perpendicular subspace**, bounded between an inscribed sphere and a circumscribed sphere in $E_\perp^3$. It differs from isotropic spheres (infinite rotational symmetry) and axis-aligned boxes (6 facets aligned to arbitrary coordinate axes) by inheriting the **5-fold / projected hypercube symmetry of the 5D operational state space**. Whether that specific polyhedral shape outperforms spheres, Mahalanobis ellipsoids, Isolation Forests, or One-Class SVMs on realistic operational distributions is an **empirical question**, answered in Deliverable B.

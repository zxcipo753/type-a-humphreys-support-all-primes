#!/usr/bin/env python3
"""Tilting support in type A at every prime.

Exact finite comparisons for the paper by Qian Peng and Peiwei Wu.
Run with Python 3.8 or later, standard library only, assertions enabled.
The program reads no files and requires no network access.
"""

from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb, factorial, prod

cache = lru_cache(None)
tot = Counter()
PRIMES = (2, 3, 5)
if not __debug__:
    raise RuntimeError("Run without -O. Assertions are part of this certificate.")


@cache
def parts(n, bound):
    if not n:
        return ((),)
    return tuple((i,) + tail for i in range(min(n, bound), 0, -1) for tail in parts(n - i, i))


def tr(pi):
    return tuple(sum(x >= j for x in pi) for j in range(1, max(pi, default=0) + 1))


def le(pi, mu):
    return all(sum(pi[:i]) <= sum(mu[:i]) for i in range(1, len(pi) + 1))


def inversions(seq):
    return sum(x > y for x, y in combinations(seq, 2))


def parity(seq):
    return -1 if inversions(seq) % 2 else 1


def cleaned(d):
    return Counter({k: v for k, v in d.items() if v})


def add(d, src, c=1):
    for i, a in src.items():
        d[i] += c * a


def coords(lam):
    n = len(lam)
    return tuple(b + n - 1 - i for i, b in enumerate(lam))


def unshift(b):
    return tuple(v + i + 1 - len(b) for i, v in enumerate(b))


# Two independent implementations of the partition.  One colours chains.
# The other maximizes coverage by intervals of width strictly less than p.
@cache
def cell(b, p):
    n = len(b)
    assert all(b[i] > b[i + 1] for i in range(n - 1))
    reach = [next((j for j in range(i + 1, n) if b[i] - b[j] >= p), n) for i in range(n)]
    prev = [0] * (n + 1)
    rows = []
    while prev[0] < n:
        cur = [0] * (n + 1)
        for i in reversed(range(n)):
            cur[i] = max(cur[i + 1], reach[i] - i + prev[reach[i]])
        rows.append(cur[0] - prev[0])
        prev = cur
    assert rows == sorted(rows, reverse=True) and rows[0] <= p
    return tuple(rows)


def chain_check(b, p):
    n = len(b)
    best = [0] * (n + 1)

    def visit(i, ends, sizes):
        if i == n:
            t = 0
            for k, c in enumerate(sorted(sizes, reverse=True), 1):
                t += c
                best[k] = max(best[k], t)
            return
        for j, a in enumerate(ends):
            if a - b[i] >= p:
                visit(
                    i + 1,
                    ends[:j] + [b[i]] + ends[j + 1 :],
                    sizes[:j] + [sizes[j] + 1] + sizes[j + 1 :],
                )
        visit(i + 1, ends + [b[i]], sizes + [1])

    visit(0, [], [])
    assert tuple(best[i + 1] - best[i] for i in range(n) if best[i + 1] > best[i]) == tr(cell(b, p))
    # Check the prefix construction, including all non-maximal sets.
    for mask in range(1, 1 << n):
        u = [i for i in range(n) if mask >> i & 1]
        r = len(u)
        unit = (r + 1) * (n + 1)
        f, a = [], 0
        for i in range(n):
            if mask >> i & 1:
                a += 1
                f.append(a * unit)
            else:
                f.append(a * unit + (r - a) * (n + 1) + i + 1)
        assert all(i < j for i, j in zip(f, f[1:]))
        for k in range(1, r):
            if any(b[u[t]] - b[u[t + k]] < p for t in range(r - k)):
                continue
            assert len({f[i] % (k * unit) for i in u}) == k
            assert all(
                (f[j] - f[i]) // (unit * k) <= (b[i] - b[j]) // p
                for i, j in combinations(range(n), 2)
            )
            tot["prefix"] += 1
    tot["chain"] += 1


# Sparse elimination over F_p, retaining the indices of independent columns.
def independent(vecs, p):
    piv = {}
    for i, v in enumerate(vecs):
        a = {j: x % p for j, x in v.items() if x % p}
        while a:
            j = min(a)
            if j not in piv:
                c = pow(a[j], -1, p)
                piv[j] = {k: x * c % p for k, x in a.items()}
                yield i
                break
            c = a[j]
            for k, x in piv[j].items():
                y = (a.get(k, 0) - c * x) % p
                if y:
                    a[k] = y
                else:
                    a.pop(k, None)


def rank(vecs, p):
    return sum(1 for _ in independent(vecs, p))


def kernel(vecs, p):
    piv, out = {}, []
    for i, v in enumerate(vecs):
        a = Counter(v)
        u = Counter({i: 1})
        while True:
            a = Counter({j: x % p for j, x in a.items() if x % p})
            if not a:
                out.append({j: x % p for j, x in u.items() if x % p})
                break
            j = min(a)
            if j not in piv:
                piv[j] = a, u
                break
            b, w = piv[j]
            c = -a[j] * pow(b[j], -1, p) % p
            add(a, b, c)
            add(u, w, c)
    return out


def gram(vs):
    def dot(a, b):
        if len(a) > len(b):
            a, b = b, a
        return sum(v * b.get(i, 0) for i, v in a.items())

    return [[dot(a, b) for b in vs] for a in vs]


def det(m):
    # Bareiss on a positive definite Gram matrix.
    if not m:
        return 1
    a = [r[:] for r in m]
    d = 1
    for k in range(len(a) - 1):
        h = a[k][k]
        assert h > 0
        for i in range(k + 1, len(a)):
            for j in range(k + 1, len(a)):
                v = a[i][j] * h - a[i][k] * a[k][j]
                assert v % d == 0
                a[i][j] = v // d
        d = h
    return a[-1][-1]


def val(i, p):
    assert i > 0
    r = 0
    while i % p == 0:
        i //= p
        r += 1
    return r


@cache
def weyl(lam):
    # GL branching, all monomials, including central degree.
    if len(lam) == 1:
        return Counter({lam: 1})
    c = Counter()
    for mu in product(*(range(b, a + 1) for a, b in zip(lam, lam[1:]))):
        d = sum(lam) - sum(mu)
        for beta, v in weyl(mu).items():
            c[beta + (d,)] += v
    b = coords(lam)
    assert sum(c.values()) == prod(F(b[i] - b[j], j - i) for i, j in combinations(range(len(b)), 2))
    return c


def jantzen(lam, p):
    b = coords(lam)
    c = Counter()
    for i, j in combinations(range(len(lam)), 2):
        for m in range(p, b[i] - b[j], p):
            y = list(b)
            y[i], y[j] = b[j] + m, b[i] - m
            if len(set(y)) < len(y):
                continue
            a = unshift(sorted(y, reverse=True))
            add(c, weyl(a), val(m, p) * parity([-z for z in y]))
    return cleaned(c)


@cache
def ext(n, d):
    return tuple(sum(1 << j for j in t) for t in combinations(range(n), d))


def wt(v, n):
    return tuple(sum((w >> i) & 1 for w in v) for i in range(n))


@cache
def divided(u, i, j, d):
    # Simple root divided power E_ij^(d) on a tensor of wedges.
    assert abs(i - j) == 1
    places = [k for k, h in enumerate(u) if h >> j & 1 and not (h >> i & 1)]
    toggle = (1 << i) + (1 << j)
    return tuple(
        tuple(h ^ toggle if k in subset else h for k, h in enumerate(u))
        for subset in combinations(places, d)
    )


def summands(lam, p):
    n = len(lam)
    blocks = defaultdict(list)
    for v in product(*(ext(n, a) for a in tr(lam))):
        beta = wt(v, n)
        if all(i >= j for i, j in zip(beta, beta[1:])):
            blocks[beta].append(v)
    out = Counter()
    for beta, vecs in blocks.items():
        raised = [
            {
                (i, d, z): 1
                for i in range(n - 1)
                for d in range(1, lam[0] + 1)
                for z in divided(v, i, i + 1, d)
            }
            for v in vecs
        ]
        highest = kernel(raised, p)
        mat = gram(highest)
        r = rank([dict(enumerate(row)) for row in mat], p)
        if r:
            out[beta] = r
        tot["pairing"] += 1
    assert out[lam] == 1
    return out


def gram_check(lam, p):
    n = len(lam)
    highest = tuple((1 << i) - 1 for i in tr(lam))
    spaces = defaultdict(list)
    spaces[lam].append({highest: 1})
    rhs = jantzen(lam, p)
    assert set(rhs) <= set(weyl(lam))
    for beta, m in sorted(weyl(lam).items(), reverse=True):
        vs = spaces.pop(beta)
        basis = [vs[i] for i in independent(vs, p)]
        assert len(basis) == m
        if tuple(sorted(beta, reverse=True)) == beta:
            lhs = val(det(gram(basis)), p)
            assert lhs == rhs[beta], (lam, p, beta, lhs, rhs[beta])
            tot["Jantzen_nonzero"] += int(lhs > 0)
            tot["Jantzen"] += 1
        for i in range(n - 1):
            for d in range(1, min(lam[0] - beta[i + 1], beta[i]) + 1):
                y = list(beta)
                y[i] -= d
                y[i + 1] += d
                for v in basis:
                    t = Counter()
                    for u, c in v.items():
                        for z in divided(u, i + 1, i, d):
                            t[z] += c
                    if any(x % p for x in t.values()):
                        spaces[tuple(y)].append(cleaned(t))
    assert not spaces


def jordan(matrix, p):
    # Columns are sparse, all arithmetic is in the prime field.
    a = [{i: 1} for i in range(len(matrix))]
    ranks = [len(a)]
    for _ in range(p):
        b = []
        for col in a:
            v = Counter()
            for k, r in col.items():
                add(v, matrix[k], r)
            b.append({i: r % p for i, r in v.items() if r % p})
        a = b
        ranks.append(rank(a, p))
    assert ranks[-1] == 0
    ranks.append(0)
    return cleaned({d: ranks[d - 1] - 2 * ranks[d] + ranks[d + 1] for d in range(1, p + 1)})


@cache
def jordan_ext(pi, a, p):
    n = sum(pi)
    basis = ext(n, a)
    ix = {h: i for i, h in enumerate(basis)}
    cuts = {sum(pi[:i]) for i in range(len(pi))}
    return jordan(
        [
            {
                ix[h ^ (3 << (j - 1))]: 1
                for j in range(1, n)
                if j not in cuts and h >> (j - 1) & 3 == 2
            }
            for h in basis
        ],
        p,
    )


@cache
def jordan_pair(a, b, p):
    return jordan(
        [
            {i * b + j - h: 1 for h, ok in ((b, i > 0), (1, j > 0)) if ok}
            for i in range(a)
            for j in range(b)
        ],
        p,
    )


def jordan_product(cols, pi, p):
    c = {1: 1}
    for col in cols:
        nxt = Counter()
        for a, i in c.items():
            for b, j in jordan_ext(pi, col, p).items():
                add(nxt, jordan_pair(a, b, p), i * j)
        c = nxt
    return c


# Numerator Fourier coefficients, using arbitrary exponents (also negative).
@cache
def arrangements(n):
    return [(s, parity(s)) for s in permutations(range(n))]


@cache
def transform(b, p, pi):
    n = len(b)
    blocks = [j for j, a in enumerate(pi) for _ in range(a)]
    d = Counter()
    shifts = [x // p for x in b]
    for s, c in arrangements(n):
        h = [0] * len(pi)
        for i, j in enumerate(s):
            h[blocks[i]] += shifts[j]
        d[tuple(b[j] % p for j in s), tuple(h)] += c
    return cleaned(d)


def signal(expansion, p, pi):
    d = Counter()
    for lam, a in expansion.items():
        add(d, transform(coords(lam), p, pi), a)
    return cleaned(d)


# Independent character test at the principal SL_2 torus in every block.
def sine_value(ch, p, pi):
    powers = tuple(d - 1 - 2 * j for d in pi for j in range(d))
    poly = [0] * (2 * p)
    for beta, a in ch.items():
        poly[sum(i * j for i, j in zip(beta, powers)) % (2 * p)] += a
    z = [poly[i] - poly[i + p] for i in range(p)]
    if p == 2:
        return any(z)
    return any(z[i] != (-z[0] if i % 2 else z[0]) for i in range(1, p))


def check_example(c):
    # For each of the four products (Y^b - Y^a)(Z^d - Z^c) in the
    # table, use slot residue word 01201. The common sign is minus one.
    rows = [
        ((3, 2, 1, 0, 0), 280, -1, (0, 1), (0, 2)),
        ((2, 2, 2, 0, 0), 50, 1, (0, 2), (0, 1)),
        ((3, 1, 1, 1, 0), 70, 1, (0, 1), (1, 2)),
        ((2, 1, 1, 1, 1), 5, -1, (1, 2), (0, 1)),
    ]
    for lam, dim, sgn, ys, zs in rows:
        assert c[lam] == 1 and sum(weyl(lam).values()) == dim
        terms = transform(coords(lam), 3, (3, 1, 1))
        seen = {(h[1], h[2]): m for (w, h), m in terms.items() if w == (0, 1, 2, 0, 1)}
        expected = {
            (i, j): (-sgn if (a + b) % 2 else sgn)
            for a, i in enumerate(ys) for b, j in enumerate(zs)
        }
        assert seen == expected
    w, b, J = to_base((7, 5, 3, 1, 0), 3)
    assert (word(w), b, J) == ((0, 4, 1, 2, 3, 2, 0, 1), (4, 4, 3, 3, 2), (1, 3))


def direct(n, p, width):
    tilts, jtypes = {}, {}
    pis = parts(n, p)
    for degree in range(n * width + 1):
        for pi0 in reversed(parts(degree, width)):
            if len(pi0) > n:
                continue
            lam = pi0 + (0,) * (n - len(pi0))
            cols = tr(lam)
            if lam[-1]:
                nu = tuple(v - lam[-1] for v in lam)
                tilts[lam] = Counter(
                    {tuple(v + lam[-1] for v in a): b for a, b in tilts[nu].items()}
                )
                for pi in pis:
                    jtypes[lam, pi] = jtypes[nu, pi]
                continue
            mult = summands(lam, p)
            gram_check(lam, p)
            # Pieri computes the Weyl expansion of the entire tensor product.
            c = Counter({(0,) * n: 1})
            for a in cols:
                nxt = Counter()
                for beta, r in c.items():
                    for v in ext(n, a):
                        mu = tuple(t + (v >> i & 1) for i, t in enumerate(beta))
                        if all(i >= j for i, j in zip(mu, mu[1:])):
                            nxt[mu] += r
                c = nxt
            for y, m in mult.items():
                if y != lam:
                    add(c, tilts[y], -m)
            c = cleaned(c)
            assert min(c.values()) > 0 and c[lam] == 1
            tilts[lam] = c
            ch = Counter()
            for y, m in c.items():
                add(ch, weyl(y), m)
                assert sorted(x % p for x in coords(y)) == sorted(x % p for x in coords(lam))
            shape = cell(coords(lam), p)
            if (p, lam) == (3, (3, 2, 1, 0, 0)):
                assert c == Counter(
                    [(3, 2, 1, 0, 0), (2, 2, 2, 0, 0), (3, 1, 1, 1, 0), (2, 1, 1, 1, 1)]
                )
                assert sum(ch.values()) == 405 and shape == (2, 2, 1)
                assert len(signal({lam: 1}, p, (3, 2))) == 48
                assert len(signal(c, p, shape)) == 160
                check_example(c)
                example_blocks = {
                    (3, 2): {3: 135},
                    (3, 1, 1): {3: 135},
                    (2, 2, 1): {3: 111, 2: 24, 1: 24},
                    (2, 1, 1, 1): {3: 63, 2: 72, 1: 72},
                    (1, 1, 1, 1, 1): {1: 405},
                }
            for pi in pis:
                jt = jordan_product(cols, pi, p)
                for y, m in mult.items():
                    if y != lam:
                        add(jt, jtypes[y, pi], -m)
                jt = cleaned(jt)
                assert min(jt.values()) > 0 and sum(d * r for d, r in jt.items()) == sum(
                    ch.values()
                )
                jtypes[lam, pi] = jt
                nonfree = any(d < p for d in jt)
                sig = signal(c, p, pi)
                assert nonfree == bool(sig) == sine_value(ch, p, pi) == le(pi, shape), (
                    n,
                    p,
                    lam,
                    pi,
                    jt,
                    shape,
                )
                # Transport with the residue labels unchanged and the level changed.
                q = 11
                transported = {
                    unshift(tuple(x % p + q * (x // p) for x in coords(y))): m for y, m in c.items()
                }
                assert sig == signal(transported, q, pi)
                if (p, lam) == (3, (3, 2, 1, 0, 0)):
                    assert dict(jt) == example_blocks[pi]
                    print("  worked example", pi, "Jordan blocks", sorted(jt.items()))
                tot["Jordan"] += 1
            tot["tilting"] += 1
    return tilts


# Affine symmetric group. w is encoded by w(n-1,...,0) at period n.
def one(n):
    return tuple(reversed(range(n)))


@cache
def length(x):
    return sum(abs((a - b) // len(x)) for a, b in combinations(x, 2))


@cache
def right(x, s):
    n = len(x)
    r = (n - 1 - s) % n
    return tuple(b + int(b % n == r) - int(b % n == (r + 1) % n) for b in x)


@cache
def act(x, b, p):
    n = len(x)
    return tuple(b[n - 1 - v % n] + p * (v // n) for v in x)


@cache
def root(x, s):
    n = len(x)
    y = [0] * n
    for j, b in enumerate(x):
        y[n - 1 - b % n] = n - 1 - j - n * (b // n)
    return y[s - 1] - y[s] + (n if s == 0 else 0)


@cache
def word(x):
    if not length(x):
        assert x == one(len(x))
        return ()
    s = next(s for s in range(len(x)) if root(x, s) < 0)
    y = right(x, s)
    assert length(y) + 1 == length(x)
    return word(y) + (s,)


@cache
def omega(x):
    # Heights of fundamental weight differences omega_i - x omega_i.
    w = word(x)
    if not w:
        return (0,) * len(x)
    s = w[-1]
    y = right(x, s)
    a = list(omega(y))
    a[s] += root(y, s)
    return tuple(a)


@cache
def ecell(x):
    if length(x) == 0:
        return 1
    s = word(x)[-1]
    return -root(x, s) * ecell(right(x, s))


def ball(n, L):
    start = one(n)
    seen = {start}
    layer = {start}
    for _ in range(L):
        layer = {right(x, s) for x in layer for s in range(n)} - seen
        seen.update(layer)
    return seen


def inverse(mat):
    # Closed before open in each fibre makes the evaluation matrix triangular.
    n = len(mat)
    inv = []
    for i, row in enumerate(mat):
        assert row[i] and not any(row[i + 1 :])
        a = [F(0)] * n
        a[i] = F(1)
        for j in range(i):
            if row[j]:
                for k, t in enumerate(inv[j]):
                    if t:
                        a[k] -= row[j] * t
        inv.append([x / row[i] if x else x for x in a])
    return inv


def form_rank(m, p):
    if p:
        return rank([dict(enumerate(row)) for row in m], p)
    a = [list(map(F, r)) for r in m]
    h = 0
    for j in range(len(m[0])):
        k = next((i for i in range(h, len(a)) if a[i][j]), None)
        if k is not None:
            a[h], a[k] = a[k], a[h]
            for i in range(h + 1, len(a)):
                if a[i][j]:
                    c = a[i][j] / a[h][j]
                    a[i] = [x - c * y for x, y in zip(a[i], a[h])]
            h += 1
    return h


def bs_forms(n, letters, primes):
    # Integral stalk bases indexed by last-step closed and open fibres.
    # At a fixed gallery, evaluate their restrictions at simple-root heights 1.
    start = one(n)
    fibres = {start: [((), 1)]}
    lifts = {start: [()]}
    hecke = Counter({(start, 0): 1})
    for step, s in enumerate(letters):
        f = defaultdict(list)
        for x, v in fibres.items():
            for y in (x, right(x, s)):
                f[y].extend((path + (y,), -e * root(y, s)) for path, e in v)
        new = {}
        for x in f:
            u, v = sorted((x, right(x, s)), key=length)
            assert length(v) == length(u) + 1
            new[x] = lifts.get(u, []) + [
                a + ((step - 1, s, omega(u)[s]),) for a in lifts.get(v, [])
            ]
        lifts, fibres = new, f
        nxt = Counter()
        for (x, k), c in hecke.items():
            y = right(x, s)
            nxt[y, k] += c
            nxt[x, k + length(y) - length(x)] += c
        hecke = nxt
    dec = {p: Counter() for p in primes}
    geometric = Counter()
    for x, ev in fibres.items():
        d = len(letters) - length(x)
        bases = lifts[x]
        deg = [len(b) for b in bases]
        assert len(ev) == len(deg)
        for a in deg:
            geometric[x, d - 2 * a] += 1
        pairs = [(a, d - a) for a in set(deg) if a <= d - a and d - a in deg]
        if not pairs:
            continue
        ev.sort(key=lambda pair: tuple(length(v) for v in reversed(pair[0])))
        loc = [[prod(omega(path[i])[s] - c for i, s, c in b) for b in bases] for path, e in ev]
        inv = inverse(loc)
        eu = [F(e, ecell(x)) for path, e in ev]
        bydeg = defaultdict(list)
        for a, row in zip(deg, inv):
            bydeg[a].append(row)
        for a, b in pairs:
            mat = [
                [sum(c * f * h for c, f, h in zip(v, w, eu) if c and f) for w in bydeg[b]]
                for v in bydeg[a]
            ]
            assert all(t.denominator == 1 for row in mat for t in row)
            mat = [[int(t) for t in row] for row in mat]
            ranks = {p: form_rank(mat, p) for p in primes}
            for p, r in ranks.items():
                assert r <= ranks[0]
                if r < ranks[0]:
                    tot["BS_drop_p" + str(p)] += 1
                if r:
                    dec[p][x, d - 2 * a] += r
                    if a != b:
                        dec[p][x, d - 2 * b] += r
            tot["forms"] += 1
            tot["form_entries"] += len(mat) * len(mat[0])
    assert geometric == hecke
    return hecke, dec


def specialise(c):
    out = Counter()
    for (x, d), r in c.items():
        out[x] += r
    return cleaned(out)


def anti(c):
    a = Counter()
    for v, i in c.items():
        a[tuple(sorted(v, reverse=True))] += parity([-x for x in v]) * i
    return cleaned(a)


def subset_order(x):
    return (length(x), x)


def to_base(b, p):
    # Reflect to the closed bottom alcove, then take the longest right lift.
    a = list(b)
    n = len(b)
    w = one(n)
    while a[0] - a[-1] > p or a != sorted(a, reverse=True):
        if a[0] - a[-1] > p:
            s = 0
            a[0], a[-1] = a[-1] + p, a[0] - p
        else:
            s = next(i for i in range(1, n) if a[i - 1] < a[i])
            a[s - 1], a[s] = a[s], a[s - 1]
        w = right(w, s)
    J = tuple(i for i in range(n) if a[i - 1] - a[i] + (p if i == 0 else 0) == 0)
    while any(root(w, s) > 0 for s in J):
        w = right(w, next(s for s in J if root(w, s) > 0))
    assert act(w, tuple(a), p) == b
    assert length(w) == sum((x - y) // p for x, y in combinations(b, 2))
    return w, tuple(a), J


def compute_basis(n, L, primes, targets):
    ws = ball(n, L)
    allp = (0,) + primes
    bas = {p: {} for p in allp}

    def ensure(w):
        if w in bas[0]:
            return
        bs, dec = bs_forms(n, word(w), allp)
        for p in allp:
            for x, d in dec[p]:
                if x != w:
                    ensure(x)
        for p in allp:
            assert dec[p][w, 0] == 1
            a = bs.copy()
            for (x, d), r in dec[p].items():
                if x == w:
                    continue
                for (u, k), c in bas[p][x].items():
                    a[u, d + k] -= r * c
            a = cleaned(a)
            assert a[w, 0] == 1 and min(a.values()) > 0
            if not p:
                assert all(d > 0 or (x == w and d == 0) for x, d in a)
            bas[p][w] = a
            full = specialise(a)
            desc = [s for s in range(n) if root(w, s) < 0]
            for s in desc:
                assert all(full[right(x, s)] == r for x, r in full.items())
            if p:
                remainder = a.copy()
                while remainder:
                    y = max((x for x, d in remainder), key=subset_order)
                    if y != w:
                        ensure(y)
                    shifts = [(d, c) for (x, d), c in remainder.items() if x == y]
                    assert all(root(y, s) < 0 for s in desc)
                    if tuple(sorted(w, reverse=True)) == w and tuple(sorted(y, reverse=True)) == y:
                        assert le(cell(y, n), cell(w, n))
                        tot["KL_cell"] += 1
                    for d, c in shifts:
                        assert c > 0
                        for (x, k), r in bas[0][y].items():
                            remainder[x, k + d] -= c * r
                    remainder = cleaned(remainder)
                tot["p_basis"] += 1
                tot["p_different"] += int(a != bas[0][w])
        tot["BS_words"] += 1

    for w in sorted(ws | targets, key=subset_order):
        ensure(w)
    print("  ball size", len(ws), "with extra targets and dependencies", len(bas[0]), flush=True)
    return len(ws), {p: {w: specialise(a) for w, a in vals.items()} for p, vals in bas.items()}


@cache
def label_data(x):
    n = len(x)
    s = tuple(n - 1 - b % n for b in x)  # output to input
    levels = [0] * n
    for j, i in enumerate(s):
        levels[i] = x[j] // n
    return parity(s), tuple(levels)


@cache
def words_with_content(pi):
    # Ordered block assignments in input order.
    if not sum(pi):
        return ((),)
    return tuple(
        (i,) + z
        for i, x in enumerate(pi)
        if x
        for z in words_with_content(pi[:i] + (x - 1,) + pi[i + 1 :])
    )


def universal(c, pi):
    # Aggregate equal level vectors once, retaining signs.
    coeff = Counter()
    for x, m in c.items():
        sign, levels = label_data(x)
        coeff[levels] += sign * m
    out = {}
    coeff = cleaned(coeff)
    for g in words_with_content(pi):
        r = Counter()
        for levels, a in coeff.items():
            h = [0] * len(pi)
            for j, v in zip(g, levels):
                h[j] += v
            r[tuple(h)] += a
        if cleaned(r):
            out[g] = cleaned(r)
    return out


class IncompleteOrbit(AssertionError):
    """A nonzero Fourier coefficient is missing stabilizer contributions."""


def fourier_counts(r, pi, b, p, expansion):
    """Check each signed coefficient and the size of its stabilizer orbit."""
    order = prod(factorial(m) for m in Counter(v % p for v in b).values())
    counts = Counter()
    blocks = [j for j, d in enumerate(pi) for _ in range(d)]
    d = {}
    for seq, sgn in arrangements(len(b)):
        g = [0] * len(b)
        shift = [0] * len(pi)
        for j, i in enumerate(seq):
            g[i] = blocks[j]
            shift[blocks[j]] += b[i] // p
        key = tuple(b[i] % p for i in seq)
        for power, v in r.get(tuple(g), {}).items():
            index = key, tuple(u + t for u, t in zip(power, shift))
            signed = sgn * v
            assert signed and (index not in d or d[index] == signed)
            d[index] = signed
            counts[index] += 1
    # Compare the support as well as the values. A missing orbit fails here,
    # even if all contributions to that orbit were removed together.
    assert d == dict(signal(expansion, p, pi))
    assert bool(r) == bool(d)
    for index, size in counts.items():
        if size != order:
            raise IncompleteOrbit(b, pi, index, size, order)
    return order, len(d), sum(counts.values())


def check_fourier(r, pi, b, p, expansion):
    order, keys, contributions = fourier_counts(r, pi, b, p, expansion)
    tot["Fourier_keys"] += keys
    tot["Fourier_contributions"] += contributions
    tot["Fourier_nontrivial"] += int(order > 1)
    tot["Fourier_order_divisible"] += int(order % p == 0)
    tot["singular_Fourier"] += 1


def test_missing_assignment():
    # In rank one the affine wall fixes (2,0) at level two. The two
    # assignments give the same normalized term, and both are required.
    b, pi, p = (2, 0), (1, 1), 2
    identity = one(2)
    r = universal({identity: 1, right(identity, 0): 1}, pi)
    expansion = {(1, 0): 1}
    assert fourier_counts(r, pi, b, p, expansion) == (2, 2, 4)
    del r[(1, 0)]
    try:
        fourier_counts(r, pi, b, p, expansion)
    except IncompleteOrbit as error:
        assert error.args[-2:] == (1, 2)
    else:
        raise AssertionError("missing assignment accepted")


def normalised(expansion, twist):
    return Counter({tuple(v - twist for v in beta): m for beta, m in expansion.items()})


def right_products(w, p, bas, rr):
    # Check right covariance as an equality of Laurent coefficients and the
    # antispherical right multiplication graph independently at v=1.
    n = len(w)
    for s in range(n):
        r = right(one(n), s)
        sign, levels = label_data(r)
        assert sign == -1
        inv = [n - 1 - x % n for x in r]
        rotated = {right(y, s): m for y, m in bas[p][w].items()}
        for pi, old in rr.items():
            new = universal(rotated, pi)
            assert len(new) == len(old)
            for g, d in new.items():
                h = tuple(g[j] for j in inv)
                shift = [0] * len(pi)
                for j, t in zip(g, levels):
                    shift[j] += t
                assert d == {
                    tuple(b + t for b, t in zip(power, shift)): -m for power, m in old[h].items()
                }
            tot["right_ideal"] += 1
        a = anti(rotated)
        add(a, anti(bas[p][w]))
        a = cleaned(a)
        while a:
            y = max(a, key=subset_order)
            assert a[y] > 0 and le(cell(y, n), cell(w, n))
            add(a, anti(bas[p][y]), -a[y])
            a = cleaned(a)
            tot["right_edges"] += 1


def comparison(n, p, width, L, bas, t):
    dom = [w for w in bas[p] if w == tuple(sorted(w, reverse=True)) and length(w) <= L]
    got = set()
    for w in dom:
        a = anti(bas[p][w])
        assert a[w] == 1 and min(a.values()) > 0
        shape = cell(w, n)
        rr = {}
        for pi in parts(n, n):
            r = universal(bas[p][w], pi)
            assert bool(r) == le(pi, shape)
            rr[pi] = r
            tot["universal"] += 1
        if length(w) < L:
            right_products(w, p, bas, rr)
        for head in parts_with_zero(n - 1, p):
            b = head + (0,)
            J = tuple(i for i in range(n) if b[i - 1] - b[i] + (p if i == 0 else 0) == 0)
            if any(root(w, s) > 0 for s in J):
                continue
            beta = act(w, b, p)
            assert all(i > j for i, j in zip(beta, beta[1:]))
            assert cell(beta, p) == shape
            lam = unshift(beta)
            expansion = Counter()
            for y, m in a.items():
                if all(root(y, s) < 0 for s in J):
                    v = unshift(act(y, b, p))
                    assert v not in expansion and all(i >= j for i, j in zip(v, v[1:]))
                    expansion[v] = m
            assert expansion[lam] == 1
            for pi in parts(n, p):
                check_fourier(rr[pi], pi, b, p, expansion)
            fixed = tuple(v - lam[-1] for v in lam)
            if fixed[0] <= width:
                assert t[fixed] == normalised(expansion, lam[-1]), (
                    p,
                    w,
                    b,
                    fixed,
                    t[fixed],
                    expansion,
                )
                got.add(fixed)
                if J:
                    tot["RW_singular"] += 1
                if anti(bas[p][w]) != anti(bas[0][w]):
                    tot["RW_anti_changed"] += 1
                tot["RW"] += 1
            tot["facets"] += 1
    want = {
        x for x in t if x[-1] == 0 and sum((a - b) // p for a, b in combinations(coords(x), 2)) <= L
    }
    assert got == want, (n, p, got - want, want - got)
    inside = len(got)
    for lam, exp in t.items():
        if lam[-1] or lam in got:
            continue
        w, b, J = to_base(coords(lam), p)
        if length(w) > 13:
            continue
        assert length(w) > L
        a = anti(bas[p][w])
        d = Counter(
            {unshift(act(y, b, p)): m for y, m in a.items() if all(root(y, s) < 0 for s in J)}
        )
        assert d == exp, (p, lam, w, d, exp)
        for pi in parts(n, p):
            r = universal(a, pi)
            assert bool(r) == le(pi, cell(w, n))
            check_fourier(r, pi, b, p, exp)
        tot["RW_singular"] += bool(J)
        tot["RW_anti_changed"] += a != anti(bas[0][w])
        tot["RW"] += 1
        tot["extra_RW"] += 1
        got.add(lam)
    assert len(got) == sum((x[-1] == 0 and length(to_base(coords(x), p)[0]) <= 13) for x in t)
    return inside, len(got)


@cache
def parts_with_zero(n, k):
    if n == 0:
        return ((),)
    return tuple((a,) + z for a in range(k + 1) for z in parts_with_zero(n - 1, a))


def check_coverage(rows, totals):
    """Lock the published ranges, counts by type and full set of counters."""
    # n, primes, width, radius, ball size, normalized weights, comparisons
    expected_rows = [
        (3, (2, 3), 6, 9, 136, 56, 56),
        (4, (2, 3), 4, 9, 589, 70, 70),
        (5, (2, 3, 5), 3, 8, 1231, 105, 89),
        (6, (2, 3, 5), 2, 7, 1709, 63, 43),
    ]
    expected = {
        "tilting": 294, "Jordan": 1351, "pairing": 1029,
        "Jantzen": 1029, "Jantzen_nonzero": 435,
        "RW": 258, "RW_singular": 245, "RW_anti_changed": 11, "extra_RW": 58,
        "BS_words": 3837, "forms": 15363, "form_entries": 25453,
        "BS_drop_p2": 363, "BS_drop_p3": 90, "p_basis": 10778, "p_different": 234,
        "chain": 4170, "prefix": 296977, "facets": 1056, "singular_Fourier": 6996,
        "KL_cell": 697, "universal": 3209, "right_ideal": 11822, "right_edges": 1574,
        "Fourier_keys": 1610490, "Fourier_contributions": 5100766,
        "Fourier_nontrivial": 6535, "Fourier_order_divisible": 521,
    }
    if rows != expected_rows:
        raise AssertionError(("coverage by type", rows, expected_rows))
    changes = {
        k: (totals.get(k), expected.get(k))
        for k in sorted(set(totals) | set(expected))
        if totals.get(k) != expected.get(k)
    }
    if changes:
        raise AssertionError(("observed and expected counts", changes))


def main():
    test_missing_assignment()
    rows = []
    bounds = [(3, 6, 9), (4, 4, 9), (5, 3, 8), (6, 2, 7)]
    for n, width, L in bounds:
        primes = tuple(p for p in PRIMES if p <= n)
        print(f"A{n - 1} affine ball through length {L}", flush=True)
        targets = {
            to_base(coords(row + (0,)), p)[0]
            for p in primes
            for row in parts_with_zero(n - 1, width)
        }
        direct_count = compared = 0
        size, basis = compute_basis(n, L, primes, {w for w in targets if length(w) <= 13})
        for p in primes:
            for gaps in product(range(1, p + 1), repeat=n - 1):
                b = tuple(sum(gaps[i:]) for i in range(n))
                chain_check(b, p)
            t = direct(n, p, width)
            k, h = comparison(n, p, width, L, basis, t)
            count = sum(not x[-1] for x in t)
            assert count == comb(n - 1 + width, width)
            assert h == count or (p == 2 and n in (5, 6))
            direct_count += count
            compared += h
            print(
                f"  p={p}, width <= {width}: {comb(n - 1 + width, width)} normalized tiltings, {k} in Hecke ball, {h} compared",
                flush=True,
            )
            transform.cache_clear()
            divided.cache_clear()
        rows.append((n, primes, width, L, size, direct_count, compared))
        weyl.cache_clear()
    check_coverage(rows, tot)
    for k, v in sorted(tot.items()):
        print(f"{k} = {v}")
    print("PASS")


if __name__ == "__main__":
    main()

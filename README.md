# The Humphreys support conjecture in type A at every prime

Qian Peng and Peiwei Wu · December 28, 2026

The preprint determines the self-extension support of indecomposable tilting modules for the first Frobenius kernel of a connected reductive group of type A. The statement covers all primes, including 2 and every prime at most the Coxeter number, and all singular highest weights. The equality is an equality of closed sets.

## Reading the result

For a general linear factor, add `(n−1, n−2, …, 0)` to the dominant highest weight. A chain moves to larger indices with a decrease of at least `p` at each step. Let `c(j)` be the most indices covered by at most `j` disjoint chains, starting with `c(0) = 0`. The successive differences of these maxima form a partition. Its transpose gives the Jordan block sizes of the dense orbit. Theorem 1 explains how to use this rule on a central cover.

For example, the weight `(3, 2, 1, 0, 0)` in characteristic 3 gives the shifted tuple `(7, 5, 3, 1, 0)`. The chains `(7, 3, 0)` and `(5, 1)` give successive gains of 3 and 2. The dense orbit has type `(2, 2, 1)`. Section 8 shows why the top Weyl term alone would give an incorrect test.

## Build the paper

The bibliography is included in `main.tex`. From the directory containing that file, run the following commands to keep build products in a sibling directory.

```sh
mkdir -p ../build
tectonic --outdir ../build main.tex
```

The result is `../build/main.pdf`. A first Tectonic run may download TeX resources.

## Reproduce the finite checks

Use Python 3.8 or later with its standard library. No data files, packages or network access are needed. From the parent of this directory, run

```sh
OMP_NUM_THREADS=1 python3 -IB -W error deliverable/verify.py
```

From the directory containing the script, use

```sh
OMP_NUM_THREADS=1 python3 -IB -W error verify.py
```

A successful run prints the coverage by type, the example's Jordan blocks, 28 counters and a final `PASS`, then exits with status 0. Assertions are part of the checks, so optimized execution with `-O` or `-OO` is rejected.

| Type | Primes | Maximum width | Affine length bound | Elements in ball | Direct weights | Character comparisons |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A2 | 2, 3 | 6 | 9 | 136 | 56 | 56 |
| A3 | 2, 3 | 4 | 9 | 589 | 70 | 70 |
| A4 | 2, 3, 5 | 3 | 8 | 1,231 | 105 | 89 |
| A5 | 2, 3, 5 | 2 | 7 | 1,709 | 63 | 43 |

Width is the difference between the first and last parts of a highest weight. Counts include each prime separately. The direct calculation tests 294 normalized weights against 1,351 Jordan types counted with their weights. It compares nonfreeness with chain inequalities and character evaluations. The independent affine Hecke calculation includes additional lifts through length 13. Of 258 character comparisons, 245 have a nontrivial face stabilizer. The other 36 direct weights lie beyond that length cutoff in characteristic two.

Each of the 6,996 Fourier comparisons checks the signed coefficient of every nonzero key and the number of permutations contributing to it. A negative control removes one assignment in characteristic two and requires its rejection. The full computation counts 5,100,766 contributions to 1,610,490 nonzero keys. The program checks the table rows and every counter against fixed expectations before it prints `PASS`.

Appendix A describes the algorithms, including the integral intersection forms and Jantzen sum checks. These computations test bounded cases. The proof for arbitrary ranks, weights and primes is in the paper.

## Citation

Qian Peng and Peiwei Wu, *The Humphreys support conjecture in type A at every prime*, preprint, December 28, 2026.

The [repository](https://github.com/zxcipo753/humphreys-tilting-support-varieties-type-a-all-primes) includes `CITATION.cff` for citation tools and `.zenodo.json` for the preprint record. Correspondence may be sent to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au).

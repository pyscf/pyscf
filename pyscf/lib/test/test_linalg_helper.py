# Copyright 2014-2018 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Qiming Sun <osirpt.sun@gmail.com>
#

import unittest
import numpy
import scipy.linalg
import tempfile
from pyscf import gto
from pyscf import scf
from pyscf import fci
from pyscf.lib import linalg_helper

class KnownValues(unittest.TestCase):
    def test_sort_by_similarity(self):
        w = numpy.array([1., 2., 3., 4.])
        v = numpy.eye(4)[:,[2,0,3,1]]
        conv = [True, False, True]
        idx = [0,2,1]
        for phase in (1., 1j):
            with self.subTest(phase=phase):
                # Both phases give the same converged subspace: span(e0, e2).
                vlast = numpy.array([[1., 0., phase],
                                     [0., numpy.sqrt(2.), 0.],
                                     [1., 0., -phase]]) / numpy.sqrt(2.)
                e, c = linalg_helper._sort_by_similarity(w, v, 3, conv, vlast)
                numpy.testing.assert_array_equal(e, w[idx])
                numpy.testing.assert_array_equal(c, v[:,idx])

    def test_davidson(self):
        mol = gto.Mole()
        mol.verbose = 0
        mol.atom = [['H', (0,0,i)] for i in range(8)]
        mol.basis = {'H': 'sto-3g'}
        mol.build()
        mf = scf.RHF(mol)
        mf.scf()
        myfci = fci.FCI(mol, mf.mo_coeff)
        myfci.max_memory = .001
        myfci.max_cycle = 100
        e = myfci.kernel()[0]
        self.assertAlmostEqual(e, -11.579978414933732+mol.energy_nuc(), 9)

    def test_davidson_large_dx(self):
        mol = gto.M(atom='''
                    O 0 0 0
                    H 1.92 1.38 0
                    H -1.92 1.38 0''', verbose=0)
        ci = fci.FCI(mol.RHF().run()).run()
        self.assertAlmostEqual(ci.e_tot, -74.74294263255416, 8)

    def test_linalg_qr(self):
        a = numpy.random.random((9,5))+numpy.random.random((9,5))*1j
        q, r = linalg_helper._qr(a.T, numpy.dot)
        self.assertAlmostEqual(abs(r.T.dot(q)-a.T).max(), 0, 8)

    def test_davidson1(self):
        numpy.random.seed(12)
        n = 100
        a = numpy.random.rand(n,n)
        a = a + a.conj().T + numpy.diag(numpy.random.random(n))*10
        eref, u = scipy.linalg.eigh(a)

        def aop(x):
            return numpy.dot(a, x)
        x0 = a[0]
        e0, x0 = linalg_helper.dsyev(aop, x0, a.diagonal(), max_cycle=100,
                                     nroots=3, follow_state=True)
        self.assertAlmostEqual(abs(e0[:3] - eref[:3]).max(), 0, 8)
        self.assertAlmostEqual(abs(numpy.abs(x0[:3]) - abs(u[:,:3].T)).max(), 0, 5)

        x0 = a[0]
        e0, x0 = linalg_helper.dsyev(aop, x0, a.diagonal(), max_cycle=100,
                                     max_memory=1e-4, nroots=3, follow_state=True)
        self.assertAlmostEqual(abs(e0[:3] - eref[:3]).max(), 0, 8)
        self.assertAlmostEqual(abs(numpy.abs(x0[:3]) - abs(u[:,:3].T)).max(), 0, 5)

    def test_davidson_diag_matrix(self):
        numpy.random.seed(12)
        n = 100
        a = numpy.diag(numpy.random.random(n))
        eref = numpy.sort(a.diagonal())

        def aop(x):
            return numpy.dot(a, x)
        x0 = numpy.random.rand(n)
        e0, x0 = linalg_helper.dsyev(aop, x0, a.diagonal(), nroots=3)
        self.assertAlmostEqual(abs(e0 - eref[:3]).max(), 0, 8)

        a = numpy.eye(n) * 2
        def aop(x):
            return numpy.dot(a, x)
        x0 = numpy.random.rand(n)
        e0, x0 = linalg_helper.dsyev(aop, x0, a.diagonal(), nroots=3)
        self.assertEqual(e0.size, 1)
        self.assertAlmostEqual(e0[0], 2, 8)

    def test_solve(self):
        numpy.random.seed(12)
        n = 100
        a = numpy.random.rand(n,n)
        a += numpy.diag(numpy.random.random(n))* 10
        b = numpy.random.random(n)
        def aop(x):
            return numpy.dot(a,x)
        def precond(x, *args):
            return x / a.diagonal()
        xref = numpy.linalg.solve(a, b)
        x1 = linalg_helper.dsolve(aop, b, precond, max_cycle=80)
        self.assertAlmostEqual(abs(xref - x1).max(), 0, 3)

    def test_krylov_with_level_shift(self):
        numpy.random.seed(10)
        n = 100
        a = numpy.random.rand(n,n) * .1
        a = a.dot(a.T)
        a_diag = numpy.random.rand(n)
        b = numpy.random.rand(n)
        ref = numpy.linalg.solve(numpy.diag(a_diag) + a, b)

        #((diag+shift) + (a-shift)) x = b
        shift = .1
        a_diag += shift
        a -= numpy.eye(n)*shift

        aop = lambda x: (a.dot(x.T).T/a_diag)
        c = linalg_helper.krylov(aop, b/a_diag, max_cycle=18, lindep=1e-15)
        self.assertAlmostEqual(abs(ref - c).max(), 0, 9)
        c = linalg_helper.krylov(aop, b/a_diag, max_cycle=17)
        self.assertAlmostEqual(abs(ref - c).max(), 0, 8)

    def test_krylov_multiple_roots(self):
        numpy.random.seed(10)
        n = 100
        a = numpy.random.rand(n,n) * .1
        b = numpy.random.rand(4, n)
        ref = numpy.linalg.solve(numpy.eye(n) + a, b.T).T

        aop = lambda x: x.dot(a.T)
        c = linalg_helper.krylov(aop, b, lindep=1e-14)
        self.assertAlmostEqual(abs(ref - c).max(), 0, 7)

        a = numpy.random.rand(n,n) * .1 + numpy.random.rand(n,n) * .1j
        b = numpy.random.rand(4, n) + numpy.random.rand(4, n) * .5j
        ref = numpy.linalg.solve(numpy.eye(n) + a, b.T).T

        aop = lambda x: x.dot(a.T)
        c = linalg_helper.krylov(aop, b, lindep=1e-14)
        self.assertAlmostEqual(abs(ref - c).max(), 0, 7)

    def test_krylov_near_dependent_roots(self):
        tol = 1e-9
        lindep = max(tol**2, numpy.finfo(float).eps)
        a = numpy.diag([.1, .2])
        b = numpy.array([[1., 0.], [1., 3e-8]])

        aop = lambda x: x.dot(a.T)
        c = linalg_helper.krylov(aop, b, tol=tol, lindep=lindep)
        residual = abs(aop(c) + c - b).max()
        self.assertLess(residual, tol)

    def test_krylov_dependent_trial_vectors(self):
        # Two right-hand sides are combinations of the others up to 1e-7. The solve
        # keeps seven trial vectors in six dimensions, so their overlap, and with it
        # the projected matrix, is singular.
        tol = 1e-8
        lindep = max(tol**2, numpy.finfo(float).eps)
        numpy.random.seed(14)
        n = 6
        a = numpy.random.random((n, n)) * .1
        a = a + a.T
        base = numpy.random.randn(4, n)
        mix = numpy.random.randn(2, 4)
        b = numpy.vstack([base, mix.dot(base) + 1e-7 * numpy.random.randn(2, n)])
        ref = numpy.linalg.solve(numpy.eye(n) + a, b.T).T

        aop = lambda x: x.dot(a.T)
        c = linalg_helper.krylov(aop, b, tol=tol, lindep=lindep)
        self.assertAlmostEqual(abs(ref - c).max(), 0, 9)

    def test_krylov_zero_force(self):
        numpy.random.seed(10)
        n = 2
        a = numpy.random.rand(n,n) * .1
        a = a.dot(a.T)
        a_diag = numpy.random.rand(n)
        b = numpy.zeros((3, n))
        a -= numpy.eye(n)

        aop = lambda x: (a.dot(x.T).T/a_diag)
        c = linalg_helper.krylov(aop, b/a_diag, max_cycle=18, lindep=1e-15)
        self.assertAlmostEqual(abs(c).max(), 0, 9)

    def test_krylov_multiroot_true_residual(self):
        numpy.random.seed(42)
        n = 150
        nroots = 5
        a = numpy.random.rand(n,n) * .1
        b = numpy.random.rand(nroots, n)
        ref = numpy.linalg.solve(numpy.eye(n) + a, b.T).T
        aop = lambda x: x.dot(a.T)
        c = linalg_helper.krylov(aop, b, tol=1e-8, max_cycle=60, lindep=1e-14)
        self.assertAlmostEqual(abs(ref - c).max(), 0, 5)

    def test_krylov_restart_recovers(self):
        # A truncated Krylov subspace (small max_cycle) cannot reach the
        # tolerance in a single build.  Restarting from the residual re-seeds
        # the subspace and accumulates the solution across builds.
        rng = numpy.random.RandomState(0)
        n = 60
        a = rng.randn(n,n) * .1 + numpy.diag(rng.randn(n) * .05)
        b = rng.randn(n)
        tol = 1e-8
        aop = lambda x: x.dot(a.T)
        with self.assertRaises(RuntimeError):
            linalg_helper.krylov(aop, b, tol=tol, max_cycle=20, restart=0)
        c = linalg_helper.krylov(aop, b, tol=tol, max_cycle=20, restart=3,
                                 verbose=0)
        self.assertLess(numpy.linalg.norm(aop(c) + c - b), tol)

    def test_krylov_restart_small_residual(self):
        # The first Krylov subspace build stops for linear dependence at a
        # residual of about lindep**.5, above the tolerance.  The restart
        # from this residual must not be stopped by lindep again.
        tol = 1e-10
        lindep = max(tol**2, numpy.finfo(float).eps)
        numpy.random.seed(3)
        n = 12
        a = numpy.random.random((n, n)) * .1
        a = a + a.T
        b = numpy.random.randn(n)
        ref = numpy.linalg.solve(numpy.eye(n) + a, b)
        aop = lambda x: x.dot(a.T)
        c = linalg_helper.krylov(aop, b, tol=tol, lindep=lindep, restart=0, verbose=0)
        self.assertGreater(abs(ref - c).max(), 1e-9)
        c = linalg_helper.krylov(aop, b, tol=tol, lindep=lindep, restart=1)
        self.assertAlmostEqual(abs(ref - c).max(), 0, 9)

    def test_krylov_near_parallel_fallback(self):
        # Near-parallel right-hand sides: the shared Krylov subspace cannot
        # resolve the two solutions, so the per-root fallback must recover.
        # A loose lindep makes the initial QR drop the perpendicular component
        # (norm^2 9e-16 < lindep=1e-13), which no Krylov subspace can then
        # represent; that imposes a residual floor above tol (~2.7e-9 here).
        # The fallback drives the residual down to that floor.
        tol = 1e-9
        a = numpy.diag([.1, .2])
        b = numpy.array([[1., 0.], [1., 3e-8]])
        aop = lambda x: x.dot(a.T)
        c = linalg_helper.krylov(aop, b, tol=tol, lindep=1e-13, verbose=0)
        residual = abs(aop(c) + c - b).max()
        self.assertLess(residual, 10 * tol)

    def test_krylov_fallback_after_max_cycle(self):
        # The shared subspace is built until max_cycle (the dimension of the
        # problem) and the per-root fallback takes over from it.
        tol = 1e-9
        lindep = max(tol**2, numpy.finfo(float).eps)
        rng = numpy.random.default_rng(0)
        n = 12
        q = numpy.linalg.qr(rng.standard_normal((n, n)))[0]
        a = (q * numpy.repeat([.1, .5, 1.5], 4)).dot(q.T)
        base = rng.standard_normal((4, n))
        mix = rng.standard_normal((2, 4))
        b = 1e5 * numpy.vstack([base, mix.dot(base) + 1e-7 * rng.standard_normal((2, n))])
        aop = lambda x: x.dot(a.T)
        c = linalg_helper.krylov(aop, b, tol=tol, lindep=lindep, verbose=0)
        residual = numpy.linalg.norm(aop(c) + c - b, axis=1).max()
        self.assertLess(residual, 10 * tol)

    def test_krylov_fallback_dependent_trial_vectors(self):
        # Three clusters of eigenvalues and right-hand sides of very
        # different norms: the trial vectors of the shared subspace are
        # linearly dependent, and their overlap has eigenvalues below
        # lindep in the per-root fallback.
        tol = 1e-9
        lindep = max(tol**2, numpy.finfo(float).eps)
        rng = numpy.random.default_rng(12)
        n = 12
        q = numpy.linalg.qr(rng.standard_normal((n, n)))[0]
        ev = numpy.repeat([.1, .5, 1.5], 5)[:n] + 1e-9 * rng.standard_normal(n)
        a = (q * ev).dot(q.T)
        b = rng.standard_normal((4, n)) * numpy.array([1e4, 1., 1e-5, 1e-8])[:,None]
        aop = lambda x: x.dot(a.T)
        c = linalg_helper.krylov(aop, b, tol=tol, lindep=lindep, verbose=0)
        residual = numpy.linalg.norm(aop(c) + c - b, axis=1).max()
        self.assertLess(residual, tol)

    def test_krylov_fallback_singular_projection(self):
        # 1+a is indefinite and well conditioned.  The first right-hand
        # side is an eigenvector, and e3, the fallback's first direction
        # for the second one, has e3.(1+a).e3 = 0: the projected matrix of
        # that step is singular.
        a = numpy.array([[0., -1, 1], [-1, 0, 1], [1, 1, -1]])
        b = numpy.array([[2., -2, 0],
                         [2.0000002, -2.0000002, -2e-7],
                         [2.0000001, -2., -1e-7]])
        ref = numpy.linalg.solve(numpy.eye(3) + a, b.T).T
        aop = lambda x: x.dot(a.T)
        c = linalg_helper.krylov(aop, b, tol=1e-10, verbose=0)
        self.assertAlmostEqual(abs(c - ref).max(), 0, 9)

    def test_krylov_restart_with_x0(self):
        # With an initial guess, the right-hand sides of the solver are the
        # small residuals of the guess
        tol = 1e-9
        lindep = max(tol**2, numpy.finfo(float).eps)
        rng = numpy.random.default_rng(0)
        n = 40
        a = rng.random((n, n)) * (1.2 / n)
        a = a + a.T
        b = rng.standard_normal((4, n))
        ref = numpy.linalg.solve(numpy.eye(n) + a, b.T).T
        x0 = ref + 1e-6 * rng.standard_normal(ref.shape)
        aop = lambda x: x.dot(a.T)
        c = linalg_helper.krylov(aop, b, x0=x0, tol=tol, lindep=lindep, verbose=0)
        residual = numpy.linalg.norm(aop(c) + c - b, axis=1).max()
        self.assertLess(residual, tol)

    def test_per_rhs_refine_repeated_trial_vector(self):
        # In krylov the shared subspace is QR-orthogonalized, and the repeated
        # direction comes from a stalled root's extension vectors.  Passing e1
        # twice in xs gives the same singular projected matrix directly.
        # (1 + a) keeps span(e1, e2, e3) invariant and b lies in it, so the
        # exact solution is (-0.2, 0.4, 0.5, 0).
        a = numpy.array([[1., 1, 0, 0], [1, 2, 0, 0], [0, 0, 3, 0], [0, 0, 0, 1]])
        b = numpy.array([[0., 1, 2, 0]])
        e1, e2 = numpy.eye(4)[:2]
        xs = [e1, e1.copy(), e2]
        ax = [a.dot(v) for v in xs]
        g = numpy.array(xs).dot(b[0])[:,None]
        aop = lambda x: numpy.atleast_2d(x).dot(a.T)
        x = linalg_helper._per_rhs_refine(
            aop, b, xs, ax, [1., 1, 1], numpy.zeros((3, 1)), g, tol=1e-10,
            lindep=1e-14, max_cycle=30, dot=numpy.dot, hermi=False,
            max_memory=4000, verbose=0, restart=1)
        self.assertAlmostEqual(abs(x[0] - [-.2, .4, .5, 0]).max(), 0, 12)

    def test_krylov_per_rhs_tight_tol(self):
        # Regression test for #3691: clustered eigenvalues + near-parallel RHS
        # cause the shared subspace to stall above tol.  The per-root
        # refinement must track the best solution per root and hand it to the
        # fresh single-RHS fallback as a warm start, so that ALL roots
        # converge below tol.
        tol = 1e-10
        lindep = max(tol**2, numpy.finfo(float).eps)
        rng = numpy.random.default_rng(3691)
        n = 20
        q = numpy.linalg.qr(rng.standard_normal((n, n)))[0]
        ev = numpy.repeat([.1, .5, 1.5, 3.0], 5) + 1e-8 * rng.standard_normal(n)
        a = (q * ev).dot(q.T)
        base = rng.standard_normal((6, n))
        mix = rng.standard_normal((2, 6))
        b = numpy.vstack([base, mix.dot(base) + 1e-7 * rng.standard_normal((2, n))])
        aop = lambda x: x.dot(a.T)
        c = linalg_helper.krylov(aop, b, tol=tol, lindep=lindep, verbose=0)
        residual = numpy.linalg.norm(aop(c) + c - b, axis=1)
        self.assertTrue(numpy.all(residual < tol),
                        f'Per-root max residual: {residual.max():.3e}')

    def test_krylov_stall_detection_bounded_matvecs(self):
        # The per-root refinement should bail out early via stall detection,
        # keeping the extension-loop aop calls well below max_cycle.
        _STALL_WINDOW = 5
        tol = 1e-9
        lindep = max(tol**2, numpy.finfo(float).eps)
        rng = numpy.random.default_rng(42)
        n = 30
        q = numpy.linalg.qr(rng.standard_normal((n, n)))[0]
        ev = numpy.repeat([.1, .5, 2.0], 10) + 1e-8 * rng.standard_normal(n)
        a = (q * ev).dot(q.T)
        base = rng.standard_normal((4, n))
        mix = rng.standard_normal((2, 4))
        b = 1e3 * numpy.vstack([base,
                                 mix.dot(base) + 1e-7 * rng.standard_normal((2, n))])
        ext_aops = [0]
        aop_depth = [0]
        orig_refine = linalg_helper._per_rhs_refine
        orig_krylov_fn = linalg_helper.krylov
        def spy_refine(aop_inner, *args, **kwargs):
            def counting_aop(x):
                if aop_depth[0] == 0:
                    ext_aops[0] += 1
                return aop_inner(x)
            def depth_krylov(*a, **kw):
                aop_depth[0] += 1
                try:
                    return orig_krylov_fn(*a, **kw)
                finally:
                    aop_depth[0] -= 1
            linalg_helper.krylov = depth_krylov
            try:
                return orig_refine(counting_aop, *args, **kwargs)
            finally:
                linalg_helper.krylov = orig_krylov_fn
        aop = lambda x: numpy.atleast_2d(x).dot(a.T)
        linalg_helper._per_rhs_refine = spy_refine
        try:
            c = linalg_helper.krylov(aop, b, tol=tol, lindep=lindep, verbose=0)
        finally:
            linalg_helper._per_rhs_refine = orig_refine
        residual = numpy.linalg.norm(aop(c) + c - b, axis=1)
        self.assertTrue(numpy.all(residual < tol),
                        f'Per-root max residual: {residual.max():.3e}')
        self.assertLessEqual(
            ext_aops[0], 4 * _STALL_WINDOW,
            f'Per-RHS extension ran {ext_aops[0]} direct aop cycles; stall '
            f'detection should limit this to ~{_STALL_WINDOW}')

    def test_krylov_defect_solve_small_residual(self):
        # When the shared subspace cannot resolve near-parallel RHS, the
        # Small-shift reproducer: residual falls below sqrt(lindep) at stall.
        # Verify the normalized defect solve receives a unit-norm seed with
        # scaled tolerance and converges without falling back to a cold retry.
        eps, tol, lindep = 2**-23, 1e-15, 1e-13
        a = numpy.diag([0., 1, 1, 1, 1, 1, eps], -1)
        a[0, 0] = 3.0
        b = numpy.zeros((2, 8))
        b[:, 0], b[1, 1] = 1.0, eps
        aop = lambda x: x @ a.T
        refine_entered = [False]
        defect_calls = []
        cold_calls = [0]
        orig_refine = linalg_helper._per_rhs_refine
        orig_krylov_fn = linalg_helper.krylov
        def spy_refine(aop_inner, *args, **kwargs):
            refine_entered[0] = True
            def spy_krylov(op, rhs, *a_args, **kw):
                sc = kw.get('_scale', 1.0)
                if sc != 1.0:
                    defect_calls.append((numpy.linalg.norm(rhs), kw.get('tol'), sc))
                else:
                    cold_calls[0] += 1
                return orig_krylov_fn(op, rhs, *a_args, **kw)
            linalg_helper.krylov = spy_krylov
            try:
                return orig_refine(aop_inner, *args, **kwargs)
            finally:
                linalg_helper.krylov = orig_krylov_fn
        linalg_helper._per_rhs_refine = spy_refine
        try:
            c = linalg_helper.krylov(aop, b, tol=tol, lindep=lindep, verbose=0)
        finally:
            linalg_helper._per_rhs_refine = orig_refine
        self.assertTrue(refine_entered[0])
        self.assertGreaterEqual(len(defect_calls), 1)
        self.assertEqual(cold_calls[0], 0, 'defect solve should succeed without cold retry')
        seed_norm, scaled_tol, sc = defect_calls[0]
        self.assertAlmostEqual(seed_norm, 1.0, places=12)
        self.assertLess(sc, lindep ** 0.5)
        self.assertAlmostEqual(scaled_tol, tol / sc, places=12)
        residual = numpy.linalg.norm(aop(c) + c - b, axis=1)
        self.assertTrue(numpy.all(residual < tol),
                        f'Per-root max residual: {residual.max():.3e}')

    def test_krylov_per_rhs_linalg_error_recovery(self):
        # 8x8 and 13x13 singular-projection reproducers: stall detection fires,
        # defect restart raises LinAlgError, cold retry also misses tol, and
        # resumed per-RHS extension converges to machine precision.
        for extra_shifts in (0, 5):
            n = 8 + extra_shifts
            sub = [0.] + [1.] * (5 + extra_shifts) + [3/128]
            A = numpy.diag(sub, -1)
            j = 5 + extra_shifts
            A[0, 0], A[j, j], A[j, j + 1], A[j + 1, j + 2] = 3, -.5, .5, 1
            b = numpy.zeros((2, n))
            b[:, 0], b[1, 1] = 1, 1/64
            x = linalg_helper.krylov(lambda x: x @ A.T, b, tol=1e-10,
                                     lindep=2**-10, verbose=0)
            true_res = numpy.linalg.norm(b - x - (x @ A.T), axis=1)
            self.assertLess(true_res.max(), 1e-10,
                            f'n={n} max true residual: {true_res.max():.3e}')

        # Exhausted cold solve with no convergence must preserve RuntimeError.
        A_ex = numpy.diag([0., 1., 2., 3.])
        b_ex = numpy.array([[1., 0., 0., 0.], [1., 1., 1., 1.]])
        with self.assertRaises(RuntimeError):
            linalg_helper.krylov(lambda x: x @ A_ex.T, b_ex, tol=1e-12,
                                 max_cycle=1, restart=0, verbose=0)

    def test_dgeev(self):
        numpy.random.seed(12)
        n = 100
        a = numpy.random.rand(n,n)
        a = a + a.conj().T
        a += numpy.diag(numpy.random.random(n))* 10
        b = numpy.random.random((n,n))
        b = numpy.dot(b,b.T)

        def abop(x):
            return numpy.dot(numpy.asarray(x), a.T), numpy.dot(numpy.asarray(x), b.T)

        eref, u = scipy.linalg.eigh(a, b)
        x0 = a[0]
        e0,x0 = linalg_helper.dgeev1(abop, x0, a.diagonal(), type=1,
                                     max_cycle=100, nroots=3)[1:]
        self.assertAlmostEqual(abs(e0 - eref[:3]).max(), 0, 8)
        self.assertAlmostEqual(abs(numpy.abs(x0) - abs(u[:,:3].T)).max(), 0, 4)

        eref, u = scipy.linalg.eigh(a, b, type=2)
        x0 = a[0]
        e0,x0 = linalg_helper.dgeev1(abop, x0, a.diagonal(), type=2,
                                     max_cycle=100, nroots=3)[1:]
        self.assertAlmostEqual(abs(e0 - eref[:3]).max(), 0, 8)
        self.assertAlmostEqual(abs(numpy.abs(x0) - abs(u[:,:3].T)).max(), 0, 4)

    def test_eig1(self):
        numpy.random.seed(12)
        n = 100
        a = numpy.random.rand(n,n)
        a = a + a.conj().T
        a += numpy.diag(numpy.random.random(n))* 10
        b = numpy.random.random((n,n))
        b = numpy.dot(b,b.T) + numpy.eye(n)*5

        def abop(x):
            return numpy.dot(numpy.asarray(x), a.T), numpy.dot(numpy.asarray(x), b.T)

        eref, u = scipy.linalg.eigh(a, b, type=2)
        u /= numpy.linalg.norm(u, axis=0)
        x0 = a[0]
        def abop(x):
            x = numpy.asarray(x).T
            return numpy.dot(a, numpy.dot(b, x)).T.copy()
        e0, x0 = linalg_helper.eig(abop, x0, a.diagonal(), max_cycle=100,
                                   nroots=3, pick=linalg_helper.pick_real_eigs)
        self.assertAlmostEqual(abs(e0 - eref[:3]).max(), 0, 7)

    def test_eig2(self):
        numpy.random.seed(12)
        n = 100
        a = numpy.random.rand(n,n)
        a = a + a.conj().T
        a += numpy.diag(numpy.random.random(n))* 10
        b = numpy.random.random((n,n))
        b = numpy.dot(b,b.T) + numpy.eye(n)*5

        def abop(x):
            x = numpy.asarray(x).T
            return numpy.dot(a, numpy.dot(b, x)).T.copy()

        e, ul, u = scipy.linalg.eig(numpy.dot(a, b), left=True)
        idx = numpy.argsort(e)
        e = e[idx]
        ul = ul[:,idx]
        u  = u [:,idx]
        u  /= numpy.linalg.norm(u, axis=0)
        ul /= numpy.linalg.norm(ul, axis=0)
        x0 = a[0]
        e0, vl, vr = linalg_helper.eig(abop, x0, a.diagonal(), max_cycle=100,
                         nroots=3, pick=linalg_helper.pick_real_eigs, left=True)
        self.assertAlmostEqual(abs(e0 - e[:3]).max(), 0, 7)
        self.assertAlmostEqual(abs(numpy.abs(vr) - abs(u[:,:3].T)).max(), 0, 5)
        # FIXME: left eigenvectors do not agree with scipy results
        print((abs(vl[0]) - abs(ul[:,0])).max())
        print((abs(vl[1]) - abs(ul[:,1])).max())
        print((abs(vl[2]) - abs(ul[:,2])).max())

    def test_eig_difficult_problem(self):
        N = 40
        neig = 4
        A = numpy.zeros((N,N))
        k = N/2
        for ii in range(N):
            i = ii+1
            for jj in range(N):
                j = jj+1
                if j <= k:
                    A[ii,jj] = i*(i==j)-(i-j-k**2)
                else:
                    A[ii,jj] = i*(i==j)+(i-j-k**2)
        def matvec(x):
            return numpy.dot(A,x)

        def precond(r, e0, x0):
            return (r+e0*x0) / A.diagonal()  # Converged
            #return (r+e0*x0) / (A.diagonal()-e0)  # Does not converge
            #return r / (A.diagonal()-e0)  # Does not converge
        x0 = A[0]
        e, c = linalg_helper.eig(matvec, x0, precond, nroots=2, tol=1e-6, verbose=5)

if __name__ == "__main__":
    print("Full Tests for linalg_helper")
    unittest.main()

# Copyright 2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import sys
import unittest
from unittest import mock

import numpy

from pyscf.lib import logger
from pyscf.tdscf import _lr_eig


class KnownValues(unittest.TestCase):
    def setUp(self):
        a = numpy.diag([1.0, 2.0, 3.0])
        b = numpy.array([[0.0, 0.05, 0.0], [0.05, 0.0, 0.02], [0.0, 0.02, 0.0]])
        self.matrix = numpy.block([[a, b], [-b, -a]])
        self.hdiag = numpy.r_[numpy.diag(a), -numpy.diag(a)]
        self.guess = numpy.array([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0]])

    def aop(self, x):
        return numpy.asarray(x).dot(self.matrix.T)

    def precond(self, dx, energy):
        denominator = self.hdiag[None, :] - numpy.asarray(energy)[:, None]
        denominator[abs(denominator) < 1e-8] = 1e-8
        return dx / denominator

    def solve(self):
        return _lr_eig.real_eig(
            self.aop,
            self.guess,
            self.precond,
            nroots=1,
            tol_residual=1e-9,
            max_cycle=30,
            verbose=logger.Logger(sys.stdout, logger.QUIET),
        )

    def test_real_eig_restarts_after_singular_subspace(self):
        subspace_solver = _lr_eig.TDDFT_subspace_eigen_solver
        failed = False

        def fail_full_subspace_once(*args, **kwargs):
            nonlocal failed
            if args[0].shape[0] == 3 and not failed:
                failed = True
                raise numpy.linalg.LinAlgError('singular subspace metric')
            return subspace_solver(*args, **kwargs)

        with mock.patch.object(_lr_eig, 'TDDFT_subspace_eigen_solver', fail_full_subspace_once):
            converged, energy, _ = self.solve()

        self.assertTrue(failed)
        self.assertTrue(converged[0])
        self.assertAlmostEqual(energy[0], 0.9991663794740591, 12)

    def test_real_eig_restarts_when_residual_basis_is_dependent(self):
        orthogonalize = _lr_eig.VW_Gram_Schmidt_fill_holder
        empty_calls = 0

        def empty_expanded_basis_once(*args, **kwargs):
            nonlocal empty_calls
            if args[0].shape[1] == 2 and empty_calls < 2:
                empty_calls += 1
                size = args[2].shape[0]
                return numpy.zeros((0, size)), numpy.zeros((0, size))
            return orthogonalize(*args, **kwargs)

        with mock.patch.object(_lr_eig, 'VW_Gram_Schmidt_fill_holder', empty_expanded_basis_once):
            converged, energy, _ = self.solve()

        self.assertEqual(empty_calls, 2)
        self.assertTrue(converged[0])
        self.assertAlmostEqual(energy[0], 0.9991663794740591, 12)

    def test_real_eig_uses_raw_residual_when_preconditioner_returns_zero(self):
        def zero_precond(dx, energy):
            return numpy.zeros_like(dx)

        converged, energy, _ = _lr_eig.real_eig(
            self.aop,
            self.guess,
            zero_precond,
            nroots=1,
            tol_residual=1e-9,
            max_cycle=30,
            verbose=logger.Logger(sys.stdout, logger.QUIET),
        )

        self.assertTrue(converged[0])
        self.assertAlmostEqual(energy[0], 0.9991663794740591, 12)

    def test_eigh_keeps_whole_initial_guess(self):
        # Issue #3757: eigh truncated the initial guess to space_inc vectors.
        # The lowest state is the last guess vector and cannot be reached from
        # the others, because the matrix is diagonal.
        a = numpy.diag(numpy.arange(1.0, 11.0))
        x0 = numpy.eye(10)[5::-1]

        def precond(dx, energy):
            return dx

        def pick(w, v, nroots, envs):
            return w, v, numpy.arange(w.size)

        converged, energy, _ = _lr_eig.eigh(
            lambda x: numpy.asarray(x).dot(a), x0, precond, nroots=1,
            tol_residual=1e-9, pick=pick,
            verbose=logger.Logger(sys.stdout, logger.QUIET))

        self.assertTrue(converged[0])
        self.assertAlmostEqual(energy[0], 1.0, 12)

    def test_large_initial_guess_expands_workspace_or_raises_memory_error(self):
        # When len(x0) exceeds the default max_space, eig/real_eig must expand
        # workspace if it fits max_memory, and eigh/eig/real_eig must raise
        # MemoryError before the first matvec if it exceeds max_memory.
        n = 500
        n_guess = 50
        diag_a = numpy.concatenate([[1.0], numpy.full(n - 1, 2.0)])
        x0_td = numpy.zeros((n_guess, 2 * n))
        x0_td[:, :n_guess] = numpy.eye(n_guess)
        x0_tda = numpy.zeros((n_guess, n))
        x0_tda[:, :n_guess] = numpy.eye(n_guess)

        def aop_td(x):
            x = numpy.asarray(x)
            return numpy.hstack([x[:, :n] * diag_a, -x[:, n:] * diag_a])

        def precond(dx, energy):
            return dx

        def pick_pos(w, v, nroots, envs):
            idx = numpy.where(w.real > 1e-3)[0]
            order = idx[numpy.argsort(w[idx].real)]
            return w[order].real, v[:, order].real, order

        # max_memory=2.0 MB gives initial max_space=42 < n_guess=50 in both
        # real_eig and eig, exercising workspace expansion.
        conv, e, _ = _lr_eig.real_eig(
            aop_td, x0_td, precond, nroots=1, tol_residual=1e-9,
            max_memory=2.0, verbose=logger.Logger(sys.stdout, logger.QUIET))
        self.assertTrue(conv[0])
        self.assertAlmostEqual(e[0], 1.0, 12)

        conv, e, _ = _lr_eig.eig(
            aop_td, x0_td, precond, nroots=1, tol_residual=1e-9, pick=pick_pos,
            max_memory=2.0, verbose=logger.Logger(sys.stdout, logger.QUIET))
        self.assertTrue(conv[0])
        self.assertAlmostEqual(e[0].real, 1.0, 12)

        # Redundant guesses in eigh collapse via QR before the memory check.
        x0_dup = numpy.repeat(x0_tda[:1], 100, axis=0)
        conv, e, _ = _lr_eig.eigh(
            lambda x: numpy.asarray(x) * diag_a, x0_dup, precond, nroots=1,
            tol_residual=1e-9, pick=pick_pos, max_memory=0.05,
            verbose=logger.Logger(sys.stdout, logger.QUIET))
        self.assertTrue(conv[0])
        self.assertAlmostEqual(e[0], 1.0, 12)

        # Tiny max_memory: fails fast with MemoryError before first matvec
        called = [0]
        def fail_aop(x):
            called[0] += 1
            return aop_td(x)

        with self.assertRaises(MemoryError):
            _lr_eig.eigh(
                fail_aop, x0_tda, precond, nroots=1, pick=pick_pos,
                max_memory=0.5, verbose=logger.Logger(sys.stdout, logger.QUIET))
        with self.assertRaises(MemoryError):
            _lr_eig.eig(
                fail_aop, x0_td, precond, nroots=1, pick=pick_pos,
                max_memory=0.5, verbose=logger.Logger(sys.stdout, logger.QUIET))
        with self.assertRaises(MemoryError):
            _lr_eig.real_eig(
                fail_aop, x0_td, precond, nroots=1,
                max_memory=0.5, verbose=logger.Logger(sys.stdout, logger.QUIET))
        self.assertEqual(called[0], 0)


if __name__ == '__main__':
    unittest.main()

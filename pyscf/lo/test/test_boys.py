#!/usr/bin/env python
# Copyright 2021 The PySCF Developers. All Rights Reserved.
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

import unittest
import numpy as np
from pyscf import gto, lo
from pyscf.pbc import gto as pgto
from pyscf.lo.tools import findiff_grad, findiff_hess


class Water(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mol = gto.Mole()
        mol.verbose = 4
        mol.output = '/dev/null'
        mol.atom = '''
        O     0.000000     0.000000     0.000000
        O     0.000000     0.000000     1.480000
        H     0.895669     0.000000    -0.316667
        H    -0.895669     0.000000     1.796667
        '''
        mol.basis = 'sto-3g'
        mol.build()

        cls.mol = mol

    @classmethod
    def tearDownClass(cls):
        cls.mol.stdout.close()
        del cls.mol

    def test_cost(self):
        ''' Test for `cost_function`
        '''
        def test1(mlo, loss_ref):
            loss = mlo.cost_function() # test full projector
            self.assertAlmostEqual(loss, loss_ref, 6)

        mol = self.mol

        # real orbitals
        s = mol.intor_symmetric('int1e_ovlp')
        mo_coeff = lo.orth.schmidt(s)
        norb = mo_coeff.shape[1]

        mlo = lo.boys.Boys(mol, mo_coeff)

        loss_ref = 16.4033477177
        test1(mlo, loss_ref)


        # complex orbitals
        mo_coeff = mo_coeff + np.cos(mo_coeff)*0.01j

        mlo = lo.boys.Boys(mol, mo_coeff)

        loss_ref = 16.4823032074
        test1(mlo, loss_ref)


    def test_grad_hess(self):
        ''' Test for `get_grad` and `gen_g_hop`
        '''
        mol = self.mol
        precision = 6

        def test1(mo_coeff):
            norb = mo_coeff.shape[1]
            u0 = np.eye(norb)

            mlo = lo.boys.Boys(mol, mo_coeff)

            def func(x):
                u = mlo.extract_rotation(x)
                f = mlo.cost_function(u)
                if mlo.maximize:
                    return -f
                else:
                    return f

            def fgrad(x):
                u = mlo.extract_rotation(x)
                return mlo.get_grad(u)

            x0 = mlo.zero_uniq_var()

            g = mlo.get_grad(u0)
            g1, h_op, hdiag = mlo.gen_g_hop(u0)

            self.assertAlmostEqual(abs(g-g1).max(), 0, 6)

            h = np.zeros((x0.size,x0.size))
            for i in range(x0.size):
                x0[i] = 1
                h[:,i] = h_op(x0)
                x0[i] = 0

            num_g = findiff_grad(func, x0)
            num_h = findiff_hess(fgrad, x0)

            self.assertAlmostEqual(abs(g-num_g).max(), 0, precision)
            self.assertAlmostEqual(abs(h-num_h).max(), 0, precision)
            self.assertAlmostEqual(abs(np.diagonal(h)-hdiag).max(), 0, precision)

        s = mol.intor_symmetric('int1e_ovlp')
        mo_coeff = lo.orth.schmidt(s)

        mo_idx = [1,6,9]
        mo_coeff = mo_coeff[:,mo_idx]
        test1(mo_coeff) # real orbitals
        test1(mo_coeff + np.cos(mo_coeff)*0.01j)    # complex orbitals


class SymmetricPair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mol = gto.M(
            atom='H 0 0 -3; H 0 0 -1; H 0 0 1; H 0 0 3',
            unit='Bohr', basis='cc-pvdz', verbose=0)
        mf = cls.mol.RHF().run()
        if not mf.converged:
            raise RuntimeError('Reference H4 SCF did not converge')
        cls.occupied = mf.mo_coeff[:, :2]
        cls.position = cls.mol.intor_symmetric('int1e_r', comp=3)
        cls.radius_sq = cls.mol.intor_symmetric('int1e_r2')

    def spread(self, orbitals):
        # Compute the spread directly from AO integrals, independently of
        # the optimiser's rotation, gradient and Boys cost implementation.
        centres = np.einsum('pi,xpq,qi->xi', orbitals, self.position, orbitals)
        return (np.einsum('pi,pq,qi->', orbitals, self.radius_sq, orbitals)
                - np.sum(centres**2))

    def check_minimum(self, localised):
        samples = []
        for angle in np.arange(4)*np.pi/8:
            c, s = np.cos(angle), np.sin(angle)
            samples.append(self.spread(self.occupied @ [[c, -s], [s, c]]))
        # Extract the constant and fourth harmonic from direct measurements.
        expected = np.mean(samples) - np.hypot(
            (samples[0] - samples[2])/2, (samples[1] - samples[3])/2)
        self.assertLess(expected, samples[0] - 1)
        self.assertAlmostEqual(self.spread(localised), expected, places=10)
        overlap = self.mol.intor_symmetric('int1e_ovlp')
        np.testing.assert_allclose(localised.T @ overlap @ localised,
                                   np.eye(2), atol=1e-11)
        np.testing.assert_allclose(localised @ localised.T,
                                   self.occupied @ self.occupied.T, atol=1e-11)

    def test_stationary_pair_default_guess(self):
        # The near-stationary atomic guess must not be replaced by a
        # perturbation of the original delocalised pair.
        localizer = lo.Boys(self.mol, self.occupied)
        callbacks = []
        localised = localizer.kernel(callback=lambda env:
                                    callbacks.append(env['imacro']))
        self.check_minimum(localised)
        self.assertTrue(callbacks)

    def test_stationary_pair_explicit_guess(self):
        localizer = lo.Boys(self.mol, self.occupied)
        self.check_minimum(localizer.kernel(self.occupied))


class StationarySubspace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mol = gto.M(atom='H 0 0 0', spin=1, basis='cc-pvdz', verbose=0)
        cls.overlap = cls.mol.intor_symmetric('int1e_ovlp')
        cls.position = cls.mol.intor_symmetric('int1e_r', comp=3)
        cls.radius_sq = cls.mol.intor_symmetric('int1e_r2')
        ao = lo.orth.schmidt(cls.overlap)
        # Select one even orbital and the odd 2p triplet in this basis.
        cls.sp = ao[:, [0, 2, 3, 4]]

    def spread(self, orbitals):
        centres = np.einsum('pi,xpq,qi->xi', orbitals, self.position, orbitals)
        return (np.einsum('pi,pq,qi->', orbitals, self.radius_sq, orbitals)
                - np.sum(centres**2))

    def check_localization(self, orbitals, localized):
        n = orbitals.shape[1]
        # By parity and rotational symmetry each dipole only couples s to
        # the matching p orbital, with the same magnitude a. In a rotated
        # basis the sum of squared centres is 4*a**2*(1 - sum_i U[s,i]**4),
        # maximized when the squared weights of s are all 1/n.
        a = np.linalg.norm(np.einsum('p,xpq,q->x',
                                    orbitals[:, 0], self.position, orbitals[:, 1]))
        self.assertGreater(a, .5)
        optimum = self.spread(orbitals) - 4 * a**2 * (1 - 1/n)
        self.assertAlmostEqual(self.spread(localized), optimum, places=8)
        np.testing.assert_allclose(localized.T @ self.overlap @ localized,
                                   np.eye(n), rtol=0, atol=1e-11)
        np.testing.assert_allclose(localized @ localized.T,
                                   orbitals @ orbitals.T, rtol=0, atol=1e-11)

    def test_stationary_three_orbital_explicit_guess(self):
        orbitals = self.sp[:, :3]
        localizer = lo.Boys(self.mol, orbitals)
        np.testing.assert_allclose(localizer.get_grad(), 0, atol=1e-12)
        localized = localizer.kernel(orbitals)
        self.check_localization(orbitals, localized)
        repeated = lo.Boys(self.mol, orbitals).kernel(orbitals)
        np.testing.assert_allclose(repeated, localized, rtol=0, atol=1e-11)

    def test_stationary_four_orbital_configured_guess(self):
        orbitals = self.sp
        localizer = lo.Boys(self.mol, orbitals).set(init_guess=None)
        np.testing.assert_allclose(localizer.get_grad(), 0, atol=1e-12)
        self.check_localization(orbitals, localizer.kernel())

    def test_already_localized(self):
        orbitals = self.sp[:, :3]
        u = np.array([[1, 1, 1], [np.sqrt(1.5), -np.sqrt(1.5), 0],
                      [np.sqrt(.5), np.sqrt(.5), -np.sqrt(2)]]) / np.sqrt(3)
        localizer = lo.Boys(self.mol, orbitals @ u)
        np.testing.assert_array_equal(localizer.get_init_guess(None), np.eye(3))
        self.check_localization(orbitals, localizer.kernel(orbitals @ u))

    def test_flat_p_subspace(self):
        orbitals = self.sp[:, 1:]
        localizer = lo.Boys(self.mol, orbitals)
        np.testing.assert_array_equal(localizer.get_init_guess(None), np.eye(3))
        np.testing.assert_array_equal(localizer.kernel(orbitals), orbitals)


if __name__ == "__main__":
    print("Full Tests for Boys")
    unittest.main()

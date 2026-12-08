# Copyright 2014-2026 The PySCF Developers. All Rights Reserved.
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
# Author: Ning-Yuan Chen <cny003@outlook.com>
#         Alexander Sokolov <alexander.y.sokolov@gmail.com>
#
import unittest
import numpy as np
from pyscf import gto
from pyscf import scf
from pyscf import adc
from pyscf.adc import uadc_ea, uadc_ee, uadc_ip, uadc_ip_cvs

def setUpModule():
    global mol, mf, myadc
    r = 0.969286393
    mol = gto.Mole()
    mol.atom = [['O', (0., 0., -r/2)], ['H', (0., 0., r/2)]]
    mol.basis = {'O': 'aug-cc-pvdz', 'H': 'aug-cc-pvdz'}
    mol.verbose = 0
    mol.symmetry = 'c2v'
    mol.spin = 1
    mol.build()
    mf = scf.UHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    myadc = adc.ADC(mf)
    myadc.max_cycle = 200

def tearDownModule():
    global mol, mf, myadc
    del mol, mf, myadc

def transition_dipole(dm_a, dm_b):
    # electronic transition dipole in the AO basis
    r_int = mol.intor('int1e_r', comp=3)
    dm_ao_a = np.einsum('pi,ij,qj->pq', mf.mo_coeff[0], dm_a, mf.mo_coeff[0].conj())
    dm_ao_b = np.einsum('pi,ij,qj->pq', mf.mo_coeff[1], dm_b, mf.mo_coeff[1].conj())
    return np.einsum('xpq,pq->x', r_int, dm_ao_a + dm_ao_b)

def transition_momentum(dm_a, dm_b):
    # electronic transition momentum in the AO basis, velocity counterpart of the dipole
    p_int = mol.intor('int1e_ipovlp', comp=3)
    dm_ao_a = np.einsum('pi,ij,qj->pq', mf.mo_coeff[0], dm_a, mf.mo_coeff[0].conj())
    dm_ao_b = np.einsum('pi,ij,qj->pq', mf.mo_coeff[1], dm_b, mf.mo_coeff[1].conj())
    return np.einsum('xpq,pq->x', p_int, dm_ao_a + dm_ao_b)

class KnownValues(unittest.TestCase):

    def check(self, method_type, module, ncvs, method):
        myadc.method_type = method_type
        myadc.method = method
        myadc.ncvs = ncvs
        myadc.approx_trans_moments = False
        _, U, _, _ = myadc.kernel(nroots=3)
        dm_a, dm_b = myadc.make_rdm1()
        for i in range(3):
            pivot = np.argmax(np.abs(U[:, i]))
            U[:, i] *= np.sign(U[pivot, i])
        strength = interference = 0.0
        for i in range(3):
            gii = module.make_rdm1_eigenvectors(myadc, U[:, i], U[:, i])
            np.testing.assert_allclose(gii[0], dm_a[i], atol=1e-10)
            np.testing.assert_allclose(gii[1], dm_b[i], atol=1e-10)
            for j in range(i + 1, 3):
                gij = module.make_rdm1_eigenvectors(myadc, U[:, i], U[:, j])
                gji = module.make_rdm1_eigenvectors(myadc, U[:, j], U[:, i])
                np.testing.assert_allclose(gji[0], gij[0].T, atol=1e-12)
                np.testing.assert_allclose(gji[1], gij[1].T, atol=1e-12)
                mu = transition_dipole(*gij)
                np.testing.assert_allclose(mu, transition_dipole(*gji), atol=1e-12)
                self.assertAlmostEqual(np.trace(gij[0]) + np.trace(gij[1]), 0, 10)
                strength += np.dot(mu, mu)
                interference += np.dot(mu, transition_momentum(*gij))
        return strength, interference

    def test_ee_adc2(self):
        strength, interference = self.check('ee', uadc_ee, None, 'adc(2)')
        self.assertAlmostEqual(strength, 0.166769126, 6)
        self.assertAlmostEqual(interference, -0.041937894240, 6)

    def test_ee_adc2x(self):
        strength, interference = self.check('ee', uadc_ee, None, 'adc(2)-x')
        self.assertAlmostEqual(strength, 0.067230669, 6)
        self.assertAlmostEqual(interference, -0.015973070639, 6)

    def test_ee_adc3(self):
        strength, interference = self.check('ee', uadc_ee, None, 'adc(3)')
        self.assertAlmostEqual(strength, 0.021375957, 6)
        self.assertAlmostEqual(interference, -0.004410479161, 6)

    def test_ip_adc2(self):
        strength, interference = self.check('ip', uadc_ip, None, 'adc(2)')
        self.assertAlmostEqual(strength, 0.024196401, 6)
        self.assertAlmostEqual(interference, -0.005881919375, 6)

    def test_ip_adc2x(self):
        strength, interference = self.check('ip', uadc_ip, None, 'adc(2)-x')
        self.assertAlmostEqual(strength, 0.004797894, 6)
        self.assertAlmostEqual(interference, -0.000237649388, 6)

    def test_ip_adc3(self):
        strength, interference = self.check('ip', uadc_ip, None, 'adc(3)')
        self.assertAlmostEqual(strength, 0.004335522, 6)
        self.assertAlmostEqual(interference, -0.000187070940, 6)

    def test_ea_adc2(self):
        strength, interference = self.check('ea', uadc_ea, None, 'adc(2)')
        self.assertAlmostEqual(strength, 0.397057599, 6)
        self.assertAlmostEqual(interference, -0.045883521121, 6)

    def test_ea_adc2x(self):
        strength, interference = self.check('ea', uadc_ea, None, 'adc(2)-x')
        self.assertAlmostEqual(strength, 0.208462441, 6)
        self.assertAlmostEqual(interference, -0.028948824944, 6)

    def test_ea_adc3(self):
        strength, interference = self.check('ea', uadc_ea, None, 'adc(3)')
        self.assertAlmostEqual(strength, 0.320227915, 6)
        self.assertAlmostEqual(interference, -0.034877243212, 6)

    def test_ip_cvs_adc2(self):
        strength, interference = self.check('ip', uadc_ip_cvs, 1, 'adc(2)')
        self.assertAlmostEqual(strength, 0.006114590, 6)
        self.assertAlmostEqual(interference, -0.003170523634, 6)

    def test_ip_cvs_adc2x(self):
        strength, interference = self.check('ip', uadc_ip_cvs, 1, 'adc(2)-x')
        self.assertAlmostEqual(strength, 0.000827629, 6)
        self.assertAlmostEqual(interference, -0.000153655921, 6)

    def test_ip_cvs_adc3(self):
        strength, interference = self.check('ip', uadc_ip_cvs, 1, 'adc(3)')
        self.assertAlmostEqual(strength, 0.001577803, 6)
        self.assertAlmostEqual(interference, -0.000188086937, 6)

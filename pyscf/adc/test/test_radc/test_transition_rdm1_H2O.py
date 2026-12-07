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
import math
from pyscf import gto
from pyscf import scf
from pyscf import adc
from pyscf.adc import radc_ea, radc_ee, radc_ip, radc_ip_cvs

def setUpModule():
    global mol, mf, myadc
    r = 0.957492
    x = r * math.sin(104.468205 * math.pi/(2 * 180.0))
    y = r * math.cos(104.468205 * math.pi/(2 * 180.0))
    mol = gto.Mole()
    mol.atom = [
        ['O', (0., 0.    , 0)],
        ['H', (0., -x, y)],
        ['H', (0., x , y)],]
    mol.basis = {'H': 'cc-pVDZ',
                 'O': 'cc-pVDZ',}
    mol.verbose = 0
    mol.build()

    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    myadc = adc.ADC(mf)
    myadc.conv_tol = 1e-12
    myadc.tol_residual = 1e-6

def tearDownModule():
    global mol, mf, myadc
    del mol, mf, myadc

def transition_dipole(dm):
    # electronic transition dipole in the AO basis
    r_int = mol.intor('int1e_r', comp=3)
    dm_ao = np.einsum('pi,ij,qj->pq', mf.mo_coeff, dm, mf.mo_coeff.conj())
    return np.einsum('xpq,pq->x', r_int, dm_ao)

class KnownValues(unittest.TestCase):

    def check(self, method_type, module, method, trace_places=10, ncvs=None):
        myadc.method_type = method_type
        myadc.method = method
        myadc.ncvs = ncvs
        myadc.approx_trans_moments = False
        _, U, _, _ = myadc.kernel(nroots=3)
        dm = myadc.make_rdm1()
        strength = 0.0
        for i in range(3):
            gii = module.make_rdm1_eigenvectors(myadc, U[:, i], U[:, i])
            np.testing.assert_allclose(gii, dm[i], atol=1e-10)
            for j in range(i + 1, 3):
                gij = module.make_rdm1_eigenvectors(myadc, U[:, i], U[:, j])
                gji = module.make_rdm1_eigenvectors(myadc, U[:, j], U[:, i])
                np.testing.assert_allclose(gji, gij.T, atol=1e-12)
                mu = transition_dipole(gij)
                np.testing.assert_allclose(mu, transition_dipole(gji), atol=1e-12)
                if trace_places is not None:
                    self.assertAlmostEqual(np.trace(gij), 0, trace_places)
                strength += np.dot(mu, mu)
        return strength

    def test_ip_adc2(self):
        self.assertAlmostEqual(self.check('ip', radc_ip, 'adc(2)'), 0.026196934, 6)

    def test_ip_adc2x(self):
        self.assertAlmostEqual(self.check('ip', radc_ip, 'adc(2)-x'), 0.025230965, 6)

    def test_ip_adc3(self):
        self.assertAlmostEqual(self.check('ip', radc_ip, 'adc(3)'), 0.028798987, 6)

    def test_ea_adc2(self):
        self.assertAlmostEqual(self.check('ea', radc_ea, 'adc(2)', 7), 3.554515777, 6)

    def test_ea_adc2x(self):
        self.assertAlmostEqual(self.check('ea', radc_ea, 'adc(2)-x', 7), 2.995776322, 6)

    def test_ea_adc3(self):
        self.assertAlmostEqual(self.check('ea', radc_ea, 'adc(3)', 7), 3.121341098, 6)

    def test_ee_adc2(self):
        self.assertAlmostEqual(self.check('ee', radc_ee, 'adc(2)'), 3.301508342, 6)

    def test_ee_adc2x(self):
        self.assertAlmostEqual(self.check('ee', radc_ee, 'adc(2)-x'), 3.090850259, 6)

    def test_ee_adc3(self):
        self.assertAlmostEqual(self.check('ee', radc_ee, 'adc(3)'), 2.903112382, 6)

    def test_cvs_adc2(self):
        self.assertAlmostEqual(self.check('ip', radc_ip_cvs, 'adc(2)', None, 1), 0.241580530, 6)

    def test_cvs_adc2x(self):
        self.assertAlmostEqual(self.check('ip', radc_ip_cvs, 'adc(2)-x', None, 1), 0.020354005, 6)

    def test_cvs_adc3(self):
        self.assertAlmostEqual(self.check('ip', radc_ip_cvs, 'adc(3)', None, 1), 0.024875069, 6)

if __name__ == "__main__":
    print("Transition 1-RDM for different ADC methods for water molecule")
    unittest.main()

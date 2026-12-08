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

def transition_momentum(dm):
    # electronic transition momentum in the AO basis, velocity counterpart of the dipole
    p_int = mol.intor('int1e_ipovlp', comp=3)
    dm_ao = np.einsum('pi,ij,qj->pq', mf.mo_coeff, dm, mf.mo_coeff.conj())
    return np.einsum('xpq,pq->x', p_int, dm_ao)

class KnownValues(unittest.TestCase):

    def check(self, method_type, module, method, trace_places=10, ncvs=None):
        myadc.method_type = method_type
        myadc.method = method
        myadc.ncvs = ncvs
        myadc.approx_trans_moments = False
        E, U, _, _ = myadc.kernel(nroots=3)
        # Use a deterministic configuration-space basis for exactly degenerate states.
        for i in range(2):
            group = [i] + [j for j in range(i + 1, 3)
                           if abs(E[i] - E[j]) < 1e-8]
            if len(group) > 1:
                V = U[:, group]
                projector = V @ np.linalg.pinv(V)
                cols = np.argsort(np.diag(projector))[-len(group):]
                U[:, group], _ = np.linalg.qr(projector[:, cols])
        myadc.U = U
        dm = myadc.make_rdm1()
        for i in range(3):
            pivot = np.argmax(np.abs(U[:, i]))
            U[:, i] *= np.sign(U[pivot, i])
        strength = interference = 0.0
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
                interference += np.dot(mu, transition_momentum(gij))
        return strength, interference

    def test_ip_adc2(self):
        strength, interference = self.check('ip', radc_ip, 'adc(2)')
        self.assertAlmostEqual(strength, 0.026196934, 6)
        self.assertAlmostEqual(interference, -0.006828085194, 6)

    def test_ip_adc2x(self):
        strength, interference = self.check('ip', radc_ip, 'adc(2)-x')
        self.assertAlmostEqual(strength, 0.025230965, 6)
        self.assertAlmostEqual(interference, -0.005622791162, 6)

    def test_ip_adc3(self):
        strength, interference = self.check('ip', radc_ip, 'adc(3)')
        self.assertAlmostEqual(strength, 0.028798987, 6)
        self.assertAlmostEqual(interference, -0.005406672625, 6)

    def test_ea_adc2(self):
        strength, interference = self.check('ea', radc_ea, 'adc(2)', 7)
        self.assertAlmostEqual(strength, 3.554515777, 6)
        self.assertAlmostEqual(interference, -0.603682471436, 6)

    def test_ea_adc2x(self):
        strength, interference = self.check('ea', radc_ea, 'adc(2)-x', 7)
        self.assertAlmostEqual(strength, 2.995776322, 6)
        self.assertAlmostEqual(interference, -0.458913533447, 6)

    def test_ea_adc3(self):
        strength, interference = self.check('ea', radc_ea, 'adc(3)', 7)
        self.assertAlmostEqual(strength, 3.121341098, 6)
        self.assertAlmostEqual(interference, -0.469612631369, 6)

    def test_ee_adc2(self):
        strength, interference = self.check('ee', radc_ee, 'adc(2)')
        self.assertAlmostEqual(strength, 3.301508342, 6)
        self.assertAlmostEqual(interference, -0.374634029478, 6)

    def test_ee_adc2x(self):
        strength, interference = self.check('ee', radc_ee, 'adc(2)-x')
        self.assertAlmostEqual(strength, 3.090850259, 6)
        self.assertAlmostEqual(interference, -0.359318772742, 6)

    def test_ee_adc3(self):
        strength, interference = self.check('ee', radc_ee, 'adc(3)')
        self.assertAlmostEqual(strength, 2.903112382, 6)
        self.assertAlmostEqual(interference, -0.341806318905, 6)

    def test_cvs_adc2(self):
        strength, interference = self.check('ip', radc_ip_cvs, 'adc(2)', None, 1)
        self.assertAlmostEqual(strength, 1.923825743, 9)
        self.assertAlmostEqual(interference, -0.030100758, 9)

    def test_cvs_adc2x(self):
        strength, interference = self.check('ip', radc_ip_cvs, 'adc(2)-x', None, 1)
        self.assertAlmostEqual(strength, 0.020354005, 6)
        self.assertAlmostEqual(interference, -0.017359598851, 6)

    def test_cvs_adc3(self):
        strength, interference = self.check('ip', radc_ip_cvs, 'adc(3)', None, 1)
        self.assertAlmostEqual(strength, 0.024875069, 6)
        self.assertAlmostEqual(interference, -0.020299854592, 6)

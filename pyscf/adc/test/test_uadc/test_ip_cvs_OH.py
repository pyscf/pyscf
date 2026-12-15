# Copyright 2014-2019 The PySCF Developers. All Rights Reserved.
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
# Author: Samragni Banerjee <samragnibanerjee4@gmail.com>
#         Ning-Yuan Chen <cny003@outlook.com>
#         Alexander Sokolov <alexander.y.sokolov@gmail.com>
#

import unittest
import numpy as np
from pyscf import gto
from pyscf import scf
from pyscf import adc

def setUpModule():
    global mol, mf, myadc, myadc_fr
    r = 0.969286393
    mol = gto.Mole()
    mol.atom = [
        ['O', (0., 0.    , -r/2   )],
        ['H', (0., 0.    ,  r/2)],]
    mol.basis = {'O':'aug-cc-pvdz',
                 'H':'aug-cc-pvdz'}
    mol.verbose = 0
    mol.symmetry = False
    mol.spin  = 1
    mol.build()
    mf = scf.UHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    myadc = adc.ADC(mf)
    myadc_fr = adc.ADC(mf,frozen=([15],[15]))

def tearDownModule():
    global mol, mf, myadc, myadc_fr
    del mol, mf, myadc, myadc_fr

def rdms_test(dm_a,dm_b):
    r2_int = mol.intor('int1e_r2')
    dm_ao_a = np.einsum('pi,ij,qj->pq', mf.mo_coeff[0], dm_a, mf.mo_coeff[0].conj())
    dm_ao_b = np.einsum('pi,ij,qj->pq', mf.mo_coeff[1], dm_b, mf.mo_coeff[1].conj())
    r2 = np.einsum('pq,pq->',r2_int,dm_ao_a+dm_ao_b)
    return r2

class KnownValues(unittest.TestCase):

    def test_ip_adc2(self):

        myadc.ncvs = 1
        myadc.method = "adc(2)"
        myadc.method_type = "ip"
        e, t_amp1, t_amp2 = myadc.kernel_gs()
        self.assertAlmostEqual(e, -0.16402828164387906, 6)

        dm1_gs = myadc.make_ref_rdm1()
        r2_gs = rdms_test(dm1_gs[0],dm1_gs[1])
        self.assertAlmostEqual(r2_gs, 21.1154371085837, 6)

        e,v,p,x = myadc.kernel(nroots=3)

        self.assertAlmostEqual(e[0], 19.94886897889140, 6)
        self.assertAlmostEqual(e[1], 20.00065270524671, 6)
        self.assertAlmostEqual(e[2], 21.15964585685805, 6)

        self.assertAlmostEqual(p[0], 0.7767388496369397, 6)
        self.assertAlmostEqual(p[1], 0.7781586565785177, 6)
        self.assertAlmostEqual(p[2], 0.00000004371982, 6)

        dm1_exc = np.array(myadc.make_rdm1())
        self.assertAlmostEqual(rdms_test(dm1_exc[0][0],dm1_exc[1][0]), 17.31349304037764, 6)
        self.assertAlmostEqual(rdms_test(dm1_exc[0][1],dm1_exc[1][1]), 17.315726939806314, 6)
        self.assertAlmostEqual(rdms_test(dm1_exc[0][2],dm1_exc[1][2]), 56.81138915062782, 6)

    def test_ip_adc2x(self):

        myadc.ncvs = 1
        myadc.method = "adc(2)-x"
        myadc.method_type = "ip"
        e, t_amp1, t_amp2 = myadc.kernel_gs()
        self.assertAlmostEqual(e, -0.16402828164387906, 6)

        dm1_gs = myadc.make_ref_rdm1()
        r2_gs = rdms_test(dm1_gs[0],dm1_gs[1])
        self.assertAlmostEqual(r2_gs, 21.1154371085837, 6)

        e,v,p,x = myadc.kernel(nroots=3)

        self.assertAlmostEqual(e[0], 19.97858926911032, 6)
        self.assertAlmostEqual(e[1], 20.02485253967649, 6)
        self.assertAlmostEqual(e[2], 20.51382057069969, 6)

        self.assertAlmostEqual(p[0], 0.79694705687688, 6)
        self.assertAlmostEqual(p[1], 0.78942190965820, 6)
        self.assertAlmostEqual(p[2], 0.00825541597069, 6)

        dm1_exc = np.array(myadc.make_rdm1())
        self.assertAlmostEqual(rdms_test(dm1_exc[0][0],dm1_exc[1][0]), 17.536125338995134, 6)
        self.assertAlmostEqual(rdms_test(dm1_exc[0][1],dm1_exc[1][1]), 17.55441571340863, 6)
        self.assertAlmostEqual(rdms_test(dm1_exc[0][2],dm1_exc[1][2]), 19.19702233064829, 6)

    def test_ip_adc3(self):

        myadc.ncvs = 1
        myadc.method = "adc(3)"
        myadc.method_type = "ip"
        e, t_amp1, t_amp2 = myadc.kernel_gs()
        self.assertAlmostEqual(e, -0.17616203329072194, 6)

        dm1_gs = myadc.make_ref_rdm1()
        r2_gs = rdms_test(dm1_gs[0],dm1_gs[1])
        self.assertAlmostEqual(r2_gs, 21.380752778356584, 6)

        e,v,p,x = myadc.kernel(nroots=3)

        self.assertAlmostEqual(e[0], 20.19831674615190, 6)
        self.assertAlmostEqual(e[1], 20.23682912597306, 6)
        self.assertAlmostEqual(e[2], 20.51828465422586, 6)

        self.assertAlmostEqual(p[0], 0.83426641906575, 6)
        self.assertAlmostEqual(p[1], 0.80657545189575, 6)
        self.assertAlmostEqual(p[2], 0.02836825280158, 6)

        dm1_exc = np.array(myadc.make_rdm1())
        self.assertAlmostEqual(rdms_test(dm1_exc[0][0],dm1_exc[1][0]), 17.85494388253377, 6)
        self.assertAlmostEqual(rdms_test(dm1_exc[0][1],dm1_exc[1][1]), 17.89822924610768, 6)
        self.assertAlmostEqual(rdms_test(dm1_exc[0][2],dm1_exc[1][2]), 19.168934650866436, 6)

    def test_ip_adc3_frozen(self):

        myadc_fr.ncvs = 1
        myadc_fr.method = "adc(3)"
        myadc_fr.method_type = "ip"
        e, t_amp1, t_amp2 = myadc_fr.kernel_gs()
        self.assertAlmostEqual(e, -0.16792078666447308, 6)

        dm1_gs = myadc_fr.make_ref_rdm1()
        r2_gs = rdms_test(dm1_gs[0],dm1_gs[1])
        self.assertAlmostEqual(r2_gs, 21.364663013815875, 6)

        e,v,p,x = myadc_fr.kernel(nroots=3)

        self.assertAlmostEqual(e[0], 20.19413246113453, 6)
        self.assertAlmostEqual(e[1], 20.23288907174793, 6)
        self.assertAlmostEqual(e[2], 20.51815035202590, 6)

        self.assertAlmostEqual(p[0], 0.834813473218549, 6)
        self.assertAlmostEqual(p[1], 0.807871829596883, 6)
        self.assertAlmostEqual(p[2], 0.027617291691434, 6)

        dm1_exc = np.array(myadc_fr.make_rdm1())
        self.assertAlmostEqual(rdms_test(dm1_exc[0][0],dm1_exc[1][0]), 17.846133077885067, 6)
        self.assertAlmostEqual(rdms_test(dm1_exc[0][1],dm1_exc[1][1]), 17.888310817598363, 6)
        self.assertAlmostEqual(rdms_test(dm1_exc[0][2],dm1_exc[1][2]), 19.169846463332693, 6)

if __name__ == "__main__":
    print("IP calculations for different ADC methods for open-shell molecule")
    unittest.main()

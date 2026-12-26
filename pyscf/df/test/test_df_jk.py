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
# Author: Qiming Sun <osirpt.sun@gmail.com>
#

import unittest
import numpy
import scipy.linalg
from pyscf import lib
from pyscf import gto
from pyscf import scf
from pyscf import df
from pyscf.df import df_jk

def setUpModule():
    global mol, symol
    mol = gto.M(
        verbose = 5,
        output = '/dev/null',
        atom = '''
            O     0    0        0
            H     0    -0.757   0.587
            H     0    0.757    0.587''',
        basis = 'cc-pvdz',
    )
    symol = gto.M(
        verbose = 5,
        output = '/dev/null',
        atom = '''
            O     0    0        0
            H     0    -0.757   0.587
            H     0    0.757    0.587''',
        basis = 'cc-pvdz',
        symmetry = 1,
    )

def tearDownModule():
    global mol, symol
    mol.stdout.close()
    symol.stdout.close()
    del mol, symol


class KnownValues(unittest.TestCase):
    def test_rhf(self):
        mf = scf.density_fit(scf.RHF(mol), auxbasis='weigend')
        self.assertAlmostEqual(mf.scf(), -76.025936299702536, 8)
        self.assertTrue(mf._eri is None)

    def test_uhf(self):
        mf = scf.density_fit(scf.UHF(mol), auxbasis='weigend')
        self.assertAlmostEqual(mf.scf(), -76.025936299702536, 8)

    def test_uhf_cart(self):
        pmol = mol.copy()
        pmol.cart = True
        mf = scf.density_fit(scf.UHF(pmol), auxbasis='weigend')
        self.assertAlmostEqual(mf.scf(), -76.026760700636046, 8)

    def test_rohf(self):
        pmol = mol.copy()
        pmol.charge = 1
        pmol.spin = 1
        pmol.build(False, False)
        mf = scf.density_fit(scf.ROHF(pmol), auxbasis='weigend')
        self.assertAlmostEqual(mf.scf(), -75.626515724371814, 8)

    def test_dhf(self):
        pmol = mol.copy()
        pmol.build(False, False)
        mf = scf.density_fit(scf.DHF(pmol), auxbasis='weigend')
        mf.conv_tol = 1e-10
        self.assertAlmostEqual(mf.scf(), -76.080738677021458, 8)

    def test_rhf_symm(self):
        mf = scf.density_fit(scf.RHF(symol), auxbasis='weigend')
        self.assertAlmostEqual(mf.scf(), -76.025936299702536, 8)

    def test_uhf_symm(self):
        mf = scf.density_fit(scf.UHF(symol), auxbasis='weigend')
        self.assertAlmostEqual(mf.scf(), -76.025936299702536, 8)

    def test_rohf_symm(self):
        pmol = mol.copy()
        pmol.charge = 1
        pmol.spin = 1
        pmol.symmetry = 1
        pmol.build(False, False)
        mf = scf.density_fit(scf.ROHF(pmol), auxbasis='weigend')
        self.assertAlmostEqual(mf.scf(), -75.626515724371814, 8)

    def test_rhf_veff(self):
        nao = mol.nao_nr()
        numpy.random.seed(1)
        dm = numpy.random.random((2,nao,nao))
        mf = scf.density_fit(scf.RHF(mol), auxbasis='weigend')
        vhf1 = mf.get_veff(mol, dm, hermi=0)
        naux = mf._cderi.shape[0]
        cderi = numpy.empty((naux,nao,nao))
        for i in range(naux):
            cderi[i] = lib.unpack_tril(mf._cderi[i])
        vj0 = []
        vk0 = []
        for dmi in dm:
            v1 = numpy.einsum('kij,ij->k', cderi, dmi)
            vj0.append(numpy.einsum('kij,k->ij', cderi, v1))
            v1 = numpy.einsum('pij,jk->pki', cderi, dmi.T)
            vk0.append(numpy.einsum('pki,pkj->ij', cderi, v1))
        vj1, vk1 = df_jk.get_jk(mf.with_df, dm, 0)
        self.assertTrue(numpy.allclose(vj0, vj1))
        self.assertTrue(numpy.allclose(numpy.array(vk0), vk1))
        vhf0 = vj1 - vk1 * .5
        self.assertTrue(numpy.allclose(vhf0, vhf1))

    def test_uhf_veff(self):
        mf = scf.density_fit(scf.UHF(mol), auxbasis='weigend')
        nao = mol.nao_nr()
        numpy.random.seed(1)
        dm = numpy.random.random((2,4,nao,nao))
        vhf = mf.get_veff(mol, dm, hermi=0)
        self.assertAlmostEqual(numpy.linalg.norm(vhf), 413.82341595365853, 9)

    def test_assign_cderi(self):
        nao = mol.nao_nr()
        w, u = scipy.linalg.eigh(mol.intor('int2e_sph', aosym='s4'))
        idx = w > 1e-9

        mf = scf.density_fit(scf.UHF(mol), auxbasis='weigend')
        mf._cderi = (u[:,idx] * numpy.sqrt(w[idx])).T.copy()
        self.assertAlmostEqual(mf.kernel(), -76.026765673110447, 8)

    def test_nr_get_jk(self):
        numpy.random.seed(1)
        mf = scf.RHF(mol).density_fit(auxbasis='weigend')
        nao = mol.nao_nr()
        dms = numpy.random.random((2,nao,nao))

        vj, vk = mf.get_jk(mol, dms, hermi=0)
        self.assertAlmostEqual(lib.fp(vj), -194.15910890730066, 9)
        self.assertAlmostEqual(lib.fp(vk), -46.365071587653517, 9)
        vj = mf.get_j(mol, dms, hermi=0)
        self.assertAlmostEqual(lib.fp(vj), -194.15910890730066, 9)
        vk = mf.get_k(mol, dms, hermi=0)
        self.assertAlmostEqual(lib.fp(vk), -46.365071587653517, 9)

        mf.with_df = None
        vj, vk = mf.get_jk(mol, dms, hermi=0)
        self.assertAlmostEqual(lib.fp(vj), -194.08878302990749, 9)
        self.assertAlmostEqual(lib.fp(vk), -46.530782983591152, 9)
        vj = mf.get_j(mol, dms, hermi=0)
        self.assertAlmostEqual(lib.fp(vj), -194.08878302990749, 9)
        vk = mf.get_k(mol, dms, hermi=0)
        self.assertAlmostEqual(lib.fp(vk), -46.530782983591152, 9)

    def test_r_get_jk(self):
        numpy.random.seed(1)
        dfobj = df.df.DF4C(mol)
        n2c = mol.nao_2c()
        n4c = n2c * 2
        dms = numpy.random.random((2,n4c,n4c))
        vj, vk = dfobj.get_jk(dms, hermi=0)
        self.assertAlmostEqual(lib.fp(vj), 12.961687328405461+55.686811159338134j, 9)
        self.assertAlmostEqual(lib.fp(vk), 41.984238099875462+12.870888901217896j, 9)

    def test_df_jk_density_fit(self):
        mf = scf.RHF(mol).density_fit()
        mf.with_df = None
        mf = mf.density_fit()
        self.assertTrue(mf.with_df is not None)

        mf = mf.newton().density_fit(auxbasis='sto3g')
        self.assertEqual(mf.with_df.auxbasis, 'sto3g')

    def test_get_j(self):
        numpy.random.seed(1)
        nao = mol.nao_nr()
        dms = numpy.random.random((2,nao,nao))

        mf = scf.RHF(mol).density_fit(auxbasis='weigend')
        vj0 = mf.get_j(mol, dms)
        vj1 = mf.get_jk(mol, dms)[0]
        self.assertAlmostEqual(abs(vj0-vj1).max(), 0, 12)
        self.assertAlmostEqual(lib.fp(vj0), -194.15910890730052, 9)

    def test_hermi2_real_and_complex(self):
        numpy.random.seed(2)
        nao = mol.nao_nr()
        a = numpy.random.random((3, nao, nao))
        dm_real = a - a.transpose(0, 2, 1)
        mf = scf.RHF(mol).density_fit(auxbasis='weigend')
        mf.with_df.blockdim = 16
        vj0 = mf.get_j(mol, dm_real, hermi=2)
        self.assertIsNone(mf.with_df._cderi)
        self.assertEqual(vj0.shape, dm_real.shape)
        self.assertEqual(vj0.dtype, numpy.float64)
        self.assertEqual(abs(vj0).max(), 0)
        vj1, vk1 = mf.get_jk(mol, dm_real, hermi=2)
        vj_ref, vk_ref = mf.get_jk(mol, dm_real, hermi=0)
        self.assertEqual(vj1.shape, dm_real.shape)
        self.assertEqual(vj1.dtype, numpy.float64)
        self.assertEqual(abs(vj1).max(), 0)
        self.assertAlmostEqual(abs(vj_ref).max(), 0, 12)
        self.assertAlmostEqual(abs(vk1 - vk_ref).max(), 0, 12)
        vj2 = mf.get_j(mol, dm_real, hermi=2)
        self.assertEqual(vj2.shape, dm_real.shape)
        self.assertEqual(vj2.dtype, numpy.float64)
        self.assertEqual(abs(vj2).max(), 0)

        b = numpy.random.random((2, nao, nao))
        dm_cplx = (a[:2] - a[:2].transpose(0, 2, 1)) + 1j * (b + b.transpose(0, 2, 1))
        vj_c, vk_c = mf.get_jk(mol, dm_cplx, hermi=2)
        vj_c_ref, vk_c_ref = mf.get_jk(mol, dm_cplx, hermi=0)
        self.assertGreater(abs(vj_c.imag).max(), 1e-2)
        self.assertAlmostEqual(abs(vj_c - vj_c_ref).max(), 0, 12)
        self.assertAlmostEqual(abs(vk_c - vk_c_ref).max(), 0, 12)

    def test_get_jk_first_order_dm(self):
        # dm = mo1 occ_coeff^T + occ_coeff mo1^T, tagged by the CPHF solver
        numpy.random.seed(1)
        nao = mol.nao_nr()
        occ_coeff = [numpy.random.random((nao,5)), numpy.random.random((nao,3)),
                     numpy.zeros((nao,0))]
        mo1 = [numpy.random.random((2,)+c.shape) for c in occ_coeff]
        dms = numpy.array([x.dot(c.T) + c.dot(x.T)
                           for mo1s, c in zip(mo1, occ_coeff) for x in mo1s])
        tagged = lib.tag_array(dms, mo1=mo1, occ_coeff=occ_coeff)

        mf = scf.RHF(mol).density_fit(auxbasis='weigend')
        for omega in (None, .3):
            vj0, vk0 = mf.get_jk(mol, dms, hermi=1, omega=omega)
            vj1, vk1 = mf.get_jk(mol, tagged, hermi=1, omega=omega)
            self.assertAlmostEqual(abs(vj0-vj1).max(), 0, 9)
            self.assertAlmostEqual(abs(vk0-vk1).max(), 0, 9)

        # Without half transformation, the tagged orbitals are not used
        wrong = lib.tag_array(dms, mo1=[x*2 for x in mo1], occ_coeff=occ_coeff)
        with lib.temporary_env(mf.with_df, half_transform_mo1=False):
            for omega in (None, .3):
                vk0 = mf.get_jk(mol, dms, hermi=1, omega=omega)[1]
                vk1 = mf.get_jk(mol, wrong, hermi=1, omega=omega)[1]
                self.assertAlmostEqual(abs(vk0-vk1).max(), 0, 12)

        # Integrals are read in small blocks
        vk0 = mf.get_jk(mol, dms, hermi=1)[1]
        with lib.temporary_env(mf.with_df, max_memory=0):
            vk1 = mf.get_jk(mol, tagged, hermi=1)[1]
        self.assertAlmostEqual(abs(vk0-vk1).max(), 0, 9)

    def test_df_jk_complex_dm(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 1')
        mf = mol.RHF().run()
        dm = mf.make_rdm1() + 0j
        dm[0,:] += .1j
        dm[:,0] -= .1j
        mf.kernel(dm)
        self.assertTrue(mf.mo_coeff.dtype == numpy.complex128)
        dfmf = mf.density_fit()
        self.assertAlmostEqual(dfmf.energy_tot(), -1.0661355663696201, 9)
        self.assertAlmostEqual(dfmf.energy_tot(), mf.e_tot, 3)


if __name__ == "__main__":
    print("Full Tests for df")
    unittest.main()

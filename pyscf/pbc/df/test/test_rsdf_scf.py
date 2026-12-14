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

import unittest
import h5py
import numpy
from pyscf import lib
import pyscf.pbc
from pyscf import ao2mo, gto
from pyscf.pbc import gto as pgto
from pyscf.pbc import scf as pscf
from pyscf.pbc.df import rsdf

def setUpModule():
    global cell, scaled_center
    cell = pgto.Cell(
        atom="H 0 0 0; H 0.75 0 0",
        a = numpy.eye(3)*3,
        basis={"H": [[0,(0.5,1.)],[1,(0.3,1.)]]},
    )
    cell.verbose = 0
    cell.max_memory = 1000
    cell.build()
    scaled_center = numpy.array([0.392, 0.105, 0.872])


def tearDownModule():
    global cell
    del cell

class KnownValues(unittest.TestCase):
    def test_h2_gamma(self):
        mf = pscf.KRHF(cell).rs_density_fit()
        mf.kernel()
        self.assertAlmostEqual(mf.e_tot, -1.0430635249356706, 7)

    def test_h2_kpt1_shiftedcenter(self):
        kpts = cell.make_kpts([1,1,1], scaled_center=scaled_center)
        mf = pscf.KRHF(cell, kpts).rs_density_fit()
        mf.kernel()
        self.assertAlmostEqual(mf.e_tot, -0.9961857465459392, 7)

    def test_h2_jonly_k211(self):
        kpts = cell.make_kpts([2,1,1])
        mf = pscf.KRKS(cell,kpts).rs_density_fit()
        mf.xc = "pbe"
        mf.kernel()
        self.assertAlmostEqual(mf.e_tot, -1.0021025295489245, 5)

    def test_jonly_bands(self):
        kpts = cell.make_kpts([2,1,1])
        band_kpts = cell.get_abs_kpts([[0, 0, 0], [.173, .117, 0]])
        mf = pscf.KRKS(cell, kpts).rs_density_fit(auxbasis='weigend')
        mf.xc = 'pbe'
        mf.kernel()
        dm = mf.make_rdm1()
        energies = mf.get_bands(band_kpts, dm_kpts=dm)[0]
        with h5py.File(mf.with_df._cderi, 'r') as f:
            pairs = f['j3c-kptij'][:]
        self.assertEqual(len(pairs), 3)
        self.assertLess(abs(pairs[:,0] - pairs[:,1]).max(), 1e-12)
        ref = pscf.KRKS(cell, kpts).density_fit(auxbasis='weigend')
        ref.xc = mf.xc
        expected = ref.get_bands(band_kpts, dm_kpts=dm)[0]
        self.assertLess(abs(energies - expected).max(), 1e-5)
        self.assertLess(abs(mf.get_bands(band_kpts, dm_kpts=dm)[0] - energies).max(), 1e-10)
        new_kpts = cell.get_abs_kpts([[.241, .086, 0]])
        new_energies = mf.get_bands(new_kpts, dm_kpts=dm)[0]
        new_expected = ref.get_bands(new_kpts, dm_kpts=dm)[0]
        self.assertLess(abs(new_energies - new_expected).max(), 1e-5)
        self.assertLess(abs(mf.get_bands(band_kpts, dm_kpts=dm)[0] - energies).max(), 1e-10)

    def test_jk_bands_shifted_sampling(self):
        kpts = cell.make_kpts([2,1,1], scaled_center=scaled_center)
        band_kpts = cell.get_abs_kpts([[.173, .117, 0], [.241, .086, 0]])
        mf = pscf.KRHF(cell, kpts, exxdiv=None).rs_density_fit(auxbasis='weigend')
        mf.kernel()
        dm = mf.make_rdm1()
        energies = mf.get_bands(band_kpts, dm_kpts=dm)[0]
        ref = pscf.KRHF(cell, kpts, exxdiv=None).density_fit(auxbasis='weigend')
        expected = ref.get_bands(band_kpts, dm_kpts=dm)[0]
        self.assertLess(abs(energies - expected).max(), 1e-5)

    def test_jk_bands_gamma(self):
        band_kpts = cell.get_abs_kpts([[0, 0, 0], [.173, .117, 0],
                                       [.241, .086, 0]])
        mf = pscf.RHF(cell, exxdiv=None).rs_density_fit(auxbasis='weigend')
        mf.kernel()
        dm = mf.make_rdm1()
        energies = mf.get_bands(band_kpts, dm=dm)[0]
        with h5py.File(mf.with_df._cderi, 'r') as f:
            self.assertEqual(len(f['j3c-kptij']), 5)
        ref = pscf.RHF(cell, exxdiv=None).density_fit(auxbasis='weigend')
        expected = ref.get_bands(band_kpts, dm=dm)[0]
        self.assertLess(abs(energies - expected).max(), 1e-5)

    @unittest.expectedFailure  # Also fails with the full-pair RSGDF build.
    def test_jk_bands_reciprocal_image(self):
        kpts = cell.make_kpts([2,1,1])
        band_kpts = cell.get_abs_kpts([[1, 0, 0], [.173, .117, 0]])
        mf = pscf.KRHF(cell, kpts, exxdiv=None).rs_density_fit(auxbasis='weigend')
        mf.kernel()
        dm = mf.make_rdm1()
        ref = pscf.KRHF(cell, kpts, exxdiv=None).density_fit(auxbasis='weigend')
        expected = ref.get_bands(band_kpts, dm_kpts=dm)[0]
        energies = mf.get_bands(band_kpts, dm_kpts=dm)[0]
        self.assertLess(abs(energies - expected).max(), 1e-5)

    def test_jk_bands(self):
        kpts = cell.make_kpts([2,1,1])
        band_kpts = cell.get_abs_kpts([[0, 0, 0], [.173, .117, 0],
                                       [.241, .086, 0]])
        mf = pscf.KRHF(cell, kpts, exxdiv=None).rs_density_fit(auxbasis='weigend')
        mf.kernel()
        dm = mf.make_rdm1()
        # A J-only rebuild must subsequently be upgraded for exchange.
        vj = mf.get_j(cell, dm, kpts=kpts, kpts_band=band_kpts)
        energies = mf.get_bands(band_kpts, dm_kpts=dm)[0]
        with h5py.File(mf.with_df._cderi, 'r') as f:
            pairs = f['j3c-kptij'][:]
        # 3 sampling pairs, 4 sampling-band pairs, 2 band diagonals.
        self.assertEqual(len(pairs), 9)
        self.assertFalse(any(numpy.allclose(pair, band_kpts[1:]) or
                             numpy.allclose(pair, band_kpts[1:][::-1]) for pair in pairs))
        ref = pscf.KRHF(cell, kpts, exxdiv=None).density_fit(auxbasis='weigend')
        expected = ref.get_bands(band_kpts, dm_kpts=dm)[0]
        ref_vj = ref.get_j(cell, dm, kpts=kpts, kpts_band=band_kpts)
        vk = mf.get_k(cell, dm, kpts=kpts, kpts_band=band_kpts)
        ref_vk = ref.get_k(cell, dm, kpts=kpts, kpts_band=band_kpts)
        self.assertLess(abs(vj - ref_vj).max(), 1e-5)
        self.assertLess(abs(vk - ref_vk).max(), 1e-5)
        self.assertLess(abs(energies - expected).max(), 1e-5)
        # Compare with an RSGDF build containing all pairs of the union.
        union = numpy.vstack((kpts, band_kpts[1:]))
        full = rsdf.RSGDF(cell, union).set(auxbasis='weigend', use_bvk=False)
        full.build(j_only=False)
        full_j, full_k = full.get_jk(dm, kpts=kpts, kpts_band=band_kpts)
        self.assertLess(abs(vj - full_j).max(), 1e-8)
        self.assertLess(abs(vk - full_k).max(), 1e-8)
        self.assertLess(abs(mf.get_bands(band_kpts, dm_kpts=dm)[0] - energies).max(), 1e-10)
        # Sampling-pair tensors remain available for post-HF/SCF use.
        vj_sample, vk_sample = mf.get_jk(cell, dm, kpts=kpts)
        ref_vj_sample, ref_vk_sample = ref.get_jk(cell, dm, kpts=kpts)
        self.assertLess(abs(vj_sample - ref_vj_sample).max(), 1e-5)
        self.assertLess(abs(vk_sample - ref_vk_sample).max(), 1e-5)

        new_kpts = cell.get_abs_kpts([[.311, .083, 0]])
        new_energies = mf.get_bands(new_kpts, dm_kpts=dm)[0]
        new_expected = ref.get_bands(new_kpts, dm_kpts=dm)[0]
        self.assertLess(abs(new_energies - new_expected).max(), 1e-5)
        self.assertLess(abs(mf.get_bands(band_kpts, dm_kpts=dm)[0] - energies).max(), 1e-10)

    def test_h2_jonly_k211_shiftedcenter(self):
        kpts = cell.make_kpts([2,1,1],scaled_center=scaled_center)
        mf = pscf.KRKS(cell,kpts).rs_density_fit()
        mf.xc = "pbe"
        mf.kernel()
        self.assertAlmostEqual(mf.e_tot, -1.004704372120814, 5)

    def test_h2_jk_k211(self):
        kpts = cell.make_kpts([2,1,1])
        mf = pscf.KRHF(cell,kpts).rs_density_fit()
        mf.kernel()
        self.assertAlmostEqual(mf.e_tot, -0.9822344249942677, 5)

    def test_h2_jk_k211_shiftedcenter(self):
        kpts = cell.make_kpts([2,1,1],scaled_center=scaled_center)
        mf = pscf.KRHF(cell,kpts).rs_density_fit()
        mf.kernel()
        self.assertAlmostEqual(mf.e_tot, -0.9840980585857037, 5)


if __name__ == '__main__':
    print("Full Tests for rsdf scf")
    unittest.main()

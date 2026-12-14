# Copyright 2026 The PySCF Developers. All Rights Reserved.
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
from unittest import mock
import h5py
import numpy
from pyscf.pbc import gto, df, scf
from pyscf.pbc.df import rsdf


def setUpModule():
    global cell, kpts, dm
    cell = gto.Cell(
        atom='H 0 0 0; H 0.75 0 0', a=numpy.eye(3)*3,
        basis={'H': [[0, (.5, 1.)], [1, (.3, 1.)]]}, verbose=0)
    cell.build()
    kpts = cell.make_kpts([2, 1, 1])
    mf = scf.KRHF(cell, kpts, exxdiv=None).density_fit(auxbasis='aug-cc-pvqz')
    mf.kernel()
    dm = mf.make_rdm1()


def tearDownModule():
    global cell, kpts, dm
    del cell, kpts, dm


class KnownValues(unittest.TestCase):
    def test_get_jk_bands(self):
        band_kpts = numpy.array([[0., 0., 0.], [1e-3, 0., 0.],
                                 [2e-6, 0., 0.], [.173, .117, 0.]])
        fft = df.FFTDF(cell, kpts)
        fft.mesh = [31]*3
        _, kref = fft.get_jk(dm, kpts=kpts, kpts_band=band_kpts,
                             with_j=False, exxdiv='vcut_sph')
        for mydf in (df.GDF(cell, kpts), rsdf.RSGDF(cell, kpts)):
            with self.subTest(df=mydf.__class__.__name__):
                mydf = mydf.set(auxbasis='aug-cc-pvqz')
                j0 = mydf.get_jk(dm, kpts=kpts, kpts_band=band_kpts,
                                 with_k=False)[0]
                vj, vk = mydf.get_jk(dm, kpts=kpts, kpts_band=band_kpts,
                                     exxdiv='vcut_sph')
                self.assertLess(abs(vj - j0).max(), 1e-12)
                self.assertLess(abs(vk - kref).max(), 5e-5)
                vk_again = mydf.get_jk(dm, kpts=kpts, kpts_band=band_kpts,
                                       with_j=False, exxdiv='vcut_sph')[1]
                self.assertLess(abs(vk_again - vk).max(), 1e-12)
                # Three sampling pairs, both orientations of six
                # sampling-band pairs, and three band diagonals.
                with h5py.File(mydf._vcut_df._cderi, 'r') as feri:
                    self.assertEqual(len(feri['j3c-vcut']), 18)

    def test_scf_and_bands(self):
        band_kpts = cell.get_abs_kpts([[0, 0, 0], [.173, .117, 0]])
        ref = scf.KRHF(cell, kpts, exxdiv='vcut_sph')
        ref.with_df = df.FFTDF(cell, kpts)
        ref.with_df.mesh = [31]*3
        ref.conv_tol = 1e-9
        ref.kernel()
        self.assertTrue(ref.converged)
        for mydf in (df.GDF(cell, kpts), rsdf.RSGDF(cell, kpts)):
            with self.subTest(df=mydf.__class__.__name__):
                mf = scf.KRHF(cell, kpts, exxdiv='vcut_sph')
                mf.with_df = mydf.set(auxbasis='weigend')
                mf.conv_tol = 1e-9
                mf.kernel()
                self.assertTrue(mf.converged)
                self.assertLess(abs(mf.e_tot - ref.e_tot), 6e-4)
                dm_mf = mf.make_rdm1()
                bands = mf.get_bands(band_kpts, dm_kpts=dm_mf)[0]
                ref_bands = ref.get_bands(band_kpts, dm_kpts=dm_mf)[0]
                self.assertLess(abs(bands - ref_bands).max(), 5e-3)

    def test_hybrid_bands(self):
        band_kpts = cell.get_abs_kpts([[0, 0, 0], [.173, .117, 0]])
        ref = scf.KRKS(cell, kpts, xc='pbe0', exxdiv='vcut_sph')
        ref.with_df = df.FFTDF(cell, kpts)
        ref.with_df.mesh = [31]*3
        ref.conv_tol = 1e-9
        ref.kernel()
        self.assertTrue(ref.converged)
        for mydf in (df.GDF(cell, kpts), rsdf.RSGDF(cell, kpts)):
            with self.subTest(df=mydf.__class__.__name__):
                mf = scf.KRKS(cell, kpts, xc='pbe0', exxdiv='vcut_sph')
                mf.with_df = mydf.set(auxbasis='weigend')
                mf.conv_tol = 1e-9
                mf.kernel()
                self.assertTrue(mf.converged)
                self.assertLess(abs(mf.e_tot - ref.e_tot), 2e-3)
                dm_mf = mf.make_rdm1()
                bands = mf.get_bands(band_kpts, dm_kpts=dm_mf)[0]
                ref_bands = ref.get_bands(band_kpts, dm_kpts=dm_mf)[0]
                self.assertLess(abs(bands - ref_bands).max(), 7e-3)

    def test_sanity_check(self):
        for mydf in (df.GDF(cell, kpts), rsdf.RSGDF(cell, kpts)):
            mf = scf.KRKS(cell, kpts, xc='pbe0', exxdiv='vcut_sph')
            mf.with_df = mydf
            with mock.patch('pyscf.pbc.scf.hf.logger.warn') as warn:
                mf.check_sanity()
            warn.assert_not_called()

    def test_unsupported(self):
        mydf = df.GDF(cell, kpts)
        with self.assertRaises(NotImplementedError):
            mydf.get_jk(dm, kpts=kpts, omega=.2, exxdiv='vcut_sph')
        cell2 = cell.copy()
        cell2.dimension = 2
        with self.assertRaises(NotImplementedError):
            df.GDF(cell2, kpts).get_jk(dm, kpts=kpts, exxdiv='vcut_sph')


if __name__ == '__main__':
    unittest.main()

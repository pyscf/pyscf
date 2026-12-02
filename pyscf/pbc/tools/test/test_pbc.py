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
import numpy
import numpy as np
from pyscf import gto
from pyscf.pbc import gto as pbcgto
from pyscf.pbc import tools
from pyscf.pbc.scf import khf
from pyscf.pbc.df import fft
from pyscf.pbc.tools.k2gamma import translation_vectors_for_kmesh
from pyscf import lib


class KnownValues(unittest.TestCase):
    def test_coulG_ws(self):
        cell = pbcgto.Cell()
        cell.unit = 'A'
        cell.atom = 'C 0.,  0.,  0.; C 0.8917,  0.8917,  0.8917'
        cell.a = '''0.      1.7834  1.7834
                    1.7834  0.      1.7834
                    1.7834  1.7834  0.    '''
        cell.basis = 'gth-szv'
        cell.pseudo = 'gth-pade'
        cell.mesh = [11]*3
        cell.verbose = 5
        cell.output = '/dev/null'
        cell.build()
        mf = khf.KRHF(cell, exxdiv='vcut_ws')

        # isotropic k-mesh
        mf.kpts = cell.make_kpts([2,2,2])
        coulG = tools.get_coulG(cell, mf.kpts[2], True, mf, gs=[5,5,5])
        coulG = coulG.reshape([11]*3)
        coulG[:,5,:] = 0
        self.assertAlmostEqual(lib.fp(coulG), 1.3415512608007418+0j, 9)

        # anisotropic k-mesh
        mf._ws_exx = None   # remove precomputing
        mf.kpts = cell.make_kpts([1,2,3])
        coulG = tools.get_coulG(cell, mf.kpts[2], True, mf, gs=[5,5,5])
        coulG = coulG.reshape([11]*3)
        coulG[:,5,:] = 0
        self.assertAlmostEqual(lib.fp(coulG), -15.809448382668005+0j, 9)

        # reciprocal vector outside the WS FFT mesh
        ws_exx = mf._ws_exx
        alpha = ws_exx['alpha']
        mesh = np.asarray(ws_exx['kcell'].mesh)
        Gv = mesh[0] * ws_exx['kcell'].reciprocal_vectors()[[0]]
        coulG = tools.get_coulG(
            cell, exx=True, mf=mf, Gv=Gv, wrap_around=False)

        q2 = np.dot(Gv[0], Gv[0])
        ref = 4*np.pi/q2 * (1 - np.exp(-q2/(4*alpha**2)))
        self.assertAlmostEqual(coulG[0], ref, 12)

        # arbitrary band k-point
        mf._ws_exx = None
        mf.kpts = cell.make_kpts([2,2,2])
        kpt_band = cell.get_abs_kpts([.12, .23, .34])
        Gv = np.zeros((1,3))

        for kpt in mf.kpts:
            q = kpt - kpt_band
            coulG = tools.get_coulG(
                cell, q, True, mf, Gv=Gv, wrap_around=False)

            ws_exx = mf._ws_exx
            q2 = np.dot(q, q)
            alpha = ws_exx['alpha']
            ref = 4*np.pi/q2 * (1 - np.exp(-q2/(4*alpha**2)))
            ref += ws_exx['kcell'].vol / len(ws_exx['vR']) * np.dot(
                ws_exx['vR'], np.cos(np.dot(ws_exx['r_mic'], q)))
            self.assertAlmostEqual(coulG[0], ref, 10)

        self.assertEqual(len(ws_exx['vq_cache']), 1)

    def test_unconventional_ws_cell(self):
        cell = pbcgto.Cell()
        cell.atom = 'He'
        cell.basis = [[0, (1, 1)]]
        cell.a = '''4.3, 0.7, 1.2
                    0.4, 2.0, 0.1
                    0.5, 0  , 1.8'''
        cell.build()
        kpts = cell.make_kpts([1,1,1])

        # but using the new default nimgs=[3,3,3] gives no error
        res = tools.precompute_exx(cell, kpts)
        self.assertAlmostEqual(lib.fp(res['vq']), 44.672318849250274+0j, 9)

    def test_ws_inradius(self):
        a = np.array([[2.0, 0.0, 0.0],
                      [1.2, 1.0, 0.0],
                      [0.0, 0.0, 3.0]])
        ref = 0.5 * np.linalg.norm(a[0] - a[1])
        self.assertAlmostEqual(tools.get_ws_inradius(a, [1,1,1]), ref, 12)

        a = np.diag([2.0, 3.0, 4.0])
        self.assertAlmostEqual(tools.get_ws_inradius(a, [2,1,3]), 1.5, 12)

    def test_coulG(self):
        numpy.random.seed(19)
        kpt = numpy.random.random(3)
        cell = pbcgto.Cell()
        cell.unit = 'A'
        cell.atom = 'C 0.,  0.,  0.; C 0.8917,  0.8917,  0.8917'
        cell.a = numpy.array(((0.    , 1.7834, 1.7834),
                              (1.7834, 0.    , 1.7834),
                              (1.7834, 1.7834, 0.    ),)) + numpy.random.random((3,3)).T
        cell.basis = 'gth-szv'
        cell.pseudo = 'gth-pade'
        cell.mesh = [11,9,7]
        cell.verbose = 5
        cell.output = '/dev/null'
        cell.build()
        coulG = tools.get_coulG(cell, kpt)
        self.assertAlmostEqual(lib.fp(coulG), 62.75448804333378, 9)

        cell.a = numpy.eye(3)
        cell.unit = 'B'
        coulG = tools.get_coulG(cell, numpy.array([0, numpy.pi, 0]),
                                wrap_around=False)
        self.assertAlmostEqual(lib.fp(coulG), 4.5757877990664744, 9)
        coulG = tools.get_coulG(cell, exx='ewald')
        self.assertAlmostEqual(lib.fp(coulG), 4.888843468914021, 9)

    #def test_coulG_2d(self):
    #    cell = pbcgto.Cell()
    #    cell.a = numpy.eye(3)
    #    cell.a[2] = numpy.array((0, 0, 20))
    #    cell.atom = 'He 0 0 0'
    #    cell.unit = 'B'
    #    cell.mesh = [9,9,40]
    #    cell.verbose = 5
    #    cell.dimension = 2
    #    cell.output = '/dev/null'
    #    cell.build()
    #    coulG = tools.get_coulG(cell)
    #    self.assertAlmostEqual(lib.fp(coulG), -4.7118365257800496, 9)


    def test_get_lattice_Ls(self):
        numpy.random.seed(2)
        cl1 = pbcgto.M(a = numpy.random.random((3,3))*3,
                       mesh = [3]*3,
                       atom ='''He .1 .0 .0''',
                       basis = 'ccpvdz')
        Ls = tools.get_lattice_Ls(cl1)
        r_discard = tools.check_lattice_sum_range(cl1, Ls)
        self.assertTrue(r_discard > cl1.rcut)

        Ls = tools.get_lattice_Ls(cl1, rcut=0)
        self.assertEqual(Ls.shape, (1,3))

    def test_get_lattice_Ls1(self):
        cell = pbcgto.Cell()
        cell.verbose = 0
        cell.a = '''
-10.11124892   0.          10.11124892
  0.          10.11124892  10.11124892
-10.11124892  10.11124892   0.        '''
        cell.atom = '''
C   0.          0.          0.
C  13.48166522  6.74083261  6.74083261
C  15.16687337  8.42604076  8.42604076
C  13.48166522 10.11124892 10.11124892
C  15.16687337 11.79645707 11.79645707
C  10.11124892 13.48166522 10.11124892
C  11.79645707 15.16687337 11.79645707
C  13.48166522 13.48166522 13.48166522
C  15.16687337 15.16687337 15.16687337
'''
        cell.unit= 'B'
        cell.basis = 'gth-dzvp'
        cell.pseudo = 'gth-pade'
        cell.precision = 1e-10
        cell.build()
        Ls = cell.get_lattice_Ls()
        r_discard = tools.check_lattice_sum_range(cell, Ls)
        self.assertTrue(r_discard > cell.rcut)

        S = cell.pbc_intor('int1e_ovlp')
        w, v = numpy.linalg.eigh(S)
        self.assertTrue(w.min() > 0)
        self.assertAlmostEqual(abs(S - S.T.conj()).max(), 0, 13)
        self.assertAlmostEqual(w.min(), 0.0007176363230, 8)

    def test_get_lattice_Ls2(self):
        cell = pbcgto.Cell()
        cell.unit = 'B'
        cell.atom = 'He 0.,  0.,  0.; He 0.99    ,  0.    ,  0.    '
        cell.a = np.diag([10, 10, 2])
        cell.rcut = 2.01
        cell.build()
        Ls = tools.get_lattice_Ls(cell, discard=True)
        r_discard = tools.check_lattice_sum_range(cell, Ls)
        self.assertTrue(r_discard > cell.rcut)

    def test_get_lattice_Ls3(self):
        numpy.random.seed(2)
        cl1 = pbcgto.M(a = numpy.random.random((3,3))*3,
                       mesh = [3]*3,
                       atom ='''He .1 .0 .0''')
        cl2 = tools.super_cell(cl1, [2,3,4])
        rcut = 12
        Ls = tools.get_lattice_Ls(cl2, rcut=rcut, discard=True)
        r_discard = tools.check_lattice_sum_range(cl2, Ls)
        self.assertTrue(r_discard > rcut)

    def test_super_cell(self):
        numpy.random.seed(2)
        cl1 = pbcgto.M(a = numpy.random.random((3,3))*3,
                       mesh = [3]*3,
                       atom ='''He .1 .0 .0''',
                       basis = 'ccpvdz')
        _ = cl1.enuc
        ncopy = [2,3,4]
        ncell = ncopy[0]*ncopy[1]*ncopy[2]
        cl2 = tools.super_cell(cl1, ncopy)
        self.assertAlmostEqual(lib.fp(cl2.atom_coords()), -18.946080642714836, 9)
        self.assertAlmostEqual(lib.fp(cl2._bas[:,gto.ATOM_OF]), 16.515144238434807, 9)
        self.assertAlmostEqual(cl1.enuc, cl2.enuc / ncell, 9)

    def test_super_cell_with_symm(self):
        cl1 = pbcgto.M(a = 1.4 * numpy.eye(3),
                       atom ='''He .0 .0 .0''',
                       basis = 'ccpvdz',
                       space_group_symmetry=True,
                       symmorphic=False)
        self.assertEqual(cl1.lattice_symmetry.nop, 48)
        cl2 = tools.super_cell(cl1, [2,2,2])
        self.assertEqual(cl2.lattice_symmetry.nop, 48*8)

    def test_cell_plus_imgs(self):
        numpy.random.seed(2)
        cl1 = pbcgto.M(a = numpy.random.random((3,3))*3,
                       mesh = [3]*3,
                       atom ='''He .1 .0 .0''',
                       basis = 'ccpvdz')
        #self.assertEqual(list(cl1.nimgs), [8, 16, 11])
        cl2 = tools.cell_plus_imgs(cl1, [3,4,5])
        self.assertAlmostEqual(lib.fp(cl2.atom_coords()), 4.791699273649499, 9)
        self.assertAlmostEqual(lib.fp(cl2._bas[:,gto.ATOM_OF]), -681.993543446207, 9)

    def test_cell_plus_imgs_lattice(self):
        # n images in both +/- directions make 2n+1 copies along each vector
        numpy.random.seed(2)
        a = numpy.random.random((3,3))*3
        cl1 = pbcgto.M(a = a, unit='B', mesh = [3]*3,
                       atom ='He .1 .0 .0; He .9 .8 .7', basis = 'ccpvdz')
        for nimgs in ([1,2,3], [1,1,0], [0,0,0]):
            ncopy = 2*numpy.array(nimgs) + 1
            cl2 = tools.cell_plus_imgs(cl1, nimgs)
            self.assertAlmostEqual(
                abs(cl2.lattice_vectors() - ncopy[:,None]*a).max(), 0, 12)
            self.assertEqual(cl2.natm, cl1.natm*numpy.prod(ncopy))
            self.assertAlmostEqual(cl2.vol, cl1.vol*numpy.prod(ncopy), 9)

    def test_cell_plus_imgs_magmom(self):
        # issue 2791
        cl1 = pbcgto.M(a = 3*numpy.eye(3), unit='B', magmom=[1, -1],
                       atom ='H 0 0 0; H 1.5 1.5 1.5', basis = 'sto3g')
        for magmom in ([1, -1], numpy.array([1, -1])):
            cl1.magmom = magmom
            cl2 = tools.cell_plus_imgs(cl1, [1,1,0])
            self.assertEqual(list(cl2.magmom), [1, -1]*9)
            # the input cell must not be modified
            self.assertEqual(len(cl1.magmom), 2)

    def test_cell_plus_imgs_with_symm(self):
        # issue 2791
        cl1 = pbcgto.M(a = 1.4 * numpy.eye(3),
                       atom ='He .0 .0 .0',
                       basis = 'ccpvdz',
                       space_group_symmetry=True,
                       symmorphic=False)
        for nimgs in ([1,1,1], [1,1,0]):
            cl2 = tools.cell_plus_imgs(cl1, nimgs)
            ref = tools.super_cell(cl1, 2*numpy.array(nimgs)+1)
            self.assertEqual(cl2.lattice_symmetry.nop, ref.lattice_symmetry.nop)

    def test_rsdf_kuhf_ksymm_magmom(self):
        # issue 2791: ferromagnetic H lattice, one unpaired electron per cell
        from pyscf.pbc import scf as pbcscf
        cell = pbcgto.M(atom='H 0 0 0', a=4*numpy.eye(3), basis='gth-szv',
                        pseudo='gth-pade', magmom=[1], spin=8, verbose=0,
                        space_group_symmetry=True)
        kpts = cell.make_kpts([2,2,2], space_group_symmetry=True)
        e_ref = pbcscf.KUHF(cell, kpts).density_fit().kernel()
        mf = pbcscf.KUHF(cell, kpts).rs_density_fit()
        e_tot = mf.kernel()
        self.assertTrue(mf.converged)
        self.assertAlmostEqual(e_tot, e_ref, 6)
        self.assertEqual(mf.nelec, (8, 0))

    def test_super_cell_ecp(self):
        from pyscf.pbc import scf as pbcscf
        cell = pbcgto.M(atom='He 0 0 0', a=np.eye(3)*3., basis='ccecp-ccpvdz', pseudo='ccecp',
                        precision=1e-10, verbose=0)
        self.assertGreater(len(cell._ecpbas), 0)
        scell = tools.super_cell(cell, [2,1,1])
        self.assertEqual(sorted(set(scell._ecpbas[:,gto.ATOM_OF])), list(range(scell.natm)))
        self.assertEqual(len(scell._ecpbas), 2 * len(cell._ecpbas))

        e_k = pbcscf.KRHF(cell, cell.make_kpts([2,1,1]), exxdiv=None).density_fit().kernel()
        e_sc = pbcscf.RHF(scell, exxdiv=None).density_fit().kernel()
        self.assertAlmostEqual(e_sc, 2 * e_k, 8)

    def test_madelung(self):
        cell = pbcgto.Cell()
        cell.atom = 'He 0 0 0'
        cell.a = '''0.      1.7834  1.7834
                    1.7834  0.      1.7834
                    1.7834  1.7834  0.    '''
        cell.build()
        scell = tools.super_cell(cell, [2,3,5])
        mad0 = tools.madelung(scell, [0,0,0])
        kpts = cell.make_kpts([2,3,5])
        mad1 = tools.madelung(cell, kpts)
        self.assertAlmostEqual(mad0-mad1, 0, 9)

    def test_fft(self):
        n = 31
        a = numpy.random.random([2,n,n,n])
        ref = numpy.fft.fftn(a, axes=(1,2,3)).ravel()
        v = tools.fft(a, [n,n,n]).ravel()
        self.assertAlmostEqual(abs(ref-v).max(), 0, 10)

        a = numpy.random.random([2,n,n,8])
        ref = numpy.fft.fftn(a, axes=(1,2,3)).ravel()
        v = tools.fft(a, [n,n,8]).ravel()
        self.assertAlmostEqual(abs(ref-v).max(), 0, 10)

        a = numpy.random.random([2,8,n,8])
        ref = numpy.fft.fftn(a, axes=(1,2,3)).ravel()
        v = tools.fft(a, [8,n,8]).ravel()
        self.assertAlmostEqual(abs(ref-v).max(), 0, 10)

    def test_ifft(self):
        n = 31
        a = numpy.random.random([2,n,n,n])
        ref = numpy.fft.ifftn(a, axes=(1,2,3)).ravel()
        v = tools.ifft(a, [n,n,n]).ravel()
        self.assertAlmostEqual(abs(ref-v).max(), 0, 10)

        a = numpy.random.random([2,n,n,8])
        ref = numpy.fft.ifftn(a, axes=(1,2,3)).ravel()
        v = tools.ifft(a, [n,n,8]).ravel()
        self.assertAlmostEqual(abs(ref-v).max(), 0, 10)

        a = numpy.random.random([2,8,n,8])
        ref = numpy.fft.ifftn(a, axes=(1,2,3)).ravel()
        v = tools.ifft(a, [8,n,8]).ravel()
        self.assertAlmostEqual(abs(ref-v).max(), 0, 10)

    def test_mesh_to_cutoff(self):
        a = numpy.array([
            [0.  , 3.37, 3.37],
            [3.37, 0.  , 3.37],
            [3.37, 3.37, 0.  ],])

        ke = tools.mesh_to_cutoff(a, [15]*3)
        self.assertAlmostEqual(ke.min(), 42.58297736648015, 9)
        mesh = tools.cutoff_to_mesh(a, ke.min())
        self.assertAlmostEqual(abs(mesh - [15]*3).max(), 0, 9)

        a = numpy.array([
            [0.  ,10.11, 10.11],
            [3.37, 0.  , 3.37],
            [3.37, 3.37, 0.  ],])
        ke = tools.mesh_to_cutoff(a, [15]*3)
        self.assertAlmostEqual(ke.min(), 4.7314419296089065, 9)
        mesh = tools.cutoff_to_mesh(a, ke.min())
        k1 = tools.mesh_to_cutoff(a, mesh)
        self.assertAlmostEqual(ke.min(), k1.min(), 9)

    def test_coulG_wrap_around(self):
        for mesh in [[7,7,7], [6,7,7]]:
            for kmesh in [[2,1,1], [3,1,1], [4,1,1]]:
                cell = pbcgto.M(atom='He', a=np.eye(3)*3, basis=[[0, [.6, 1]]], mesh=mesh)
                kpts = cell.make_kpts(kmesh)
                nkpts = len(kpts)
                dm_kpts = np.ones([nkpts, 1, 1])
                vk = fft.FFTDF(cell).get_jk(dm_kpts, kpts=kpts, with_j=False)[1]
                e1 = np.einsum('kij,kji->', vk, dm_kpts)

                expLk = np.exp(1j*np.dot(translation_vectors_for_kmesh(cell, kmesh), kpts.T))
                dm = np.einsum('Rk,Sk,kuv->RuSv', expLk, expLk.conj(), dm_kpts) / nkpts
                dm = dm.reshape(nkpts, nkpts)
                scell = tools.super_cell(cell, kmesh)
                vk = fft.FFTDF(scell).get_jk(dm, with_j=False)[1]
                e2 = np.einsum('ij,ji->', vk, dm)
                self.assertAlmostEqual(abs(e1 - e2), 0, 10)


if __name__ == '__main__':
    print("Full Tests for pbc.tools")
    unittest.main()

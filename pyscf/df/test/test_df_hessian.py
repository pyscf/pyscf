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
#
# Author: Qiming Sun <osirpt.sun@gmail.com>
#

import os
import unittest
import numpy
from pyscf import lib
from pyscf import gto
from pyscf import scf
from pyscf import ao2mo
from pyscf import df
from pyscf import hessian
from pyscf.df.hessian import rhf as df_rhf_hess
from pyscf.df.hessian import uhf as df_uhf_hess

def setUpModule():
    global mol
    mol = gto.Mole()
    mol.build(
        verbose = 0,
        atom = '''O     0    0.       0.
                  1     0    -0.757   0.587
                  1     0    0.757    0.587''',
        basis = '6-31g',
    )

def tearDownModule():
    global mol
    del mol


class KnownValues(unittest.TestCase):
    def test_rhf_hess(self):
        href = scf.RHF(mol).run().Hessian().kernel()
        h1 = scf.RHF(mol).density_fit().run().Hessian().kernel()
        self.assertAlmostEqual(abs(href - h1).max(), 0, 3)

    def test_hess_in_range_coulomb_context(self):
        # omega set on mol has to reach the metric (P|Q) as well as the
        # 3-center integrals (P|uv), as for the gradients in issue #3434
        omega = 0.3
        mf = scf.RHF(mol).density_fit().run()
        hobj = mf.Hessian()
        with mf.with_df.range_coulomb(omega):
            eref = hobj.partial_hess_elec()
            h1ref = numpy.asarray(hobj.make_h1(mf.mo_coeff, mf.mo_occ))
        with mol.with_range_coulomb(omega):
            e1 = hobj.partial_hess_elec()
            h1 = numpy.asarray(hobj.make_h1(mf.mo_coeff, mf.mo_occ))
        self.assertAlmostEqual(abs(eref - e1).max(), 0, 9)
        self.assertAlmostEqual(abs(h1ref - h1).max(), 0, 9)

    def test_uhf_hess_in_range_coulomb_context(self):
        omega = 0.3
        mol1 = mol.copy()
        mol1.charge = 1
        mol1.spin = 1
        mol1.build()
        mf = scf.UHF(mol1).density_fit().run()
        hobj = mf.Hessian()
        with mf.with_df.range_coulomb(omega):
            eref = hobj.partial_hess_elec()
            h1ref = numpy.asarray(hobj.make_h1(mf.mo_coeff, mf.mo_occ))
        with mol1.with_range_coulomb(omega):
            e1 = hobj.partial_hess_elec()
            h1 = numpy.asarray(hobj.make_h1(mf.mo_coeff, mf.mo_occ))
        self.assertAlmostEqual(abs(eref - e1).max(), 0, 9)
        self.assertAlmostEqual(abs(h1ref - h1).max(), 0, 9)

    def test_rks_lda_hess(self):
        href = mol.RKS.run(xc='lda,vwn').Hessian().kernel()
        df_h = mol.RKS.density_fit().run(xc='lda,vwn').Hessian()
        df_h.auxbasis_response = 2
        h1 = df_h.kernel()
        self.assertAlmostEqual(abs(href - h1).max(), 0, 4)

    def test_rks_gga_hess(self):
        href = mol.RKS.run(xc='b3lyp').Hessian().kernel()
        df_h = mol.RKS.density_fit().run(xc='b3lyp').Hessian()
        df_h.auxbasis_response = 2
        h1 = df_h.kernel()
        self.assertAlmostEqual(abs(href - h1).max(), 0, 4)

    def test_rks_mgga_hess(self):
        href = mol.RKS.run(xc='m06').Hessian().kernel()
        df_h = mol.RKS.density_fit().run(xc='m06').Hessian()
        df_h.auxbasis_response = 2
        h1 = df_h.kernel()
        self.assertAlmostEqual(abs(href - h1).max(), 0, 4)

    def test_rks_rsh_hess(self):
        href = mol.RKS.run(xc='camb3lyp').Hessian().kernel()
        df_h = mol.RKS.density_fit().run(xc='camb3lyp').Hessian()
        df_h.auxbasis_response = 2
        h1 = df_h.kernel()
        self.assertAlmostEqual(abs(href - h1).max(), 0, 4)

    def test_uhf_hess(self):
        href = scf.UHF(mol).run().Hessian().kernel()
        df_h = scf.UHF(mol).density_fit().run().Hessian()
        df_h.auxbasis_response = 2
        h1 = df_h.kernel()
        self.assertAlmostEqual(abs(href - h1).max(), 0, 4)

    def test_uks_hess(self):
        href = mol.UKS.run(xc='camb3lyp').Hessian().kernel()
        df_h = mol.UKS.density_fit().run(xc='camb3lyp').Hessian()
        df_h.auxbasis_response = 2
        h1 = df_h.kernel()
        self.assertAlmostEqual(abs(href - h1).max(), 0, 4)

    def test_uks_lda_hess(self):
        href = mol.UKS.run(xc='svwn').Hessian().kernel()
        mf = mol.UKS(xc='svwn').density_fit().run()
        df_hess = mf.Hessian()
        df_hess.auxbasis_response = 2
        h1 = df_hess.kernel()
        self.assertAlmostEqual(abs(href - h1).max(), 0, 4)

    def _check_partial_atmlst(self, mf):
        atmlst = [2, 0]
        mf.conv_tol = 1e-12
        mf.kernel()
        hobj = mf.Hessian()
        for response in (0, 1, 2):
            hobj.auxbasis_response = response
            full = hobj.partial_hess_elec()
            sub = hobj.partial_hess_elec(atmlst=atmlst)
            with self.subTest(xc=getattr(mf, 'xc', 'hf'), auxbasis_response=response):
                self.assertEqual(sub.shape, (2, 2, 3, 3))
                self.assertAlmostEqual(
                    abs(sub - full[numpy.ix_(atmlst, atmlst)]).max(), 0, 8)

    def test_df_restricted_partial_atmlst(self):
        self._check_partial_atmlst(mol.RHF().density_fit())
        for xc in ('pbe', 'm06l', 'b3lyp', 'wb97m_v'):
            mf = mol.RKS(xc=xc).density_fit()
            mf.grids.level = 0
            mf.nlcgrids.level = 0
            self._check_partial_atmlst(mf)

    def test_df_unrestricted_partial_atmlst(self):
        mol1 = mol.copy()
        mol1.charge = 1
        mol1.spin = 1
        mol1.build()
        self._check_partial_atmlst(mol1.UHF().density_fit())
        for xc in ('pbe', 'm06l', 'b3lyp', 'camb3lyp'):
            mf = mol1.UKS(xc=xc).density_fit()
            mf.grids.level = 0
            self._check_partial_atmlst(mf)

    def test_df_kernel_partial_atmlst(self):
        atmlst = [2, 0]
        mol1 = mol.copy()
        mol1.charge = 1
        mol1.spin = 1
        mol1.build()
        for mf in (mol.RKS(xc='b3lyp').density_fit(), mol1.UKS(xc='b3lyp').density_fit()):
            mf.grids.level = 0
            mf.conv_tol = 1e-12
            mf.kernel()
            full = mf.Hessian().kernel()
            sub = mf.Hessian().kernel(atmlst=atmlst)
            self.assertEqual(sub.shape, (2, 2, 3, 3))
            self.assertAlmostEqual(abs(sub - full[numpy.ix_(atmlst, atmlst)]).max(), 0, 6)

    def test_small_max_memory(self):
        mf = mol.RKS(xc='b3lyp').density_fit()
        mf.grids.level = 1
        mf.kernel()
        hobj = mf.Hessian()
        ref = hobj.kernel()
        # Intermediates on disk, a few auxiliary functions in each block
        hobj.max_memory = 1
        with lib.temporary_env(df_rhf_hess, _aux_blksize=lambda *args, **kwargs: 7):
            self.assertAlmostEqual(abs(hobj.kernel() - ref).max(), 0, 7)

    def test_make_h1_groups_of_atoms(self):
        # If memory is not enough, make_h1 works on a few atoms at a time
        water = 'O 0 0 {z}; H 0 -.757 {z1}; H 0 .757 {z1};'
        mol1 = gto.M(atom=water.format(z=0, z1=.587) + water.format(z=3, z1=3.587),
                     basis='sto-3g', verbose=0)
        mf = mol1.RHF().density_fit().run()
        hobj = mf.Hessian()
        ref = numpy.array(hobj.make_h1(mf.mo_coeff, mf.mo_occ))
        with lib.temporary_env(df_rhf_hess, _aux_blksize=lambda *args, **kwargs: 5):
            h1 = numpy.array(hobj.make_h1(mf.mo_coeff, mf.mo_occ))
        self.assertAlmostEqual(abs(h1 - ref).max(), 0, 9)

    def test_ejk_no_electrons(self):
        mol1 = gto.M(atom='H 0 0 0; H 0 0 1', basis='6-31g', charge=2, verbose=0)
        mf = mol1.RHF().density_fit().run()
        ej, ek = df_rhf_hess._partial_hess_ejk(mf.Hessian())[1:]
        self.assertAlmostEqual(abs(ej).max(), 0, 12)
        self.assertAlmostEqual(abs(ek).max(), 0, 12)

    def test_linearly_dependent_auxbasis(self):
        # Results do not change if auxiliary shells are duplicated
        mol1 = gto.M(atom='O 0 0 0; H 0 -.757 .587; X-H 0 .757 .587', verbose=0,
                     basis={'O': '6-31g', 'H': '6-31g'}, spin=1)
        aux = {k: gto.basis.load('weigend', k) for k in ('O', 'H')}
        aux2 = {'O': aux['O']*2, 'H': aux['H']}
        mf = mol1.UHF().density_fit(auxbasis=aux)
        mf.conv_tol = 1e-12
        mf.run()
        mf2 = mol1.UHF().density_fit(auxbasis=aux2)
        mf2.__dict__.update(mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ,
                            mo_energy=mf.mo_energy, converged=True)
        for response in (0, 1, 2):
            hobj, hobj2 = mf.Hessian(), mf2.Hessian()
            hobj.auxbasis_response = hobj2.auxbasis_response = response
            self.assertAlmostEqual(abs(hobj.kernel() - hobj2.kernel()).max(), 0, 7)

    def test_frozen_orbital_ejk_response(self):
        # Finite difference at fixed orbitals along one direction which moves
        # all atoms, so that all elements are tested. The orbital and the
        # auxiliary basis are moved together or one at a time.
        mol1 = gto.M(atom='O .02 -.03 .01; H .05 -.757 .587; H -.04 .79 .61',
                     basis='6-31g', charge=1, spin=1, verbose=0)
        auxbasis = {'O': [[0,[8.,1]], [0,[2.,1]], [0,[.5,1]], [1,[1.5,1]], [1,[.4,1]], [2,[.9,1]]],
                    'H': [[0,[1.5,1]], [0,[.4,1]], [1,[.8,1]]]}
        mf = mol1.UHF().density_fit(auxbasis=auxbasis).run()
        occ = [c[:,o>0] for c, o in zip(mf.mo_coeff, mf.mo_occ)]
        auxmol = df.addons.make_auxmol(mol1, auxbasis)
        coords = mol1.atom_coords()
        u = numpy.array([[.5, -.3, .4], [-.2, .6, .1], [.3, .2, -.7]])

        def ejk(orb, aux):
            m = mol1.set_geom_(coords + orb*u, unit='Bohr', inplace=False)
            a = auxmol.set_geom_(coords + aux*u, unit='Bohr', inplace=False)
            int3c = df.incore.aux_e2(m, a)
            b = [lib.einsum('ijp,io,jq->poq', int3c, c, c) for c in occ]
            d = sum(numpy.einsum('poo->p', x) for x in b)
            b = numpy.hstack([x.reshape(a.nao,-1) for x in b])
            j2c = a.intor('int2c2e')
            return .5 * numpy.array([d.dot(numpy.linalg.solve(j2c, d)),
                                     numpy.sum(b * numpy.linalg.solve(j2c, b))])

        def deriv2(orb, aux, h=.01):
            f = [ejk(orb*i*h, aux*i*h) for i in range(-3, 4)]
            return numpy.dot([1/90, -3/20, 3/2, -49/18, 3/2, -3/20, 1/90], f) / h**2

        d_orb, d_aux, d_all = deriv2(1, 0), deriv2(0, 1), deriv2(1, 1)
        # auxbasis_response=1 has half of the mixed derivatives
        refs = d_orb, (d_orb + d_all - d_aux) * .5, d_all
        hobj = mf.Hessian()
        for response, ref in enumerate(refs):
            hobj.auxbasis_response = response
            ejk_ana = df_uhf_hess._partial_hess_ejk(hobj)[1:]
            for e, e_ref in zip(ejk_ana, ref):
                self.assertAlmostEqual(numpy.einsum('ax,abxy,by', u, e, u), e_ref, 6)

    def test_frozen_orbital_make_h1(self):
        # Finite difference of the DF J and K matrices at fixed orbitals along
        # one direction. The alpha and beta orbitals are different.
        mol1 = gto.M(atom='O .02 -.03 .01; H .05 -.757 .587; H -.04 .79 .61',
                     basis='6-31g', charge=1, spin=1, verbose=0)
        mf = mol1.UHF().density_fit().run()
        occ = [c[:,o>0] for c, o in zip(mf.mo_coeff, mf.mo_occ)]
        dms = numpy.array([c.dot(c.T) for c in occ])
        auxmol = mf.with_df.auxmol
        coords = mol1.atom_coords()
        u = numpy.array([[.5, -.3, .4], [-.2, .6, .1], [.3, .2, -.7]])

        def get_jk(orb, aux):
            m = mol1.set_geom_(coords + orb*u, unit='Bohr', inplace=False)
            a = auxmol.set_geom_(coords + aux*u, unit='Bohr', inplace=False)
            int3c = df.incore.aux_e2(m, a)
            v = numpy.linalg.solve(a.intor('int2c2e'), int3c.reshape(-1,a.nao).T)
            v = v.reshape(a.nao, m.nao, m.nao)
            vj = numpy.einsum('ijp,pkl,kl->ij', int3c, v, dms.sum(axis=0), optimize=True)
            vk = numpy.einsum('ikp,pjl,skl->sij', int3c, v, dms, optimize=True)
            return numpy.array([vj, *vk])

        h = .0025
        hobj = mf.Hessian()
        for response in (0, 2):
            hobj.auxbasis_response = response
            f = [get_jk(i*h, i*h if response else 0) for i in (-2, -1, 1, 2)]
            ref = (f[0] - 8*f[1] + 8*f[2] - f[3]) / (12*h)
            v1 = 0
            for ia, _, vj1, vk1 in df_uhf_hess._gen_jk(hobj, mf.mo_coeff, mf.mo_occ):
                v1 += numpy.einsum('x,sxij->sij', u[ia], numpy.array([vj1, *vk1]))
            self.assertAlmostEqual(abs(v1 - ref).max(), 0, 7)

    def test_rohf_not_implemented(self):
        mol1 = gto.M(atom='O 0 0 0; H 0 0 1', basis='6-31g', spin=1, verbose=0)
        self.assertRaises(NotImplementedError, mol1.ROHF().density_fit().Hessian)
        self.assertRaises(NotImplementedError, mol1.ROKS().density_fit().Hessian)

    def test_frozen_orbital_ejk(self):
        # Finite difference of the DF Coulomb and exchange energy at fixed
        # orbitals. The Cartesian auxiliary basis is almost linearly dependent.
        mol1 = mol.copy()
        mol1.basis = '6-31g*'
        mol1.cart = True
        mol1.build()
        mf = mol1.RHF().density_fit().run()
        occ = mf.mo_coeff[:,mf.mo_occ>0] * 2**.5
        auxmol = mf.with_df.auxmol
        coords = mol1.atom_coords()

        def ejk(dz):
            r = coords.copy()
            r[0,2] += dz
            m = mol1.set_geom_(r, unit='Bohr', inplace=False)
            a = auxmol.set_geom_(r, unit='Bohr', inplace=False)
            b = df.incore.aux_e2(m, a)
            b = numpy.einsum('ijp,io,jq->poq', b, occ, occ).reshape(a.nao,-1)
            d = b[:,::occ.shape[1]+1].sum(axis=1)
            c = numpy.linalg.solve(a.intor('int2c2e'), numpy.column_stack([d, b]))
            return numpy.array([.5*d.dot(c[:,0]), .25*numpy.sum(b*c[:,1:])])

        h = .03
        ref = (-49/18*ejk(0) + 3/2*(ejk(h)+ejk(-h)) - 3/20*(ejk(2*h)+ejk(-2*h))
               + 1/90*(ejk(3*h)+ejk(-3*h))) / h**2
        e1, ej, ek = df_rhf_hess._partial_hess_ejk(mf.Hessian())
        self.assertAlmostEqual(ej[0,0,2,2], ref[0], 6)
        self.assertAlmostEqual(ek[0,0,2,2], ref[1], 7)

if __name__ == "__main__":
    print("Full Tests for df.hessian")
    unittest.main()

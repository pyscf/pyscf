#!/usr/bin/env python

'''
DF-RCCSD with complex orbitals

cc.dfrccsd.RCCSD is the density-fitted version of cc.rccsd.RCCSD. It works
with real or complex orbitals and stores the three-index integrals only.
cc.RCCSD and the density_fit() method select it automatically when the
orbitals are complex.  For real orbitals they return cc.dfccsd.RCCSD.

EOM, lambda equations, (T) and CC2 are not available in cc.dfrccsd.RCCSD.

The example is a point of the C2v insertion path of Be into H2, where the
lowest RHF solution has complex orbitals (Small, Sundstrom, Head-Gordon,
J. Chem. Phys. 142, 024104 (2015)).
'''

from pyscf import gto, scf, cc

dista = 1.5
mol = gto.M(
    atom = [['Be', (0.0, 0.0, 0.0)],
            ['H', (dista, 1.344-0.46*dista, 0.0)],
            ['H', (dista, -1.344+0.46*dista, 0.0)]],
    basis = 'cc-pvdz')

#
# 1. complex RHF with density fitting. cc.RCCSD returns cc.dfrccsd.RCCSD for
# the complex orbitals
#
mf = scf.RHF(mol).density_fit(auxbasis='def2-universal-jkfit')
dm = mf.get_init_guess() + 0j
dm[1,:] += .1j
dm[:,1] -= .1j
mf.kernel(dm0=dm)

mycc = cc.RCCSD(mf)
mycc.kernel()

#
# 2. density_fit() of a CCSD object with complex orbitals. The integrals of
# the mean-field calculation are not density fitted here.
#
mf = scf.RHF(mol)
mf.kernel(dm0=dm)

mycc = cc.RCCSD(mf).density_fit(auxbasis='ccpvdz-ri')
mycc.kernel()

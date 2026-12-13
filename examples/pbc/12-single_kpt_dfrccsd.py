#!/usr/bin/env python

'''
DF-RCCSD at a single k-point (Gamma point or a twisted k-point)

pbc.cc.dfrccsd.RCCSD is the density-fitted version of pbc.cc.RCCSD.  It builds
the three-index integrals of the k-point of the mean-field object and does not
store the ovvv and vvvv integrals.  It gives the energy of pbc.cc.RCCSD, which
transforms the same density-fitted integrals to four-index integrals.  The mean-field object must use GDF
(density_fit()) or RSDF (rs_density_fit()).
'''

import numpy
from pyscf.pbc import gto, scf
from pyscf.pbc.cc import dfrccsd

cell = gto.M(
    a = numpy.eye(3)*3.5668,
    atom = '''C     0.      0.      0.
              C     0.8917  0.8917  0.8917
              C     1.7834  1.7834  0.
              C     2.6751  2.6751  0.8917
              C     1.7834  0.      1.7834
              C     2.6751  0.8917  2.6751
              C     0.      1.7834  1.7834
              C     0.8917  2.6751  2.6751''',
    basis = 'gth-szv',
    pseudo = 'gth-pade',
    verbose = 4,
)

#
# Twisted k-point.  The orbitals and the integrals are complex.
#
kpt = cell.get_abs_kpts([.25, .25, .25])
mf = scf.RHF(cell, kpt=kpt).density_fit().run()

mycc = dfrccsd.RCCSD(mf)
mycc.kernel()

#
# Gamma point with RSDF
#
mf = scf.RHF(cell).rs_density_fit().run()
mycc = dfrccsd.RCCSD(mf)
mycc.kernel()

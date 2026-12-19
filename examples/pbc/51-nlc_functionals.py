#!/usr/bin/env python

'''
Periodic DFT with nonlocal correlation (NLC) functionals.

The rVV10 functionals (rVV10, wB97X-rV, wB97M-rV, B97M-rV) and the vdW-DF
family (vdW-DF, vdW-DF2, vdW-DF-cx, optB88-vdW, BEEF-vdW) are evaluated by
FFT on uniform NLC grids (mf.nlcgrids, uniform by default). Each SCF cycle
costs 40 (rVV10) or 60 (vdW-DF) FFTs on the NLC mesh; vdW-DF also builds a
kernel table once per process (a few seconds).

The VV10 functionals of Libxc (wB97X-V, wB97M-V, B97M-V, ...) are not
available for periodic systems: a periodic VV10 kernel needs a lattice sum
over all pairs of grid points. Their rVV10 versions keep the semilocal part
and C of the -V functional and refit b.
'''

import numpy
from pyscf.pbc import gto, dft

cell = gto.M(
    a = numpy.array([[0.0, 1.7835, 1.7835],
                     [1.7835, 0.0, 1.7835],
                     [1.7835, 1.7835, 0.0]]),
    atom = 'C 0 0 0; C 0.89175 0.89175 0.89175',
    basis = 'gth-dzvp',
    pseudo = 'gth-pbe')
kpts = cell.make_kpts([2, 2, 2])

#
# wB97X-rV: the semilocal part of wB97X-V with the rVV10 kernel (b = 6.2).
# Density fitting switches the XC grids to Becke grids; the NLC grids stay
# uniform.
#
mf = dft.KRKS(cell, kpts, xc='wb97x-rv').density_fit()
mf.kernel()

#
# vdW-DF type functionals
#
mf = dft.KRKS(cell, kpts, xc='beef-vdw')
mf.kernel()

mf = dft.KRKS(cell, kpts, xc='vdw-df2')
mf.kernel()

#
# Any semilocal functional can be combined with a nonlocal kernel through
# mf.nlc: 'rvv10', 'vdw-df' or 'vdw-df2' (or the name of a functional above).
#
mf = dft.KRKS(cell, kpts, xc='pbe')
mf.nlc = 'vdw-df2'
mf.kernel()

#
# rVV10 with other parameters, through mf._numint.nlc_pars = (b, C).
# SCAN+rVV10 (H. Peng et al., PRX 6, 041005 (2016)) is SCAN with rVV10,
# b = 15.7, C = 0.0093.
#
mf = dft.KRKS(cell, kpts, xc='scan')
mf.nlc = 'rvv10'
mf._numint.nlc_pars = (15.7, 0.0093)
mf.kernel()

#
# The NLC term is evaluated on mf.nlcgrids, by default the uniform mesh of
# the cell. A coarser mesh reduces its cost and memory; check that the
# energy is converged for your system.
#
mf = dft.KRKS(cell, kpts, xc='vdw-df2')
mf.nlcgrids.mesh = [25, 25, 25]
mf.kernel()

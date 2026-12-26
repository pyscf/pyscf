#!/usr/bin/env python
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
#
# Author: Ardavan Farahvash
#

'''
Periodic NLC Functionals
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

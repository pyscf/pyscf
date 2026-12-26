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
VV10 and rVV10 nonlocal correlation on uniform grids

E_nl = beta N + 1/2 int dr dr' n(r) Phi(r, r') n(r')

VV10 (O. A. Vydrov and T. Van Voorhis, JCP 133, 244103 (2010))
Phi(r, r') = -3/2 / [g g' (g+g')],  g = w0 R^2 + kappa,  R = |r-r'|

rVV10 (R. Sabatini, T. Gorni, S. de Gironcoli, PRB 87, 041108 (2013))
Phi(r, r') = -3/2 / [(kappa kappa')^{3/2} (q R^2+1) (q' R^2+1) (q R^2+q' R^2+2)]
'''

import ctypes
import numpy
import scipy.interpolate
from pyscf import lib
from pyscf.lib import logger
from pyscf.dft import numint
from pyscf.dft.numint import libdft
from pyscf.pbc import tools

# VV10: the kernel minus its long-range model
# -3/2 / [w0 w0' (w0+w0') (R^2+c^2)^3] is summed in real space for R < R_CUT
# (Bohr), the model by FFT with NFREQ frequencies
R_CUT = 14.
NFREQ = 64
# The real-space sum sorts the grid points into blocks of BLKSIZE^3 points
BLKSIZE = 4

def _vv10_w0_kappa(n, gamma, nlc_pars):
    # kappa = b 3pi/2 (n/9pi)^(1/6)
    # w0 = sqrt(C |grad n/n|^4 + 4pi n/3)
    Pi43 = 4. * numpy.pi / 3.
    Bvv, Cvv = nlc_pars
    Kvv = Bvv * 1.5 * numpy.pi * ((9. * numpy.pi)**(-1./6.))
    kappa = Kvv * n**(1./6.)
    w0tmp = Cvv * gamma**2 / n**4
    w0 = (w0tmp + Pi43 * n)**.5
    dw0dn = (0.5 * Pi43 * n - 2 * w0tmp) / (n * w0)
    dw0dg = Cvv * gamma / (n**4 * w0)
    dkappadn = kappa / (6 * n)
    return w0, dw0dn, dw0dg, kappa, dkappadn

def _vv10_damping(n, w0, kappa, weight):
    ngrids = n.size
    nw = n * weight
    M = numpy.empty((ngrids, 5))
    libdft.VXC_vv10nlc_pbc_moments(M.ctypes.data_as(ctypes.c_void_p),
                                   w0.ctypes.data_as(ctypes.c_void_p),
                                   kappa.ctypes.data_as(ctypes.c_void_p),
                                   nw.ctypes.data_as(ctypes.c_void_p),
                                   ctypes.c_int(ngrids))
    # c^2 = N/(3D), D = sum_rr' nw nw' P, N = sum_rr' nw nw' P H with
    # P = 1/[w0 w0' (w0+w0')], H = kappa/w0 + kappa'/w0' + (kappa+kappa')/(w0+w0')
    D3 = 3 * nw.dot(M[:,0])
    c2 = nw.dot(M[:,1]) / D3
    dc2dn = (2 * M[:,1] - 6 * c2 * M[:,0]) / D3
    dc2dw0 = n * (6 * c2 * M[:,2] - 2 * (M[:,3] + M[:,4])) / D3
    dc2dkappa = n * 2 * M[:,2] / D3
    return c2, dc2dn, dc2dw0, dc2dkappa

def _vv10_sr(cell, mesh, mask, w0, kappa, nw, c2):
    '''Short-range part of VV10 (kernel minus model, R < R_CUT) in real space'''
    ngrids = w0.size
    coords = cell.get_uniform_grids(mesh, wrap_around=False)[mask]
    # Sort the grid points into blocks of BLKSIZE^3 neighbouring points of the
    # mesh. A block out of range of a grid point is skipped as a whole.
    idx = numpy.unravel_index(numpy.where(mask)[0], mesh)
    blk_id = numpy.ravel_multi_index([i // BLKSIZE for i in idx], mesh)
    order = numpy.argsort(blk_id, kind='stable')
    blk_loc = numpy.unique(blk_id[order], return_index=True)[1]
    blk_loc = numpy.append(blk_loc, ngrids).astype(numpy.int32)
    coords = coords[order]
    lo = numpy.minimum.reduceat(coords, blk_loc[:-1])
    hi = numpy.maximum.reduceat(coords, blk_loc[:-1])
    blk_coords = (lo + hi) / 2
    blk_radius = numpy.linalg.norm(hi - lo, axis=1) / 2

    # Lattice vectors of the images within R_CUT of the sphere (center,
    # radius) around the grid points of the cell
    lo = lo.min(axis=0)
    hi = hi.max(axis=0)
    center = (lo + hi) / 2
    radius = numpy.linalg.norm(hi - lo) / 2
    rmax = R_CUT + 2 * radius
    b = cell.reciprocal_vectors(norm_to=1)
    nimgs = numpy.ceil(rmax * numpy.linalg.norm(b, axis=1)).astype(int)
    Ts = lib.cartesian_prod([numpy.arange(-i, i+1) for i in nimgs])
    Ls = numpy.dot(Ts, cell.lattice_vectors())
    Ls = Ls[numpy.linalg.norm(Ls, axis=1) < rmax]

    coords = numpy.asarray(coords.T, order='C')
    w0 = w0[order]
    kappa = kappa[order]
    nw = nw[order]
    out = numpy.empty((4, ngrids))
    libdft.VXC_vv10nlc_pbc(out[0].ctypes.data_as(ctypes.c_void_p),
                           out[1].ctypes.data_as(ctypes.c_void_p),
                           out[2].ctypes.data_as(ctypes.c_void_p),
                           out[3].ctypes.data_as(ctypes.c_void_p),
                           coords.ctypes.data_as(ctypes.c_void_p),
                           w0.ctypes.data_as(ctypes.c_void_p),
                           kappa.ctypes.data_as(ctypes.c_void_p),
                           nw.ctypes.data_as(ctypes.c_void_p),
                           blk_loc.ctypes.data_as(ctypes.c_void_p),
                           blk_coords.ctypes.data_as(ctypes.c_void_p),
                           blk_radius.ctypes.data_as(ctypes.c_void_p),
                           center.ctypes.data_as(ctypes.c_void_p),
                           ctypes.c_double(radius),
                           Ls.ctypes.data_as(ctypes.c_void_p),
                           ctypes.c_double(R_CUT), ctypes.c_double(c2),
                           ctypes.c_int(blk_radius.size),
                           ctypes.c_int(Ls.shape[0]), ctypes.c_int(ngrids))
    # back to the order of the mesh
    F, U, W, D = out[:,numpy.argsort(order)]
    return F, U, W, D

def _vv10_lr(cell, mesh, mask, n, w0, c2):
    '''Long-range part of VV10 (model, all R) by FFT'''
    # Fourier transforms of 1/(R^2+c^2)^3 and 1/(R^2+c^2)^4
    c = c2**.5
    cG = c * numpy.linalg.norm(cell.get_Gv(mesh), axis=1)
    phi3 = numpy.pi**2 / (4 * c**3) * (1 + cG) * numpy.exp(-cG)
    phi4 = numpy.pi**2 / (24 * c**5) * (3 + 3*cG + cG**2) * numpy.exp(-cG)

    # Gauss-Legendre quadrature in x for the integral over xi = xi0 (1+x)/(1-x)
    x, wx = numpy.polynomial.legendre.leggauss(NFREQ)
    xi0 = numpy.median(w0)
    xi = xi0 * (1 + x) / (1 - x)
    wxi = 2 / numpy.pi * wx * 2 * xi0 / (1 - x)**2

    F = numpy.zeros_like(n)
    W = numpy.zeros_like(n)
    D = numpy.zeros_like(n)
    theta = numpy.zeros(mask.size)
    for i in range(NFREQ):
        # u(r) = int phi(|r-r'|) theta(r') dr', theta = n/(w0^2+xi^2)
        f = 1 / (w0**2 + xi[i]**2)
        theta[mask] = n * f
        theta_G = tools.fft(theta, mesh)
        u3 = tools.ifft(theta_G * phi3, mesh).real[mask]
        u4 = tools.ifft(theta_G * phi4, mesh).real[mask]
        F += wxi[i] * f * u3
        W += wxi[i] * 2 * w0 * f**2 * u3
        D += wxi[i] * f * u4
    return -1.5 * F, W, D

def vv10nlc(rho, cell, mesh, nlc_pars, verbose=None):
    '''VV10 energy density and potential on a uniform grid.

    Args:
        rho : (4, ngrids) array
            Density and its gradient on the uniform grid of `mesh`, in the
            order of cell.get_uniform_grids(mesh).
        cell : the Cell object (for the lattice vectors).
        mesh : (3,) ints
        nlc_pars : (b, C)

    Returns:
        exc, vxc in the convention of pyscf.dft.numint._vv10nlc:
        E_nl = sum_r w(r) rho(r) exc(r), vxc = (dE/drho, dE/dsigma).
    '''
    log = logger.new_logger(cell, verbose)
    t0 = (logger.process_clock(), logger.perf_counter())
    ngrids = rho.shape[1]
    assert ngrids == numpy.prod(mesh)
    exc = numpy.zeros(ngrids)
    vxc = numpy.zeros((2, ngrids))

    # neglect points with negligible density (vacuum)
    thresh = 1e-8
    mask = rho[0] >= thresh
    if not numpy.any(mask):
        return exc, vxc
    # non-vacuum density and gradient
    n = rho[0,mask]
    gamma = numpy.einsum('xg,xg->g', rho[1:4,mask], rho[1:4,mask])

    # local quantities of VV10, and Beta, which makes E_nl vanish for a
    # uniform density
    w0, dw0dn, dw0dg, kappa, dkappadn = _vv10_w0_kappa(n, gamma, nlc_pars)
    Bvv = nlc_pars[0]
    Beta = ((3. / (Bvv * Bvv))**(0.75)) / 32.

    # damping of the long-range model, from the density
    weight = cell.vol / ngrids
    c2, dc2dn, dc2dw0, dc2dkappa = _vv10_damping(n, w0, kappa, weight)
    t1 = log.timer_debug1('VV10 damping', *t0)

    # F, U, W of pyscf.dft.numint._vv10nlc: the kernel minus the model in
    # real space, plus the model by FFT
    F, U, W, D = _vv10_sr(cell, mesh, mask, w0, kappa, n * weight, c2)
    t1 = log.timer_debug1('VV10 short-range part', *t1)
    F_lr, W_lr, D_lr = _vv10_lr(cell, mesh, mask, n, w0, c2)
    t1 = log.timer_debug1('VV10 long-range part', *t1)
    F += F_lr
    W += W_lr
    # Beyond R_CUT the model stands for the kernel, so that E_nl depends on
    # the density through c^2 as well
    dEdc2 = 2.25 * weight * n.dot(D_lr - D)

    exc[mask] = Beta + .5 * F
    vxc[0,mask] = (Beta + F + 1.5 * n * (U * dkappadn + W * dw0dn)
                   + dEdc2 * (dc2dn + dc2dw0 * dw0dn + dc2dkappa * dkappadn))
    vxc[1,mask] = 1.5 * n * W * dw0dg + dEdc2 * dc2dw0 * dw0dg
    log.timer_debug1('VV10', *t0)
    return exc, vxc

# rVV10: q mesh interpolation parameters
Q_MIN = 1e-4
Q_CUT = 0.5
NQ = 20
Q_MESH = Q_MIN * (Q_CUT / Q_MIN) ** (numpy.arange(NQ) / (NQ - 1.))

def _saturate_q(q, q_cut=Q_CUT, q_min=Q_MIN, m_cut=12):
    '''Smooth saturation q_cut * (1 - exp(-sum_m (q/q_cut)^m/m)) and its
    derivative with respect to q. Values below q_min are set to q_min.'''
    x = q / q_cut
    s = numpy.zeros_like(q)
    ds = numpy.zeros_like(q)
    xm = numpy.ones_like(q)
    for m in range(1, m_cut+1):
        ds += xm
        xm = xm * x
        s += xm / m
    e = numpy.exp(-s)
    qs = q_cut * (1 - e)
    dqs = e * ds
    small = qs < q_min
    qs[small] = q_min
    dqs[small] = 0
    return qs, dqs

def _spline_basis(q, q_mesh=Q_MESH):
    nq = len(q_mesh)
    spl = scipy.interpolate.CubicSpline(numpy.log(q_mesh), numpy.eye(nq),
                                        bc_type='natural')
    lnq = numpy.log(q)
    p = spl(lnq).T
    dp = spl(lnq, 1).T / q
    return p, dp

def _kernel_G(qa, qb, G):
    '''Fourier transform of phi(R) = -3/2 / [(qa R^2+1)(qb R^2+1)((qa+qb) R^2+2)]

    With FT[1/(R^2+mu^2)] = 2 pi^2 exp(-mu G)/G and
    FT[1/(R^2+mu^2)^3] = pi^2 (1+mu G) exp(-mu G)/(4 mu^3).
    '''
    G = numpy.asarray(G, dtype=float)
    if qa == qb:
        mu = qa**-.5
        return -3*numpy.pi**2/16 * qa**-1.5 * (1 + mu*G) * numpy.exp(-mu*G)
    # phi = -3/2 sum_i c_i / (R^2 + mu_i^2), sum_i c_i = 0
    d2 = (qa - qb)**2
    c = (qa / d2, qb / d2, -(qa + qb) / d2)
    mu = (qa**-.5, qb**-.5, (2. / (qa + qb))**.5)
    # sum_i c_i exp(-mu_i G)/G. The 1/G parts cancel (sum_i c_i = 0): for
    # small G, use (exp(-mu G) - 1)/G (-> -mu at G = 0) to avoid the
    # cancellation; for large G, where all exp(-mu_i G) are small, the plain
    # form avoids amplifying round-off of the canceling -1/G terms.
    small_G = G * min(mu) < 1
    Gnz = numpy.where(G > 0, G, 1.)
    out = numpy.zeros_like(G)
    for ci, mui in zip(c, mu):
        f_small = numpy.where(G > 0, numpy.expm1(-mui*Gnz)/Gnz, -mui)
        f_large = numpy.exp(-mui*Gnz) / Gnz
        out += ci * numpy.where(small_G, f_small, f_large)
    return -3 * numpy.pi**2 * out

def _rps_convolve(theta_a, cell, mesh, kernel_G):
    nq = len(theta_a)
    theta_G = tools.fft(theta_a, mesh)
    Gnorm = numpy.linalg.norm(cell.get_Gv(mesh), axis=1)
    Guniq, inverse = numpy.unique(numpy.round(Gnorm, 12), return_inverse=True)
    u_G = numpy.zeros_like(theta_G)
    for a in range(nq):
        for b in range(a, nq):
            phi = kernel_G(a, b, Guniq)[inverse]
            u_G[a] += phi * theta_G[b]
            if a != b:
                u_G[b] += phi * theta_G[a]
    theta_G = None
    return tools.ifft(u_G, mesh).real

def rvv10nlc(rho, cell, mesh, nlc_pars, verbose=None):
    '''rVV10 energy density and potential on a uniform grid.

    Args:
        rho : (4, ngrids) array
            Density and its gradient on the uniform grid of `mesh`, in the
            order of cell.get_uniform_grids(mesh).
        cell : the Cell object (for the reciprocal lattice vectors).
        mesh : (3,) ints
        nlc_pars : (b, C)

    Returns:
        exc, vxc in the convention of pyscf.dft.numint._vv10nlc:
        E_nl = sum_r w(r) rho(r) exc(r), vxc = (dE/drho, dE/dsigma).
    '''
    log = logger.new_logger(cell, verbose)
    t0 = (logger.process_clock(), logger.perf_counter())
    ngrids = rho.shape[1]
    assert ngrids == numpy.prod(mesh)
    exc = numpy.zeros(ngrids)
    vxc = numpy.zeros((2, ngrids))

    # neglect points with negligible density (vacuum)
    thresh = 1e-8
    mask = rho[0] >= thresh
    if not numpy.any(mask):
        return exc, vxc
    # non-vacuum density and gradient
    n = rho[0,mask]
    gamma = numpy.einsum('xg,xg->g', rho[1:4,mask], rho[1:4,mask])

    # local quantities of rVV10, and Beta, which makes E_nl vanish for a
    # uniform density
    q, dqdn, dqdg, theta, dthetadn = numint._rvv10_q_theta(n, gamma, nlc_pars)
    Bvv = nlc_pars[0]
    Beta = ((3. / (Bvv * Bvv))**(0.75)) / 32.
    # Map q0 into the range of the q mesh: q0 is saturated smoothly towards
    # Q_CUT (q ~ q0 for q0 < 3, standard vdW-DF convention) and set to Q_MIN
    # below Q_MIN (only reached in near-vacuum)
    q, dqs = _saturate_q(q)

    # Split theta over the q mesh with the spline weights p_a(q), then
    # u_a(r) = sum_b int phi_ab(|r-r'|) theta_b(r') dr' by FFT
    p, dp = _spline_basis(q)
    theta_a = numpy.zeros((NQ, ngrids))
    theta_a[:,mask] = p * theta
    u = _rps_convolve(theta_a, cell, mesh,
                      lambda a, b, G: _kernel_G(Q_MESH[a], Q_MESH[b], G))[:,mask]
    theta_a = None

    # pu(r) = int phi(q, q', |r-r'|) theta(r') dr'
    # E_nl = int n Beta + 1/2 int theta pu
    pu = numpy.einsum('an,an->n', p, u)
    dpu = numpy.einsum('an,an->n', dp, u) * dqs
    exc[mask] = Beta + .5 * theta * pu / n
    vxc[0,mask] = Beta + dthetadn * pu + theta * dpu * dqdn
    vxc[1,mask] = theta * dpu * dqdg
    log.timer_debug1('rVV10 by FFT', *t0)
    return exc, vxc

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

'''
rVV10 (R. Sabatini, T. Gorni, S. de Gironcoli, PRB 87, 041108 (2013))
modifies the VV10 kernel so that it depends on the two points only through
q = omega_0/kappa,

Phi(r, r') = -3/2 / [(kappa kappa')^{3/2} (q R^2+1) (q' R^2+1) (q R^2+q' R^2+2)]

With theta = n kappa^{-3/2} and a cubic-spline
interpolation of the kernel in q (Roman-Perez and Soler, PRL 103, 096102
(2009)),

E_nl = beta N + 1/2 sum_ab int dr dr' theta_a(r) phi_ab(|r-r'|) theta_b(r'),
theta_a(r) = theta(r) p_a(q(r)),
'''

import numpy
import scipy.interpolate
from pyscf.lib import logger
from pyscf.pbc import tools

# (b, C) of the functionals with the rVV10 kernel in
# pyscf.scf.dispersion._pbc_nlc_functionals
NLC_PARAMETERS = {
    'rvv10': (6.3, 0.0093),
    'wb97x-rv': (6.2, 0.01),
    'wb97m-rv': (6.2, 0.01),
    'b97m-rv': (6.0, 0.01),
}

# q mesh interpolation parameters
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
    '''Cubic-spline (natural, in ln q) cardinal functions p_a(q) on q_mesh and
    their derivatives dp_a/dq. Returns two (len(q_mesh), len(q)) arrays.'''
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
    '''u_a(r) = sum_b int dr' phi_ab(|r-r'|) theta_b(r') by FFT, for periodic
    theta_b on the uniform grid of mesh. kernel_G(a, b, G) returns the Fourier
    transform of the (symmetric) kernel phi_ab at |G| = G.'''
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

    # compute local quantities of VV10
    # kappa = b 3pi/2 (n/9pi)^(1/6)
    # w0 = sqrt(C |grad n/n|^4 + 4pi n/3)
    # and Beta, which makes E_nl vanish for a uniform density
    Pi43 = 4. * numpy.pi / 3.
    Bvv, Cvv = nlc_pars
    Kvv = Bvv * 1.5 * numpy.pi * ((9. * numpy.pi)**(-1./6.))
    Beta = ((3. / (Bvv * Bvv))**(0.75)) / 32.
    kappa = Kvv * n**(1./6.)
    w0tmp = Cvv * gamma**2 / n**4
    w0 = (w0tmp + Pi43 * n)**.5
    q = w0 / kappa
    dqdn = (0.5 * Pi43 * n - 2 * w0tmp) / (n * w0 * kappa) - q / (6 * n)
    dqdg = Cvv * gamma / (n**4 * w0 * kappa)
    # Map q0 into the range of the q mesh: q0 is saturated smoothly towards
    # Q_CUT (q ~ q0 for q0 < 3, standard vdW-DF convention) and set to Q_MIN
    # below Q_MIN (only reached in near-vacuum)
    q, dqs = _saturate_q(q)
    theta = n * kappa**-1.5
    dthetadn = .75 * theta / n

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

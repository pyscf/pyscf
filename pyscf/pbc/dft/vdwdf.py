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
vdW-DF nonlocal correlation on uniform grids by FFT

    E_c^nl = 1/2 int dr dr' n(r) phi(q0(r) |r-r'|, q0(r') |r-r'|) n(r')

with the kernel phi(d1, d2) of M. Dion et al., PRL 92, 246401 (2004) and
q0 = kF - (4 pi/3) eps_c^LDA - Z_ab/9 s^2 kF (Z_ab = -0.8491 for vdW-DF,
-1.887 for vdW-DF2, K. Lee et al. PRB 82, 081101 (2010)), evaluated with
the interpolation of G. Roman-Perez and J. M. Soler, PRL 103, 096102 (2009).

Only total density is used.

TO-DO: Implement spin-polarized vdW-DF
'''

import ctypes
import functools
import numpy
import scipy.interpolate
import scipy.special
from pyscf.lib import logger
from pyscf.dft import libxc
from pyscf.dft.numint import libdft
from pyscf.pbc.dft import vv10

ZAB = {'VDW-DF': -0.8491, 'VDW-DF2': -1.887}

# q mesh interpolation parameters
Q_MIN = 1e-2
Q_CUT = 5.
NQ = 30
Q_MESH = Q_MIN * (Q_CUT / Q_MIN) ** (numpy.arange(NQ) / (NQ - 1.))

# Beyond D_ASYM (both d1 and d2), replace numerical kernel with its asymptotic
# form -C/(d1^2 d2^2 (d1^2+d2^2)), C = 12 (4 pi/9)^3.
D_ASYM = 12.
C_ASYM = 12 * (4 * numpy.pi / 9)**3

# Reduced reciprocal distances k/q of the tabulated F_m.
KAPPA_MIN = 1e-3
KAPPA_MAX = 300.

def _wtilde(a, b):
    '''a^2 b^2 W(a,b) of Dion et al., with a series for small a or b'''
    A, B = numpy.meshgrid(a, b, indexing='ij')
    sa, ca, sb, cb = numpy.sin(A), numpy.cos(A), numpy.sin(B), numpy.cos(B)
    with numpy.errstate(divide='ignore', invalid='ignore'):
        num = ((3-A*A)*B*cb*sa + (3-B*B)*A*ca*sb + (A*A+B*B-3)*sa*sb
               - 3*A*B*ca*cb)
        out = 2 * num / (A * B)
    def series(x, y):
        # 2 N(x,y)/(x y) to O(x^4); N = x^3 y^2 sin(y)/3
        #                             + x^5 (y cos(y)/15 - sin(y) (2+y^2)/30)
        sy, cy = numpy.sin(y), numpy.cos(y)
        return 2 * (x*x*y*sy/3 + x**4 * (cy/15 - sy*(2+y*y)/(30*y)))
    small_a = A < 1e-2
    out[small_a] = series(A[small_a], B[small_a])
    small_b = (B < 1e-2) & ~small_a
    out[small_b] = series(B[small_b], A[small_b])
    return out

def _gauss_legendre_panels(edges, nper):
    x, w = numpy.polynomial.legendre.leggauss(nper)
    e0, e1 = edges[:-1, None], edges[1:, None]
    return ((e1-e0)/2 * x + (e1+e0)/2).ravel(), ((e1-e0)/2 * w).ravel()

@functools.lru_cache(1)
def _dion_quadrature():
    '''Integration points a and weights 2/pi^2 w_a w_b a^2 b^2 W(a,b).
    Panels are graded towards a = 0, where the integrand varies on the scale
    of d; a_max = 256 converges the kernel to ~1e-4 relative up to d = 30.'''
    edges = numpy.concatenate([[0.], numpy.geomspace(1e-4, 1., 17),
                               numpy.arange(2., 256.5, 1.)])
    a, wa = _gauss_legendre_panels(edges, 8)
    wW = 2 / numpy.pi**2 * wa[:,None] * wa[None,:] * _wtilde(a, a)
    return a, numpy.ascontiguousarray(wW)

def dion_kernel(d1, d2):
    '''The vdW-DF kernel phi(d1, d2) of Dion et al.'''
    d1, d2 = numpy.broadcast_arrays(numpy.asarray(d1, dtype=float),
                                    numpy.asarray(d2, dtype=float))
    shape = d1.shape
    d1 = numpy.ascontiguousarray(d1.ravel())
    d2 = numpy.ascontiguousarray(d2.ravel())
    out = numpy.empty(d1.size)
    asym = numpy.minimum(d1, d2) >= D_ASYM
    out[asym] = -C_ASYM / (d1[asym]**2 * d2[asym]**2 * (d1[asym]**2 + d2[asym]**2))
    idx = numpy.where(~asym)[0]
    if idx.size > 0:
        a, wW = _dion_quadrature()
        x1 = numpy.ascontiguousarray(d1[idx])
        x2 = numpy.ascontiguousarray(d2[idx])
        phi = numpy.empty(idx.size)
        libdft.VDW_DF_kernel(
            phi.ctypes.data_as(ctypes.c_void_p),
            x1.ctypes.data_as(ctypes.c_void_p), x2.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int(idx.size), a.ctypes.data_as(ctypes.c_void_p),
            wW.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(a.size))
        out[idx] = phi
    return out.reshape(shape)

def _asymptotic_tail(kappa, c, D=D_ASYM):
    '''int_D^inf 4 pi d^2 j0(kappa d) (-c/d^6) dd, by integrating
    int_D^inf sin(kappa x) x^-n dx by parts down to the sine/cosine integrals'''
    kappa = numpy.asarray(kappa, dtype=float)
    out = numpy.empty_like(kappa)
    small = kappa * D < 1e-3
    out[small] = -4 * numpy.pi * c / (3 * D**3)
    k = kappa[~small]
    x = k * D
    si, ci = scipy.special.sici(x)
    js = numpy.pi / 2 - si
    jc = -ci
    s, co = numpy.sin(x), numpy.cos(x)
    for n in range(2, 6):
        js, jc = (s / ((n-1) * D**(n-1)) + k / (n-1) * jc,
                  co / ((n-1) * D**(n-1)) - k / (n-1) * js)
    out[~small] = -4 * numpy.pi * c * js / k
    return out

def _radial_transform(rho, kappa):
    '''F(kappa) = int_0^inf 4 pi d^2 j0(kappa d) phi(d, rho d) dd'''
    knots = numpy.geomspace(1e-4, D_ASYM, 160)
    spl = scipy.interpolate.CubicSpline(numpy.log(knots),
                                        dion_kernel(knots, rho*knots),
                                        bc_type='natural')
    # Panels of 0.0125 resolve j0(kappa d) up to kappa = KAPPA_MAX
    edges = numpy.concatenate([[0.], numpy.geomspace(1e-5, 1e-2, 13),
                               numpy.arange(1e-2+.0125, D_ASYM+1e-9, .0125)])
    d, wd = _gauss_legendre_panels(edges, 8)
    f = 4 * numpy.pi * wd * d * d * spl(numpy.log(d))
    F = numpy.empty(kappa.size)
    for p0 in range(0, kappa.size, 64):
        p1 = min(p0 + 64, kappa.size)
        F[p0:p1] = numpy.sinc(numpy.outer(kappa[p0:p1], d) / numpy.pi).dot(f)
    return F + _asymptotic_tail(kappa, C_ASYM / (rho**2 * (1 + rho**2)))

@functools.lru_cache(1)
def _kernel_table():
    '''F_m(0) and cubic splines of F_m in ln(kappa), m = 0..NQ-1'''
    kappa = numpy.concatenate([[0.], numpy.geomspace(KAPPA_MIN, KAPPA_MAX, 400)])
    table = []
    for m in range(NQ):
        F = _radial_transform(Q_MESH[m] / Q_MESH[0], kappa)
        spl = scipy.interpolate.CubicSpline(numpy.log(kappa[1:]), F[1:])
        table.append((F[0], spl))
    return table

def _kernel_G(a, b, G):
    '''Fourier transform of phi(q_a R, q_b R) at |G| = G'''
    lo = min(a, b)
    F0, spl = _kernel_table()[abs(a-b)]
    q = Q_MESH[lo]
    kappa = numpy.asarray(G) / q
    out = spl(numpy.log(numpy.clip(kappa, KAPPA_MIN, KAPPA_MAX)))
    out[kappa == 0] = F0
    big = kappa > KAPPA_MAX
    out[big] = spl(numpy.log(KAPPA_MAX)) * (KAPPA_MAX / kappa[big])**3
    return out / q**3

def vdwdf_nlc(rho, cell, mesh, zab, verbose=None):
    '''vdW-DF nonlocal correlation energy density and potential on a uniform
    grid.

    Args:
        rho : (4, ngrids) array
            Density and its gradient on the uniform grid of `mesh`, in the
            order of cell.get_uniform_grids(mesh).
        cell : the Cell object (for the reciprocal lattice vectors).
        mesh : (3,) ints
        zab : float
            Z_ab of the gradient correction in q0: -0.8491 (vdW-DF) or
            -1.887 (vdW-DF2).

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
    sigma = numpy.einsum('xg,xg->g', rho[1:4,mask], rho[1:4,mask])

    # compute q0 (local response wavevector) and its derivatives with respect to
    # n and sigma for the potential
    # q0 = kF - 4pi/3 eps_c^LDA - Z_ab/9 s^2 kF, with s^2 = sigma / (4 kF^2 n^2),
    kF = (3 * numpy.pi**2 * n)**(1./3)
    eps_c, vc = libxc.eval_xc('LDA_C_PW', n, spin=0, deriv=1)[:2]
    deps_c = (vc[0] - eps_c) / n
    q0 = kF - 4*numpy.pi/3 * eps_c - zab * sigma / (36 * kF * n**2)
    dq0dn = (kF / (3*n) - 4*numpy.pi/3 * deps_c
             + 7 * zab * sigma / (108 * kF * n**3))
    dq0ds = -zab / (36 * kF * n**2)

    # Map q0 into the range of the q mesh: q0 is saturated smoothly towards
    # Q_CUT (q ~ q0 for q0 < 3, standard vdW-DF convention) and set to Q_MIN
    # below Q_MIN (only reached in near-vacuum)
    q, dqs = vv10._saturate_q(q0, Q_CUT, Q_MIN)

    # Split the density over the q mesh: theta_a(r) = n(r) p_a(q(r)), where
    # p_a are the cubic-spline interpolation weights of the mesh points
    p, dp = vv10._spline_basis(q, Q_MESH)
    theta_a = numpy.zeros((NQ, ngrids))
    theta_a[:,mask] = p * n
    t1 = log.timer_debug1('vdW-DF q0', *t0)
    # The kernel table is built once per process; called here to time it separately
    _kernel_table()
    t1 = log.timer_debug1('vdW-DF kernel table', *t1)
    u = vv10._rps_convolve(theta_a, cell, mesh, _kernel_G)[:,mask]
    theta_a = None

    # pu(r) = int phi(q(r)|r-r'|, q(r')|r-r'|) n(r') dr', so E_nl = 1/2 int n pu
    pu = numpy.einsum('an,an->n', p, u)
    dpu = numpy.einsum('an,an->n', dp, u) * dqs
    exc[mask] = .5 * pu
    vxc[0,mask] = pu + n * dpu * dq0dn
    vxc[1,mask] = n * dpu * dq0ds
    log.timer_debug1('vdW-DF by FFT', *t0)
    return exc, vxc

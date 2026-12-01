import h5py
import matplotlib.pyplot as plt
import numpy as np
import scipy.special as sp

# minimum spin for full formulas to work before taking limits.
# theta integrals: with the cancellation-free u_plus, u_minus in uplus_uminus, the full
# formulas hold down to a ~ 1e-8, below which the dropped O(a^2) terms are under roundoff
MINSPIN_TH = 1.e-8

# r integrals: below this spin the I_minus term in r_integrate is dropped (its contribution
# is O(a^2)): its case-3 representation degenerates as r_minus -> r_2 (both -> 0 as a -> 0,
# r_2 ~ u_plus r_minus); computed accurately down to a ~ 1e-6, NaN by a ~ 1e-7
MINSPIN_R = 1.e-6

# kept for off_equatorial_lensing.py, which imports MINSPIN for its small-spin eta clamp
MINSPIN = MINSPIN_TH

# small number
EP = 1.e-12


class Geodesics:

    def __init__(self,a, observer_coords, image_coords, mino_times, affine_times, geo_coords):
        # TODO add some consistency checks

        self.a = a
        self.observer_coords = observer_coords
        self.image_coords = image_coords
        self.mino_times = mino_times
        self.affine_times = affine_times
        self.geo_coords = geo_coords

        return

    # observer
    @property
    def t_o(self):
        return self.observer_coords[0]
    @property
    def r_o(self):
        return self.observer_coords[1]
    @property
    def th_o(self):
        return self.observer_coords[2]
    @property
    def ph_o(self):
        return self.observer_coords[3]

    # image
    @property
    def alpha(self):
        return self.image_coords[0]
    @property
    def beta(self):
        return self.image_coords[1]
    @property
    def npix(self):
        return len(self.alpha)
    @property
    def lam(self):
        return -self.alpha*obs_trig(self.th_o)[0]
    @property
    def eta(self):
        return (self.alpha**2 - self.a**2)*obs_trig(self.th_o)[1]**2 + self.beta**2
    @property
    def n_poloidal(self): # fractional number of poloidal orbits
        n_poloidal = n_poloidal_orbits(self.a, self.th_o, self.alpha, self.beta, self.tausteps)
        return n_poloidal
    @property
    def nmax_eq(self): # number of equatorial crossings
        nmax_eq = n_equatorial_crossings(self.a, self.th_o, self.alpha, self.beta, self.tautot)
        return nmax_eq

    # geodeiscs
    @property
    def tausteps(self):
        return self.mino_times
    @property
    def tautot(self):
        return self.mino_times[-1]
    @property
    def affinesteps(self):
        return self.affine_times
    @property
    def t_s(self):
        return self.geo_coords[0]
    @property
    def r_s(self):
        return self.geo_coords[1]
    @property
    def th_s(self):
        return self.geo_coords[2]
    @property
    def ph_s(self):
        return self.geo_coords[3]
    @property
    def sig_s(self):
        return self.affine_times

    def plotgeos(self,xlim=12,rmax=15,nplot=None,ngeoplot=50,plot_disk=True,
                 plot_inside_cc=True, plot_outside_cc=True,
                 n_label='equatorial', fig=None, ax=None):

        a = self.a
        th_o = self.th_o
        r_s = self.r_s
        th_s = self.th_s
        ph_s = self.ph_s
        tausteps = self.tausteps

        # numbering by n
        if n_label=='poloidal':
            nmax_eq = np.floor(self.n_poloidal[-1])
        else:
            nmax_eq = self.nmax_eq

        # adjust numbering by one
        nmax_eq += 1

        # horizon
        rplus  = 1 + np.sqrt(1-a**2)

        # convert to cartesian for plotting
        x_s = r_s * np.cos(ph_s) * np.sin(th_s)
        y_s = r_s * np.sin(ph_s) * np.sin(th_s)
        z_s = r_s * np.cos(th_s)

        if ax is None: # ax must be a 3d axes if given
            if fig is None:
                fig = plt.figure()
            ax = fig.add_subplot(projection='3d')
        u, v = np.mgrid[0:2 * np.pi:30j, 0:np.pi:20j]
        ax.plot_surface(rplus*np.cos(u) * np.sin(v),  rplus*np.sin(u) * np.sin(v),  rplus*np.cos(v), color='black')

        if plot_disk:
            rr, thth = np.mgrid[0:xlim, 0:2*np.pi:20j]
            xx = rr*np.cos(thth); yy = rr*np.sin(thth)
            zz = np.zeros(xx.shape)
            ax.plot_surface(xx, yy, zz, alpha=0.5)

        ax.set_xlim(-xlim,xlim)
        ax.set_ylim(-xlim,xlim)
        ax.set_zlim(-xlim,xlim)
        ax.auto_scale_xyz([-xlim, xlim], [-xlim, xlim], [-xlim, xlim])
        ax.set_axis_off()


        rmax2 = 3*rmax
        x_o = rmax2 * np.cos(0) * np.sin(th_o)
        y_o = rmax2 * np.sin(0) * np.sin(th_o)
        z_o = rmax2 * np.cos(th_o)
        ax.plot3D([0,x_o],[0,y_o],[0,z_o],'black',ls='dashed')

        maxwraps = int(np.nanmax(nmax_eq))
        colors = ['dimgrey','b','g','orange','r','m','c','y']

        print('maxwraps ', maxwraps)
        if nplot is None:
            #nloop = np.min((maxwraps+1,len(colors)))
            # always include j = 0: it also holds the rays flagged as never crossing (nmax_eq = -1),
            # e.g. the beta = 0 row edge-on, where every ray stays in the equatorial plane and maxwraps = -1
            nloop = np.min((max(maxwraps,0)+1,len(colors)))
            nplot = range(nloop)
        else:
            nplot = np.array([nplot]).flatten()

        for j in nplot:
            if j==0:
                mask = (nmax_eq==0) + (nmax_eq==-1)
            else:
                mask = (nmax_eq==j)

            if not plot_inside_cc: #TODO make nicer
                mask *= (r_s[-1] > 10)
            if not plot_outside_cc:
                mask *= (r_s[-1] < 10)
            if np.sum(mask)==0: continue

            color = colors[j]
            if j==-1: color=colors[0]

            xs = x_s[:,mask];ys = y_s[:,mask];zs = z_s[:,mask]
            rs = r_s[:,mask];tau = tausteps[:,mask]
            #trim = xs.shape[-1]//int(np.floor(ngeoplot*xs.shape[-1]/self.npix))

            if ngeoplot is not None:
                trim = max(int(xs.shape[-1]/ngeoplot), 1)
            else:
                trim = 0

            if (xs.shape[-1] < 5 or j>=4 or trim==0):
                geos = range(xs.shape[-1])
            else:
                geos = range(0,xs.shape[-1],trim)

            for i in geos:
                x = xs[:,i]; y=ys[:,i]; z=zs[:,i]
                mask = ((rs[:,i] < rmax) + (tau[:,i] < .5*tau[-1,i]))
                mask *= rs[:,i] < rmax2
                x = x[mask]; y = y[mask]; z = z[mask]
                ax.plot3D(x,y,z,color)
            # do the last geodesic too #TODO WHAT SPACING
            i = xs.shape[-1]-1
            #if i not in geos:
            #    x = xs[:,i]; y=ys[:,i]; z=zs[:,i]
            #    mask = rs[:,i] < rmax
            #    x = x[mask]; y = y[mask]; z = z[mask]
            #    ax.plot3D(x,y,z,color)
        return

    def savegeos(self,outfile=None,path='./'):
        if outfile is None:
            fname = path + f'a{self.a:0.2f}_th{self.th_o*180/np.pi:0.2f}_geo.h5'
        else:
            fname = outfile
        hf = h5py.File(fname,'w')
        hf.create_dataset('spin',data=self.a)

        hf.create_dataset('inc',data=self.th_o)
        hf.create_dataset('r_o',data=self.r_o)

        hf.create_dataset('alpha',data=self.alpha)
        hf.create_dataset('beta',data=self.beta)
        hf.create_dataset('t',data=self.t_s)
        hf.create_dataset('r',data=self.r_s)
        hf.create_dataset('theta',data=self.th_s)
        hf.create_dataset('phi',data=self.ph_s)
        hf.create_dataset('affine',data=self.sig_s)
        hf.create_dataset('mino',data=self.tausteps)
        #hf.create_dataset('eq_crossings',data=nmax_eq)
        #hf.create_dataset('frac_orbits',data=n_tot)
        hf.close()

def loadgeos(infile):
    hf = h5py.File(infile,'r')
    a = hf['spin'][()]
    r_o = hf['r_o'][()]
    th_o = hf['inc'][()]
    alpha = hf['alpha'][()]
    beta = hf['beta'][()]
    mino_times = hf['mino'][()]
    affine_times = hf['affine'][()]
    t_s = hf['t'][()]
    r_s = hf['r'][()]
    th_s = hf['theta'][()]
    ph_s = hf['phi'][()]
    hf.close()

    geos = Geodesics(a, [0,r_o,th_o,0], [alpha,beta], mino_times, affine_times, [t_s,r_s,th_s,ph_s])
    return geos

def angular_turning(a, th_o, lam, eta):
    """Calculate angular turning theta_pm points for a geodisic with conserved (lam,eta)"""

    # checks
    check_spin(a)
    check_inclination(th_o)
    if not isinstance(lam, np.ndarray): lam = np.array([lam]).flatten()
    if not isinstance(eta, np.ndarray): eta = np.array([eta]).flatten()
    if len(lam) != len(eta):
        raise Exception("lam, eta are different shapes!")

    (u_plus, u_minus, uratio, a2u_minus) = uplus_uminus(a,th_o,lam,eta)

    # angular turning points for normal motion
    th_plus = np.arccos(-np.sqrt(u_plus)) # this is GL 19a th_4
    th_minus = np.arccos(np.sqrt(u_plus)) # this is GL 19a th_1

    # for vortical motion, th_plus = th_2
    # assuming theta_0 is above the equator
    th_plus[eta<0] = np.arccos(np.sqrt(u_minus[eta<0]))

    # angular class
    thclass = np.zeros(lam.shape).astype(int)
    # eta < 0: ordinary motion between the turning points
    thclass[eta>0] = 1
    # eta > 0: vortical motion
    thclass[eta<0] = 2
    # eta == 0: limit of vortical motion in upper half plane unless th_o=90 and beta=0
    thclass[eta==0] = 3

    return(u_plus, u_minus, th_plus, th_minus, thclass)

@np.errstate(divide='ignore', invalid='ignore') # x/0, 0/0 in branches that are computed but not used
def uplus_uminus(a,th_o,lam,eta):
    """Calculate u_+, u_- and ratios u_+/u_-, a^2 u_+/u_-
       including in spin->0 limit"""

    # checks
    check_spin(a)
    check_inclination(th_o)
    if not isinstance(lam, np.ndarray): lam = np.array([lam]).flatten()
    if not isinstance(eta, np.ndarray): eta = np.array([eta]).flatten()
    if len(lam) != len(eta):
        raise Exception("lam, eta are different lengths!")

    if(np.abs(a)<MINSPIN_TH):  # spin 0 limit
        u_plus = eta / (eta + lam*lam)
        u_minus = u_plus
    else:
        #GL 19a Eqn 19
        #Delta_theta = 0.5*(1 - (eta + lam*lam)/(a*a))
        #u_plus = Delta_theta + np.sqrt(Delta_theta**2 + eta/(a*a))
        #u_minus = Delta_theta - np.sqrt(Delta_theta**2 + eta/(a*a))

        # roots of a^2 u^2 - (a^2 - eta - lam^2) u - eta = 0, without cancellation:
        # (the direct form loses digits like eps/a^2 as a -> 0, and eps/|eta| as eta -> 0)
        # first compute the larger-magnitude root directly,
        # then compute the other from u_plus*u_minus = -eta/a^2
        Atheta = a*a - eta - lam*lam #Delta_theta*2*a^2
        #Dtheta = np.sqrt(Atheta**2 + 4*a*a*eta)
        # discriminant >= 0 in the allowed region, = 0 on the constant-theta rays (GL19a 24): clamp roundoff
        Dtheta = np.sqrt(np.maximum(Atheta**2 + 4*a*a*eta, 0.))
        posmask = Atheta >= 0
        u_plus = np.empty(eta.shape)
        u_minus = np.empty(eta.shape)
        u_plus[posmask] = (Atheta + Dtheta)[posmask]/(2*a*a)
        u_minus[posmask] = -2*eta[posmask]/(Atheta + Dtheta)[posmask]
        u_minus[~posmask] = (Atheta - Dtheta)[~posmask]/(2*a*a)
        u_plus[~posmask] = -2*eta[~posmask]/(Atheta - Dtheta)[~posmask]

    # ensure th_o is inside the turning points [th_1,th_4] exactly
    mask = (np.cos(th_o)**2 - u_plus) > 0
    u_plus[mask] = np.cos(th_o)**2

    # ensure u_plus^2<=1 exactly
    mask = u_plus**2 > 1
    u_plus[mask] = 1

    # for geodesics with eta==0, exactly u_minus=0.
    # This breaks some equations for th integrals
    # bump up u_minus to a small value
    # TODO ok?
    u_minus[(u_minus==0)*(eta<0)]  =  EP
    u_minus[(u_minus==0)*(eta>=0)] = -EP

    # for vortical geodeiscs, ensure th_o is inside [th_minus, th_2] exactly
    maskm = (np.cos(th_o)**2 - u_minus[eta<0]) < 0
    mask = np.zeros(eta.shape).astype(bool)
    mask[eta<0] = maskm
    u_minus[mask] = np.cos(th_o)**2

    # compute ratio
    if(np.abs(a)<MINSPIN_TH):
        uratio = 0. * u_minus
        a2u_minus = -(eta+lam**2)
    else:
        uratio = u_plus/u_minus
        a2u_minus = a**2 * u_minus

    return (u_plus, u_minus, uratio, a2u_minus)

def psi_o_amplitude(a, th_o, beta, a2u_minus):
    """Observer amplitude Psi_o = arcsin(cos(th_o)/sqrt(u_plus))
       for ordinary motion (eta > 0), the argument of F, Pi, E in GL19a 29-31 at the observer.

       arcsin loses half the digits near a turning point (beta = 0), where its argument ~ 1.
       Instead use GL19a 18-19, sin^2(th_o) beta^2 = a^2 (u_plus - cos^2 th_o)(cos^2 th_o - u_minus), so
       tan(Psi_o) = cos(th_o)/sqrt(u_plus - cos^2 th_o) = N/(D sin(th_o)),
       with N = cos(th_o) sqrt(a^2 cos^2 th_o - a^2 u_minus) and D = |beta|.

       Returns (Psi_o, N, D): Psi_o = atan2(N, D sin(th_o)) is exact at turning points beta = 0
       and finite as a -> 0 (where a2u_minus -> -(eta + lam^2));
       N/D = sin(th_o) tan(Psi_o) stays finite on the axis (th_o = 0, pi) where Psi_o = +-pi/2.
       Inputs are assumed checked by the caller."""
    sin_o, cos_o = obs_trig(th_o) # exact at 0, pi/2, pi
    N = cos_o*np.sqrt(a**2*cos_o**2 - a2u_minus)
    D = np.abs(beta)
    return np.arctan2(N, D*sin_o), N, D

def upsilon_o_amplitude(a, th_o, beta, u_plus, u_minus):
    """Observer amplitude Up_o = arcsin(sqrt((cos^2 th_o - u_minus)/(u_plus - u_minus)))
       for vortical motion (eta < 0), GL19a 59, the argument of F, Pi, E in GL19a 56-58 at the observer.

       The sqrt or arcsin loses half the digits near either turning point (beta = 0).
       Instead use tan(Up_o) = sqrt(q/p), with p = u_plus - cos^2 th_o, q = cos^2 th_o - u_minus;
       compute the larger of p, q directly and the smaller from sin^2(th_o) beta^2 = a^2 p q (GL19a 18-19):
       tan(Up_o) = N/(D sin(th_o)), with (N, D) = (|a| q, |beta|) if p < q, else (|beta| sin^2 th_o, |a| p).

       Returns (Up_o, N, D): Up_o = atan2(N, D sin(th_o)) is exact at turning points (beta = 0);
       N/D = sin(th_o) tan(Up_o) stays finite on the axis (th_o = 0, pi) where Up_o = pi/2.
       Inputs are assumed checked by the caller."""
    sin_o, cos_o = obs_trig(th_o) # exact at 0, pi/2, pi
    p = np.maximum(u_plus - cos_o**2, 0) # p, q >= 0 for vortical rays;
    q = np.maximum(cos_o**2 - u_minus, 0) # clamp roundoff so Up_o stays in [0, pi/2]
    N = np.where(p<q, np.abs(a)*q, np.abs(beta)*sin_o**2)
    D = np.where(p<q, np.abs(beta), np.abs(a)*p)
    Up_o = np.arctan2(N, D*sin_o)
    # on the constant-theta rays (PNC and counter-rotating) u_plus = u_minus = cos^2(th_o) so Up_o = 0
    Up_o[u_plus==u_minus] = 0.
    N[u_plus==u_minus] = 0.
    return Up_o, N, D

@np.errstate(divide='ignore', invalid='ignore') # x/0, 0/0 in branches that are computed but not used
def radial_roots(a, lam, eta):
    """Calculate radial roots r1,r2,r3,r4, for a geodisic with conserved (lam,eta)"""

    # checks
    check_spin(a)
    if not isinstance(lam, np.ndarray): lam = np.array([lam]).flatten()
    if not isinstance(eta, np.ndarray): eta = np.array([eta]).flatten()
    if len(lam) != len(eta):
        raise Exception("lam, eta are different shapes!")

    # horizon radii
    rplus  = 1 + np.sqrt(1-a**2)
    rminus = 1 - np.sqrt(1-a**2)

    # solving the depressed quartic with coeffs A,B,C
    # GL 19a eq 78-81
    A = a**2 - eta - lam**2
    B = 2*(eta + (lam-a)**2) #>0
    C = -(a**2)*eta

    # solving the depressed resolvent cubic with coeffs P,Q
    # GL 19a eq 84-86
    P = -(A**2)/12. - C
    Q = (-A/3.)*((A**2)/36. - C) - (B**2)/8.

    # Cardano solution for the cubic gives real root xi0 = omegap + omegam - A/3.
    # GL 19a Eq 87, 90-91
    mDelta3 =  (4*(P**3) + 27*(Q**2)).astype(complex)
    omegap3 = -0.5*Q + np.sqrt(mDelta3/108.)
    omegam3 = -0.5*Q - np.sqrt(mDelta3/108.)
    omegap = my_cbrt(omegap3)
    omegam = my_cbrt(omegam3)

    # When mDelta3 >= 0 omegap,omegam are both real and satisfy omegap*omegam=-P/3
    # For P ~ 0 the smaller of omegap3, omegam3 is a difference of nearly equal numbers
    # so we recompute the smaller root from the larger one
    realmask = (np.real(mDelta3) >= 0)
    pmask = realmask * (np.abs(omegap) >= np.abs(omegam)) * (omegap != 0)
    mmask = realmask * (np.abs(omegap) < np.abs(omegam)) * (omegam != 0)
    omegam[pmask] = -P[pmask]/(3*omegap[pmask])
    omegap[mmask] = -P[mmask]/(3*omegam[mmask])

    # GL 19a eq 87, 94. Always real and > 0
    xi0 = omegap + omegam - A/3.

    # TODO: added by Claude - rederive
    # Near zeta = 0 (principal null congruences, GL19a 75) the resolvent has a double root near 0,
    # 4P^3+27Q^2 cancels, and if it rounds to >= 0 we get the simple root xi_s ~ -A < 0 instead.
    # Then deflate: the other two roots of xi^3 + A xi^2 + (A^2/4 - C) xi - B^2/8 = 0 have
    # product B^2/(8 xi_s) and sum -A - xi_s; take the larger one with the stable quadratic formula
    negmask = realmask * (np.real(xi0) < 0)
    if np.any(negmask):
        xis = np.real(xi0)[negmask]
        ssum = -A[negmask] - xis
        prod = B[negmask]**2/(8*xis)
        sq = np.sqrt(ssum**2 - 4*prod)
        xi0[negmask] = np.where(ssum >= 0, 0.5*(ssum + sq), -2*prod/(sq - ssum))
    # zeta = 0 exactly when B = 0, so xi0 = 0 is the correct root. Otherwise xi0 > 0.
    xi0 = np.where(B==0, 0., xi0)
    z = np.sqrt(0.5*xi0)

    # z = 0 only if B = 2(eta + (lam-a)^2) = 0 (the principal null congruences)
    # where B/(4z) -> 0
    B4z = 0.25*B/np.where(z==0, 1., z)

    #GL 19a Eqn 95
    #r1 = -z - np.sqrt((-0.5*A - z**2 + 0.25*B/z).astype(complex))
    #r2 = -z + np.sqrt((-0.5*A - z**2 + 0.25*B/z).astype(complex))
    #r3 =  z - np.sqrt((-0.5*A - z**2 - 0.25*B/z).astype(complex))
    #r4 =  z + np.sqrt((-0.5*A - z**2 - 0.25*B/z).astype(complex))
    r1 = -z - np.sqrt((-0.5*A - z**2 + B4z).astype(complex))
    r2 = -z + np.sqrt((-0.5*A - z**2 + B4z).astype(complex))
    r3 =  z - np.sqrt((-0.5*A - z**2 - B4z).astype(complex))
    r4 =  z + np.sqrt((-0.5*A - z**2 - B4z).astype(complex))

    # determine the radial case
    rclass = np.zeros(r1.shape).astype(int)
    # case IV: no real roots
    # inside critical curve, motion between -z and infinity with no radial turning
    rclass[np.imag(r2) != 0 ] = 4
    # case III: two real roots inside horiz.
    # inside critical curve, motion between r2 and infinity with no radial turning
    rclass[(np.imag(r2) == 0) * (np.imag(r4) != 0)] = 3
    # case II: four real roots inside horiz.
    # inside critical curve, motion between r4 and infinity with no radial turning
    rclass[(np.imag(r2) == 0) * (np.imag(r4) == 0) * (np.real(r4) < rplus)] = 2
    # case I: four real roots, two outside horiz.
    # outside critical curve, motion between r4 and infinity with one radial turning
    rclass[(np.imag(r2) == 0) * (np.imag(r4) == 0) * (np.real(r4) > rplus)] = 1

    return (r1,r2,r3,r4,rclass)

@np.errstate(divide='ignore', invalid='ignore') # x/0, 0/0 in branches that are computed but not used
def mino_total(a, r_o, eta, r1, r2, r3, r4):
    """Maximal mino time elapsed for geodesic with radial roots r1,r2,r3,r4"""

    # checks
    # checks
    check_spin(a)
    if not (isinstance(r_o,float) and (r_o>=100)):
        raise Exception("r_o should be a float >= 100")
    if not isinstance(eta, np.ndarray): eta = np.array([eta]).flatten()
    if not(len(eta)==len(r1)==len(r2)==len(r3)==len(r4)):
        raise Exception("mino_total input arrays are different lengths!")

    if not isinstance(eta, np.ndarray): eta = np.array([eta]).flatten()
    if not isinstance(r1, np.ndarray): r1 = np.array([r1]).flatten()
    if not isinstance(r2, np.ndarray): r2 = np.array([r2]).flatten()
    if not isinstance(r3, np.ndarray): r3 = np.array([r3]).flatten()
    if not isinstance(r4, np.ndarray): r4 = np.array([r4]).flatten()
    if not(len(eta) == len(r1) == len(r2) == len(r3) == len(r4)):
        raise Exception("inputs to mino_total are different lengths!")

    rplus  = 1 + np.sqrt(1-a**2)
    rminus = 1 - np.sqrt(1-a**2)

    # output array
    Imax_out = np.zeros(r1.shape)

    # TODO what to do if we are on the critical curves of double roots between regions?

    # no real roots -- region IV
    mask_IV = (np.imag(r1) != 0)
    if np.any(mask_IV):

        # GL 19b, appendix A and GL 19a appendix B.4

        # real and imaginary parts of r4,r2, GL19a B10, B11
        a1 = np.imag(r4)[mask_IV] # a1 > 0
        b1 = np.real(r4)[mask_IV] # b1 > 0
        a2 = np.imag(r2)[mask_IV] # a2 > 0
        b2 = np.real(r2)[mask_IV] # b2 < 0

        # parameters for case 4
        CC = np.sqrt((a1-a2)**2 + (b1-b2)**2) # equal to sqrt(r31*r42)>0, GL19a B85
        DD = np.sqrt((a1+a2)**2 + (b1-b2)**2) # equal to sqrt(r32*r41)>0, GL19a B85
        k4 = (4*CC*DD)/((CC+DD)**2) # 0<k4<1, GL19a B87
        g0 = np.sqrt((4*a2**2 - (CC-DD)**2)/ ((CC+DD)**2 - 4*a2**2)) # 0<g0<1, GL19a B88

        x4rp = (rplus + b1)/a2 # GL19a, B83 for origin at horizon
        if r_o==np.inf:
            x4ro = np.inf # GL19a, B83 for observer at r_o
        else:
            x4ro = (r_o + b1)/a2 # GL19a, B83 for observer at r_o

        # antiderivative:
        pref = 2./(CC+DD)
        I4rp = pref*sp.ellipkinc(np.arctan(x4rp) + np.arctan(g0),k4) #GL19a B101
        I4ro = pref*sp.ellipkinc(np.arctan(x4ro) + np.arctan(g0),k4)

        # class IV geodesics terminate at horizon
        Imax = I4ro - I4rp
        Imax_out[mask_IV] = Imax

    # two roots (r3, r4) imaginary -- region III
    mask_III = (np.imag(r3) != 0) * (~mask_IV)
    if np.any(mask_III):

        # GL 19b, Equation A14 and GL 19a appendix B.3

        # real and imaginary parts of r4 GL19a B10
        a1 = np.imag(r4)[mask_III] # a1 > 0
        b1 = np.real(r4)[mask_III] # b1 > 0
        rr1 = np.real(r1)[mask_III] # r1 is real
        rr2 = np.real(r2)[mask_III] # r2 is real
        rr21 = rr2 - rr1
        rrp1 = rplus - rr1
        rrp2 = rplus - rr2
        rrm1 = rminus - rr1
        rrm2 = rminus - rr2
        rro1 = r_o - rr1
        rro2 = r_o - rr2

        # parameters for case 3
        AA = np.sqrt(a1**2 + (b1-rr2)**2) # equal to sqrt(r32*r42)>0, GL19a B85
        BB = np.sqrt(a1**2 + (b1-rr1)**2) # equal to sqrt(r31*r41)>0, GL19a B85
        k3 = ((AA + BB)**2 - rr21**2)/(4*AA*BB) # 0<k3<1, GL19a B59

        x3rp = (AA*rrp1 - BB*rrp2)/(AA*rrp1 + BB*rrp2) # GL19a, B55
        x3rm = (AA*rrm1 - BB*rrm2)/(AA*rrm1 + BB*rrm2) # GL19a, B55
        if r_o==np.inf:
            x3ro = (AA - BB)/(AA + BB)  # GL19a, B55 for observer at r_o
        else:
            x3ro = (AA*rro1 - BB*rro2)/(AA*rro1 + BB*rro2)

        # antiderivatives
        pref = 1. / np.sqrt(AA*BB)
        I3rp = pref * sp.ellipkinc(np.arccos(x3rp), k3) #GL19a B71
        I3ro = pref * sp.ellipkinc(np.arccos(x3ro), k3)

        # class III geodesics terminate at horizon
        Imax = I3ro - I3rp
        Imax_out[mask_III] = Imax

    # all roots real, r3<r4<rh -- region II (case 2)
    mask_II = (np.imag(r3) == 0.) * (r3<rplus) * (~mask_III)
    if np.any(mask_II):

        # GL 19b, Equation A13  and GL 19a appendix B.2

        # roots in this region
        rr1 = np.real(r1)[mask_II]
        rr2 = np.real(r2)[mask_II]
        rr3 = np.real(r3)[mask_II]
        rr4 = np.real(r4)[mask_II]
        rr31 = rr3 - rr1
        rr32 = rr3 - rr2
        rr41 = rr4 - rr1
        rr42 = rr4 - rr2

        # parameters for case 2
        k2 = (rr32*rr41)/(rr31*rr42)# 0<k=k2<1, GL19a B13
        x2rp = np.sqrt((rr31*(rplus-rr4))/(rr41*(rplus-rr3)))# GL19a, B35
        if r_o==np.inf:
            x2ro = np.sqrt(rr31/rr41)# B35, for observer at r_o
        else:
            x2ro = np.sqrt((rr31*(r_o-rr4))/(rr41*(r_o-rr3)))# GL19a, B35

        # antiderivatives
        pref = 2./np.sqrt(rr31*rr42)
        I2rp = pref*sp.ellipkinc(np.arcsin(x2rp), k2) # GL19a B40
        I2ro = pref*sp.ellipkinc(np.arcsin(x2ro), k2)

        # class II geodesics terminate at horizon
        Imax = I2ro - I2rp
        Imax_out[mask_II] = Imax

    # all roots real, r4>r3>rh -- region I (also case 2)
    mask_I = (np.imag(r3) == 0.) * (r3>rplus) * (~mask_II)
    if np.any(mask_I):

        # GL 19b, Equation A10  and GL 19a appendix B.2

         # roots in this region
        rr1 = np.real(r1)[mask_I]
        rr2 = np.real(r2)[mask_I]
        rr3 = np.real(r3)[mask_I]
        rr4 = np.real(r4)[mask_I]
        rr31 = rr3 - rr1
        rr32 = rr3 - rr2
        rr41 = rr4 - rr1
        rr42 = rr4 - rr2

        # parameters for case 2
        k2 = (rr32*rr41)/(rr31*rr42)# 0<k=k2<1, GL19a B13
        if r_o==np.inf:
            x2ro = np.sqrt(rr31/rr41)# B35, for observer at r_o
        else:
            x2ro = np.sqrt((rr31*(r_o-rr4))/(rr41*(r_o-rr3)))# GL19a, B35

        # antiderivatives
        pref = 2./np.sqrt(rr31*rr42)
        I2ro = pref*sp.ellipkinc(np.arcsin(x2ro), k2) # GL19a B40

        # class I geodesics terminate at infinity
        Imax = 2*I2ro
        Imax_out[mask_I] = Imax

    # TODO: added by Claude - rederive
    # z = 0: principal null congruence (GL19a 75, 76), incl. the a = 0 radial ray,
    # overriding the degenerate class II / IV values above.
    # R = (r^2 + b^2)^2 with roots +-ib, b = a|cos(th_0)|, so tau = int dr/(r^2 + b^2) is elementary
    mask_0 = (np.real(r4) == 0)
    if np.any(mask_0):
        bb = np.imag(r4)[mask_0]
        if r_o==np.inf:
            xx = 1/rplus
        else:
            xx = (r_o - rplus)/(r_o*rplus + bb**2)
        # arctan(b xx)/b, -> xx = 1/rplus - 1/r_o at b = 0
        Imax_out[mask_0] = np.where(bb==0, xx, np.arctan(bb*xx)/np.where(bb==0, 1., bb))

    return Imax_out

def n_poloidal_orbits(a, th_o, alpha, beta, tau):
    """fractional number of poloidal orbits at Mino time tau
       starting from 0 at the observer.
       One orbit is a full libration theta_- -> theta_+ -> theta_-
       so n does not depend on the initial direction.
       Only defined for ordinary geodesics (eta > 0);
       vortical geodesics (eta <= 0) never cross the equator and return the flag -2."""

    check_spin(a)
    check_inclination(th_o)
    if not isinstance(alpha, np.ndarray): alpha = np.array([alpha]).flatten()
    if not isinstance(beta, np.ndarray): beta = np.array([beta]).flatten()
    if len(alpha) != len(beta):
        raise Exception("alpha, beta are different lengths!")

    # TODO hacky way to handle different shape tau arrays
    if len(tau.shape)==1:
        tau = tau.reshape(1,tau.shape[0])
        alltau = False
    else:
        alltau = True
    if not(tau.shape[1]==len(alpha)): #TODO
        raise Exception("tau has incompatible shape in n_poloidal_orbits!")

    sin_o, cos_o = obs_trig(th_o) # exact at 0, pi/2, pi
    lam = -alpha*sin_o
    eta = (alpha**2 - a**2)*cos_o**2 + beta**2

    # output array
    n_poloidal = np.empty(tau.shape)

    # vortical motion
    vortmask = (eta<=0)
    n_poloidal[:,vortmask] = -2

    # regular motion
    if np.any(~vortmask):

        lam_reg = lam[~vortmask]
        eta_reg = eta[~vortmask]
        tau_reg = tau[:,~vortmask]


        (u_plus, u_minus, uratio, a2u_minus) = uplus_uminus(a,th_o,lam_reg,eta_reg)

        # GL19b eq 17
        K = sp.ellipk(uratio) # gives NaN for eta<0

        # GL19b eqs 34-36
        npol_reg = (np.sqrt(-a2u_minus.astype(complex))*tau_reg)/(4*K)
        npol_reg = np.real(npol_reg.astype(complex))

        # return data
        n_poloidal[:,~vortmask] = npol_reg

    if not alltau:
        n_poloidal = n_poloidal[0]

    return n_poloidal

def n_equatorial_crossings(a, th_o, alpha, beta, tau):
    """integer index of the last equatorial crossing reached by Mino time tau,
       i.e. the number of crossings so far minus 1 (-1 if none yet):
       the largest image order mbar with Ir(mbar) <= tau (GL19b eqs 81-82).
       Only defined for ordinary geodesics (eta > 0);
       vortical geodesics (eta <= 0) never cross the equator and return the flag -2."""

    # checks
    check_spin(a)
    check_inclination(th_o)

    if not isinstance(alpha, np.ndarray): alpha = np.array([alpha]).flatten()
    if not isinstance(beta, np.ndarray): beta = np.array([beta]).flatten()
    if len(alpha) != len(beta):
        raise Exception("alpha, beta are different lengths!")

    # TODO hacky way to handle different shape tau arrays
    if len(tau.shape)==1:
        tau = tau.reshape(1,tau.shape[0])
        alltau = False
    else:
        alltau = True
    if not(tau.shape[1]==len(alpha)): #TODO
        raise Exception("tau has incompatible shape in n_equatorial_crossings!")

    # conserved quantities
    sin_o, cos_o = obs_trig(th_o) # exact at 0, pi/2, pi
    lam = -alpha*sin_o
    eta = (alpha**2 - a**2)*cos_o**2 + beta**2

    # output array
    n_equatorial = np.empty(tau.shape)

    # vortical motion
    vortmask = (eta<=0)
    n_equatorial[:,vortmask] = -2

    # regular motion
    if np.any(~vortmask):

        lam_reg = lam[~vortmask]
        eta_reg = eta[~vortmask]
        beta_reg = beta[~vortmask]
        tau_reg = tau[:,~vortmask]

        # angular turning points
        (u_plus, u_minus, uratio, a2u_minus) = uplus_uminus(a,th_o,lam_reg,eta_reg)

        # equation 12 for F0
        # checks on xFarg should be handled in uplus_uminus function
        #xFarg = np.cos(th_o)/np.sqrt(u_plus)
        #F0 = sp.ellipkinc(np.arcsin(xFarg), uratio)
        F0 = sp.ellipkinc(psi_o_amplitude(a, th_o, beta_reg, a2u_minus)[0], uratio) # exact at turning points

        # equation 17 for K
        K = sp.ellipkinc(0.5*np.pi, uratio)

        #Equation 81 for the number of maximual crossings Nmax_eq
        #Note that eqn C8 of Gralla, Lupsasca, Marrone has a typo!
        #using sign(0) = 1
        neq_reg = np.empty(tau_reg.shape)


        # th_o > pi/2 is the mirror image
        if th_o == 0.5*np.pi:
            # edge-on: F0 = 0, and the observer's own crossing at tau = 0 is not counted (as in r_equatorial)
            neq_reg = np.floor(tau_reg*np.sqrt(-a2u_minus)/(2*K)) - 1
        elif th_o < (np.pi/2.):
            betamask = (beta_reg<=0)
            if np.any(betamask):
                neq_reg[:,betamask] = (np.floor((tau_reg*np.sqrt(-a2u_minus) - F0) / (2*K)))[:,betamask]
            if np.any(~betamask):
                neq_reg[:,~betamask] = (np.floor((tau_reg*np.sqrt(-a2u_minus) + F0) / (2*K)) - 1)[:,~betamask]
        else:
            betamask = (beta_reg>=0)
            if np.any(betamask):
                neq_reg[:,betamask] = (np.floor((tau_reg*np.sqrt(-a2u_minus) + F0) / (2*K)))[:,betamask]
            if np.any(~betamask):
                neq_reg[:,~betamask] = (np.floor((tau_reg*np.sqrt(-a2u_minus) - F0) / (2*K)) - 1)[:,~betamask]

        # return data
        n_equatorial[:,~vortmask] = neq_reg

    if not alltau:
        n_equatorial = n_equatorial[0]

    return n_equatorial

def n_angular_turnings(a, th_o, alpha, beta, tau):
    """fractional number of polar turning points passed by Mino time tau.
       Integer values occur exactly at turning points and n grows by 1 per
       half-libration, so floor(n) is the number of turning points passed.
       n is not 0 at the observer: n(0) in [0,1) is the fraction of the current half-libration
       completed since the last turning point behind the observer.
       A turning point at the observer itself (beta = 0) is not counted.
       Works for ordinary and vortical geodesics."""

    # checks
    check_spin(a)
    check_inclination(th_o)

    if not isinstance(alpha, np.ndarray): alpha = np.array([alpha]).flatten()
    if not isinstance(beta, np.ndarray): beta = np.array([beta]).flatten()
    if len(alpha) != len(beta):
        raise Exception("alpha, beta are different lengths!")

    # TODO hacky way to handle different shape tau arrays
    if len(tau.shape)==1:
        tau = tau.reshape(1,tau.shape[0])
        alltau = False
    else:
        alltau = True
    if not(tau.shape[1]==len(alpha)): #TODO
        raise Exception("tau has incompatible shape in n_angular_turnings!")

    # conserved quantities
    sin_o, cos_o = obs_trig(th_o) # exact at 0, pi/2, pi
    lam = -alpha*sin_o
    eta = (alpha**2 - a**2)*cos_o**2 + beta**2

    # output array
    n_turning = np.empty(tau.shape)

    # vortical motion mask
    vortmask = (eta<=0)
    n_turning[:,vortmask] = 0

    # regular motion
    if np.any(~vortmask):

        lam_reg = lam[~vortmask]
        eta_reg = eta[~vortmask]
        beta_reg = beta[~vortmask]
        tau_reg = tau[:,~vortmask]

        # angular turning points
        (u_plus, u_minus, uratio, a2u_minus) = uplus_uminus(a,th_o,lam_reg,eta_reg)

        # GL19a equation 29 for F0
        # checks on xFarg should be handled in uplus_uminus function
        #xFarg = np.cos(th_o)/np.sqrt(u_plus)
        #F0 = sp.ellipkinc(np.arcsin(xFarg), uratio)
        F0 = sp.ellipkinc(psi_o_amplitude(a, th_o, beta_reg, a2u_minus)[0], uratio) # exact at turning points

        # GL19a equation 33 for K
        K = sp.ellipkinc(0.5*np.pi, uratio)

        # GL 19a eq 51 for number of turning points m
        # Analagous to Equation 81 from GL 2019b for the number of maximual crossings Nmax_eq
        nturn_reg = np.empty(tau_reg.shape)

        # Tracing back from the observer (increasing kgeo tau, backward in affine time),
        # dtheta/dtau = -sign(beta) sqrt(Theta), so the ray first moves toward larger theta
        # (toward theta_+) if beta < 0. F0 has the sign of cos(th_o), and the phase
        # sqrt(-u_minus a^2) G_theta increases with theta in both hemispheres.
        # when beta = 0 the observer is at a turning point exactly (not counted): at theta_- for
        # th_o < pi/2, so the ray moves toward larger theta; at theta_+ for th_o > pi/2
        thincreasing = (beta_reg<0) + ((beta_reg==0) * (np.cos(th_o) > 0))
        if np.any(thincreasing):
            nturn_reg[:,thincreasing] =  ((tau_reg*np.sqrt(-a2u_minus) - F0) / (2*K))[:,thincreasing] + 0.5

        if np.any(~thincreasing):
            nturn_reg[:,~thincreasing] = ((tau_reg*np.sqrt(-a2u_minus) + F0) / (2*K))[:,~thincreasing] + 0.5

        n_turning[:,~vortmask] = nturn_reg

    # vorical motion
    # TODO -- really need to check this
    if np.any(vortmask):

        lam_v = lam[vortmask]
        eta_v = eta[vortmask]
        beta_v = beta[vortmask]
        tau_v = tau[:,vortmask]

        # angular turning points
        (u_plus, u_minus, uratio, a2u_minus) = uplus_uminus(a,th_o,lam_v,eta_v)

        # GL19a equation 56, 59
        # Upsilon runs from 0 at the turning point nearest the equator (cos^2 = u_minus)
        # to pi/2 at the one nearest the pole (cos^2 = u_plus);
        # depends only on cos^2(th_o), so the same in both hemispheres
        #Up = np.arcsin(np.sqrt((np.cos(th_o)**2-u_minus)/(u_plus-u_minus)))
        Up = upsilon_o_amplitude(a, th_o, beta_v, u_plus, u_minus)[0] # exact at turning points
        F0 = sp.ellipkinc(Up, 1-uratio)

        # equation 60 for K
        K = sp.ellipkinc(0.5*np.pi, 1-uratio)

        # GL19a equation 70 for number of turning points n
        nturn_v = np.empty(tau_v.shape)

        # a half-libration is K in sqrt(u_minus a^2) tau (GL19a eq 60).
        # Tracing back from the observer (increasing kgeo tau, backward in affine time),
        # dtheta/dtau = -sign(beta) sqrt(Theta), so the ray first moves toward the
        # equator-side turning point (Upsilon = 0) if h*beta < 0 (h = sign(cos th_o),
        # GL19a eq 54), and toward the pole-side one (Upsilon = pi/2) otherwise.
        # beta = 0: the observer sits on a turning point (not counted) and heads to the other one
        h = np.sign(np.cos(th_o))
        towardeq = (h*beta_v < 0) + ((beta_v==0) * (F0 > 0.5*K))
        if np.any(towardeq):
            nturn_v[:,towardeq] = ((tau_v*np.sqrt(a2u_minus) - F0) / K)[:,towardeq] + 1
        if np.any(~towardeq):
            nturn_v[:,~towardeq] = ((tau_v*np.sqrt(a2u_minus) + F0) / K)[:,~towardeq]

        n_turning[:, vortmask] = nturn_v

    if not alltau:
        n_turning = n_turning[0]

    return n_turning

def is_outside_crit(a, th_o, alpha, beta):
    """is the point alpha, beta outside the critical curve?"""

    # checks
    check_spin(a)
    check_inclination(th_o)
    if not isinstance(alpha, np.ndarray): alpha = np.array([alpha]).flatten()
    if not isinstance(beta, np.ndarray): beta = np.array([beta]).flatten()
    if len(alpha) != len(beta):
        raise Exception("alpha, beta are different shapes!")

    # horizon radius
    rh = 1 + np.sqrt(1-a**2)

    # conserved quantities
    sin_o, cos_o = obs_trig(th_o) # exact at 0, pi/2, pi
    lam = -alpha*sin_o
    eta = (alpha**2 - a**2)*cos_o**2 + beta**2

    outarr = np.empty(alpha.shape)

    # vortical region is always inside critical curve
    vortmask = eta<0
    outarr[vortmask] = 0

    # points outside the critical curve have real r4>rh
    (r1,r2,r3,r4,rclass) = radial_roots(a,lam,eta)
    mask = (np.imag(r4)==0) * (r4>rh) * ~vortmask
    outarr[mask] = 1
    outarr[~mask] = 0

    return outarr

def my_cbrt(x):

    s = np.sign(x)
    r = np.abs(x)
    th = np.angle(x)
    proot = np.empty(x.shape).astype(complex)

    realmask = (np.imag(x)==0)
    proot[realmask] = (s*np.cbrt(r))[realmask]

    if np.any(~realmask):
        root1 = np.cbrt(r) * np.exp(1j*th/3.)
        root2 = np.cbrt(r) * np.exp(1j*th/3. + 2j*np.pi/3.)
        root3 = np.cbrt(r) * np.exp(1j*th/3. - 2j*np.pi/3.)

        root1mask = (~realmask * (np.real(root1) > np.real(root2)) *
                                 (np.real(root1) > np.real(root3)))
        root2mask = (~realmask * (np.real(root2) > np.real(root1)) *
                                 (np.real(root2) > np.real(root3)))
        root3mask = (~realmask * (np.real(root3) > np.real(root1)) *
                                 (np.real(root3) > np.real(root2)))

        proot[root1mask] = root1[root1mask]
        proot[root2mask] = root2[root2mask]
        proot[root3mask] = root3[root3mask]


    return proot

def my_sign(x):
    out = np.zeros(x.shape)
    out[x>=0] = 1
    out[x<0] = -1
    return out

def _is_real_scalar(x):
    # python or numpy int/float, but not bool
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)

def check_spin(a):
    """raise an exception unless the spin a is a real scalar with |a| < 1"""
    if not (_is_real_scalar(a) and (0<=np.abs(a)<1)):
        raise Exception("|a| should be a float in range [0,1)")

def check_inclination(th_o):
    """raise an exception unless th_o is a real scalar in [0,pi]"""
    #if not (_is_real_scalar(th_o) and (0<th_o<np.pi) and th_o!=0.5*np.pi):
    #if not (_is_real_scalar(th_o) and (0<=th_o<=np.pi) and th_o!=0.5*np.pi):
    if not (_is_real_scalar(th_o) and (0<=th_o<=np.pi)):
        raise Exception("th_o should be a float in range [0,pi]")

def obs_trig(th_o):
    """sin(th_o), cos(th_o), exact at th_o = 0, pi/2, pi
       (np.sin(np.pi) = 1.2e-16 and np.cos(np.pi/2) = 6.1e-17)"""
    if th_o == 0:
        return (0., 1.)
    elif th_o == 0.5*np.pi:
        return (1., 0.)
    elif th_o == np.pi:
        return (0., -1.)
    return (np.sin(th_o), np.cos(th_o))




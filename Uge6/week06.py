import numpy as np
from scipy.integrate import quad

class MonteCarlo1D():
        
    def __init__(self, potential_of_mean_force, x0=0, kT=0.15, xmin=-5, xmax=5,
                 transition_method='delta', Nsim=1000, delta=0.1):
        self.potential_of_mean_force = potential_of_mean_force
        self.x0 = x0
        self.reset_sample()
        self._kT = kT
        self.xmin = xmin
        self.xmax = xmax
        assert transition_method in ['delta','uniform'], 'Unknown transition method'
        self.transition_method = transition_method
        self.Nsim = Nsim
        self.delta = delta
    
    @property
    def kT(self):
        return self._kT
    
    @kT.setter
    def kT(self,new_kT):
        print('... changing kT')
        if self._kT != new_kT:
            self.sample = None
            self._kT = new_kT

    @property
    def sample(self):
        if self._sample is None:
            self.setup_sample()
        return self._sample

    def reset_sample(self):
        self._sample = None
    
    def estimate_from_sample(self, property):
        numerator = np.sum(property(self.sample))
        denominator = len(self.sample)
        return numerator / denominator
        
    def setup_sample(self):
        
        xs = []
        x = self.x0
        for e in range(self.Nsim):
            #if e > self.Nsim/100 and e % 1 == 0:
            xs.append(x)
            if self.transition_method == 'delta':
                x_new = x + self.delta*np.random.randn()
            else:
                x_new = self.xmin + (self.xmax-self.xmin)*np.random.rand()
            de = self.potential_of_mean_force(x_new) - self.potential_of_mean_force(x)
            if np.random.rand() < np.exp(-de/self.kT):
                x = x_new
        self._sample = np.array(xs)
        
        print('Sample size:',len(self._sample))

    def get_populations(self):
        pop_left = np.sum(np.where(self.sample<0,1,0))
        pop_right = np.sum(np.where(self.sample>=0, 1, 0))
        pops = np.array([pop_left,pop_right],dtype='float64')
        pops /= np.sum(pops)
        return pops.tolist()
        
    def plot(self,ax,xwidth=0.25, color='C1', scale=20, label=None, alpha=1, label_height=0.8):
        # plot potential
        xs = np.linspace(self.xmin, self.xmax, 100)
        ax.plot(xs, self.potential_of_mean_force(xs), color=color)
        
        # plot distribution
        xs = np.arange(self.xmin,self.xmax,xwidth)
        bars, xs = np.histogram(self.sample,xs)
        
        xvals = (xs[:-1] + xs[1:]) / 2
        delta_xvals = (xvals[1] - xvals[0])
        P = bars / np.sum(bars) / delta_xvals
        width = delta_xvals * 0.8
        ax.bar(xvals, scale*P, width=width, color=color,label=label,alpha=alpha)
        
        ax.set_title(f'Simulation in A(x) at kT={self.kT}')


        Pleft, Pright = self.get_populations()
        if scale == 20: # Backwards compatibility
            ax.text(-4,10,'$P_{left}=$' + f'{Pleft:4.2f}', color='C1', alpha=0.8)
            ax.text(0,10,'$P_{right}=$' + f'{Pright:4.2f}', color='C1', alpha=0.8)
        else: # new desired behavior
            ax.text(0.1, label_height,'$P_{left}=$' + f'{Pleft:4.2f}', color=color, transform=ax.transAxes)
            ax.text(0.9, label_height,'$P_{right}=$' + f'{Pright:4.2f}', ha='right', color=color, transform=ax.transAxes)

import numpy as np
from scipy.spatial.distance import pdist


class Calculator:
    """Base class for calculators based on a pair potential."""

    def potential_energy(self, pos):
        """Return the total pair-potential energy."""
        distances = pdist(pos)
        return np.sum(self._V(distances))

    def forces(self, pos):
        """Return the analytical forces on all particles."""
        pos = np.asarray(pos)

        # diff[i, j] is the vector from particle j to particle i
        diff = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]

        # r[i, j] is the distance between particles i and j
        r = np.linalg.norm(diff, axis=-1)

        # Remove self-interactions
        np.fill_diagonal(r, np.inf)

        # Radial force: F(r) = -dV/dr
        radial_force = -self._dV_dr(r)

        # Convert radial forces to Cartesian force vectors
        pair_forces = (
            radial_force[..., np.newaxis]
            * diff
            / r[..., np.newaxis]
        )

        return np.sum(pair_forces, axis=1)


class Morse(Calculator):
    """Morse pair-potential calculator."""

    def __init__(self, r0=1.0, a=2.0, eps=1.5):
        self.r0 = r0
        self.a = a
        self.eps = eps

    def _V(self, r):
        """Morse pair potential."""
        exp_term = np.exp(-self.a * (r - self.r0))

        return self.eps * (
            (1.0 - exp_term)**2 - 1.0
        )

    def _dV_dr(self, r):
        """Derivative of the Morse potential with respect to distance."""
        exp_term = np.exp(-self.a * (r - self.r0))

        return (
            2.0
            * self.eps
            * self.a
            * (1.0 - exp_term)
            * exp_term
        )


class MorsePlusSprings(Morse):
    """Morse pair potential with harmonic anchor springs."""

    def __init__(
        self,
        anchors,
        force_constants,
        r0=1.0,
        a=2.0,
        eps=1.5,
    ):
        super().__init__(r0=r0, a=a, eps=eps)

        self.anchors = np.asarray(anchors, dtype=float)
        self.force_constants = np.asarray(
            force_constants,
            dtype=float,
        )

    def spring_energy(self, pos):
        """Return the total harmonic spring energy."""
        displacement = np.asarray(pos) - self.anchors

        squared_displacement = np.sum(
            displacement**2,
            axis=1,
        )

        return 0.5 * np.sum(
            self.force_constants * squared_displacement
        )

    def potential_energy(self, pos):
        """Return the Morse energy plus the spring energy."""
        morse_energy = super().potential_energy(pos)
        spring_energy = self.spring_energy(pos)

        return morse_energy + spring_energy

    def forces(self, pos):
        """Return the analytical Morse and spring forces."""
        pos = np.asarray(pos)

        morse_forces = super().forces(pos)

        displacement = pos - self.anchors
        spring_forces = (
            -self.force_constants[:, np.newaxis]
            * displacement
        )

        return morse_forces + spring_forces

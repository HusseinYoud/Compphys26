import numpy as np
import matplotlib.pyplot as plt

#Hele filen skal måske laves om til en masse små klasser i stedet inde i en lille fil. Det vil gøre det nemmere at genbruge koden i andre sammenhænge.
class Node:
    def __init__(self,index,energy):
        self.index = index
        self.energy = energy


class harmonic_oscillator:
    def __init__(self, spring, x0 = 0, kt = 0.15, xmax = 2, N = 1000):
        self.spring = spring
        self.x0 = x0
        self.xmax=xmax 
        self._kt = kt
        self.N = N
        self._sample = None
        self.potential =  lambda x : self.spring.potential(x)
        self.probdens =  lambda x : (np.sqrt(self.spring.k / (2 * np.pi * self.kt ))* np.exp(-self.potential(x) / self.kt))
        self.sites = np.linspace(-self.xmax, self.xmax, self.N)
        self.current_index = self.N // 2

    def metropolis_Monte_Carlo_osc(self,n_steps, proposal = "global"):
        sample = []
        for _ in range(n_steps):
            x = self.step(proposal)
            sample.append(x)
        self._sample = np.array(sample)
        return self._sample

    def proposed_site_global(self):
        j = np.random.randint(self.N)
        return j

    def proposed_site_local(self):
        astep = np.random.choice([-1,1])
        proposed_index = (self.current_index + astep)
        
        if proposed_index < 0 or proposed_index >= self.N:
         proposed_index = self.current_index

        return proposed_index

    def step(self, proposal = "global"):
        if proposal == "global":
            proposed_index = self.proposed_site_global()
        elif proposal == "local":
            proposed_index = self.proposed_site_local()
        
        current_x = self.sites[self.current_index]
        proposed_x = self.sites[proposed_index]
        delta_e = (self.spring.potential(proposed_x) - self.spring.potential(current_x))
        acceptance = min(1,np.exp(-delta_e / self.kt))
        if np.random.rand() < acceptance:
            self.current_index = proposed_index
        return self.sites[self.current_index]
        

    def setup_sample(self, N = 10000):
        xs = np.linspace(-self.xmax,self.xmax,N)
        boltz_factor =  lambda x : np.exp( (-0.5 * self.spring.k * (x - self.x0)**2) /( self.kt)) #As per equation 2.24 the probability distribution is proportional to the boltzmann factor 
        self._sample = [x for x in xs if np.random.rand() < boltz_factor(x)]

    def setup_sites(self,N):
        self.sites = np.linspace(-self.xmax,self.xmax, N)

    def plot(self,ax, use_sample = False):
        xs = np.linspace(-self.xmax,self.xmax,10000)
        V = self.potential(xs)
        v_avg_exact = self.numerical_int()
        P = self.probdens(xs)

        ax.axhline(v_avg_exact, label =fr'$\langle v\rangle_{{exact}} = {v_avg_exact:.3f}$',color='red')
        if use_sample:
            ax.hist(self.sample, bins = 20, density = True, alpha = 0.4, label=f'Sampled', color = 'g') #{self.potential(1):.3f}
            average_V_sample = self.sample_average()
            ax.axhline(average_V_sample, label=fr'$\langle V\rangle_{{sampled}}={average_V_sample:.3f}$',color='red')
            ax.plot(xs,V, label = f'Potential', color='b') #{self.potential():.3f}
            ax.legend()
        else:
            ax.plot(xs,V, label ='Potential', color='b')
            ax.plot(xs,P,label ='Not sampled', color='orange') #Citat August, "Du kan altid bare fylde på. At hardcode er en livsstil" 
            ax.legend()

    @property
    def kt(self):
        return self._kt
    
    @property
    def sample(self):
        if self._sample is None:
            self.setup_sample()
        return self._sample

    def sample_average(self, observable=None):
        if observable is None:
            observable = self.potential

        values = [observable(x) for x in self.sample]

        return np.mean(values)
    
    @kt.setter
    def kt(self,new_kt):
        if new_kt != self.kt:
            self._kt = new_kt
            self._sample = None
        

    def numerical_int(self, observable = None):
        if observable is None:
            observable = self.potential
        xs = np.linspace(-self.xmax,self.xmax,10000)
        numerator = np.trapezoid(observable(xs) * self.probdens(xs),xs) #Trapezoidal integration finds int v(x)P(x) dx 
        denominator = np.trapezoid(self.probdens(xs),xs) ##Trapezoidal integration finds int P(x) dx 
        V_avg = numerator / denominator
        return V_avg


class Spring():
    def __init__(self,k=1,x0=0):
        self.k = k
        self.x0 = x0

    def potential_energy(self,x):
        return 0.5 * self.k * (x - self.x0)**2

    def force(self,x):
        return -self.k * (x - self.x0)


def velocity_verlet(mdsys, N = 100):
    rs = []
    for _ in range(N):
        dt = 0.01
        r = mdsys.get_position() #Svarende til x(t)
        v = mdsys.get_velocity()

        a_t = mdsys.force() # assume m=1

        #Update functions
        r += v*dt + 0.5 * a_t * dt**2 #Forstår ikke hvorfor den ikke starter med r + v*dt
        mdsys.set_position(r)
        a_force = mdsys.force()
        v += 0.5 * (a_force + a_t) *dt
        mdsys.set_velocity(v)
        rs.append(r)
    return rs


class MolDynSystem():
    def __init__(self ,calc ,x=0,kT=0.15):
        self.calc = calc
        self.x = x
        self.v = 0
        self.kT = kT

    def potential_energy(self):
        return self.calc.potential(self.x)

    def thermalize(self):
        self.v = np.random.normal(0, np.sqrt(self.kT))
    
    def force(self):
     return self.calc.force(self.x)
    
    def get_position(self):
        return self.x
    
    def set_position(self, x):
        self.x = x

    def get_velocity(self):
        return self.v
    
    def set_velocity(self ,v):
        self.v = v


class MolDynSampler:
    def __init__(self, mdsys):
        self.mdsys = mdsys
        self._sample = None

    def sample(self, n_samples, n_steps):
        sample = []

        for _ in range(n_samples):
            self.mdsys.thermalize()
            velocity_verlet(self.mdsys, N=n_steps )
            sample.append(self.mdsys.get_position())

        self._sample = np.array(sample)

        return self._sample


class DoubleWell():
    def __init__(self, k=1, x0= 0, a1=-1, x1=1.5, l=0.25):
        self.k = k
        self.x0 = x0
        self.a1 = a1
        self.x1 = x1
        self.l = l

    def potential_energy(self, x):
        return (0.5 * self.k * (x - self.x0)**2 + self.a1 * np.exp(-(x - self.x1)**2 / self.l**2))
    
    def force(self, x):
     return (2 * self.a1 * (x - self.x1) * np.exp(-(x - self.x1)**2 / self.l**2) - self.k * self.l**2 * (x - self.x0) ) / self.l**2

    def numerical_int(self, kt, xmin=-3, xmax=3, N=10000):
        xs = np.linspace(xmin, xmax, N)

        V = self.potential_energy(xs)
        P = self.probability_dens(xs, kt)

        V_avg = np.trapezoid(V * P, xs)

        return V_avg

    def probability_dens(self,xs,kt):
        V = self.potential_energy(xs)

        boltzmann = np.exp(-V / kt)

        Z = np.trapezoid(boltzmann,xs)

        P = boltzmann / Z

        return P
    
    def metropolis_Monte_Carlo(self, kt, n_steps=100000, x0=0, step_size=0.5):
        x = x0
        sample = []
        for _ in range(n_steps):

            proposed_x = x + np.random.uniform(-step_size, step_size)

            delta_e = (self.potential_energy(proposed_x) - self.potential_energy(x) )
            if delta_e <= 0:
                x = proposed_x
            elif np.random.rand() < np.exp(-delta_e / kt):
                x = proposed_x
            sample.append(x)
        return np.array(sample)


class monte_carlo_opti:
    def __init__(self, T, x0 = 0, step_size=0.5):
        self.sample = None
        self.state = x0
        self.T = T
        self.step_size = step_size

    def V(self,x):
        return (-1 -np.exp (-((x+15) /10) **2) \
                -2*np.exp (-((x -10) /10) **2) + \
                -np.exp (-((x -35) /10) **2) \
                -3*np.exp (-((x -60) /10) **2) \
                -np.exp (-((x -85) /10) **2)\
                -2*np.exp (-((x -110) /10) **2) \
                ) * \
                (1+1/5* np.cos (2* np.pi /2.5*x))

    def plot(self,ax,xmin,xmax):
        xs = np.linspace(xmin,xmax,10000)
        V = self.V(xs)
        ax.plot(xs,V, label ='Potential', color='b')
        ax.legend()
        ax.grid()
        ax.set_xlabel('x')
        ax.set_ylabel('V(x)')
        ax.set_title('Potential')

    def proposed_state(self):
        j = np.random.rand()
        return self.state + j

    def metropolis_Monte(self,n_steps):
        sample = [self.state]
        for _ in range(n_steps - 1):
            state = self.step()
            sample.append(state)
        self.sample = np.array(sample)
        return sample
    
    def step(self):
        proposed_state = self.proposed_state()
        delta_e = self.V(proposed_state) - self.V(self.state)
        acceptance = min(1,np.exp(-delta_e / self.T))
        if np.random.rand() < acceptance:
            self.state = proposed_state
        return self.state


class Walkers:
    def __init__(self,N_walkers,T,N_steps):
        self.N_walkers = N_walkers
        self.T = T
        self.N_steps = N_steps
        self.walkers = []

        for _ in range(self.N_walkers):
            x0 = np.random.rand() * 100
            walker = monte_carlo_opti(self.T, x0)
            self.walkers.append(walker)
    def run_walker(self):
        for walker in self.walkers:
            walker.metropolis_Monte(self.N_steps)
        
class Statesystem:
    def __init__(self,Energy, Tij, kt = 1/3):
        self.Energy = np.array(Energy)
        self.kt = kt
        self.Tij = Tij
        self.nodes = [Node(i,e) for i,e in enumerate(self.Energy)]
        self.state = self.nodes[0]
        self.partition = np.sum(np.exp(- self.Energy/kt)) #Givet ved ligning 2.2
        self.normstates = (1/self.partition) * np.exp(-self.Energy/kt) #Givet ved ligning 2.1
        self.thermalavg = np.sum(self.Energy * self.normstates) #Straight up ligning 2.3 

    def proposed_state(self):
        i = self.state.index
        j = np.random.choice(len(self.nodes), p=self.Tij[i])
        return self.nodes[j]

    def step(self):
        proposed_state = self.proposed_state()
        delta_e = proposed_state.energy - self.state.energy
        acceptance = min(1,np.exp(-delta_e / self.kt))
        if np.random.rand() < acceptance:
            self.state = proposed_state
        return self.state

    def metropolis_Monte(self,n_steps):
        counts = np.zeros(len(self.nodes))
        for _ in range(n_steps):
            state = self.step()
            counts[state.index] += 1
            probabil = counts/n_steps
        return probabil


#Forsøg på at lave en funktion som kan plotte alt som skal plottes: 
def plot_system(
    system,
    xmin=-3,
    xmax=3,
    kt=None,
    sample=None,
    ax=None,
    N=1000,
    bins=50,
    plot_potential=True,
    plot_probability=True):
    if ax is None:
        fig, ax = plt.subplots()

    xs = np.linspace(xmin, xmax, N)

    if plot_potential:
        V = system.potential_energy(xs)
        ax.plot(xs, V, label="Potential")

    if kt is not None and plot_probability:
        V = system.potential_energy(xs)

        boltzmann = np.exp(-V / kt)
        Z = np.trapezoid(boltzmann, xs)
        P = boltzmann / Z

        ax.plot(xs, P, label="Probability density")

    if sample is not None:
        ax.hist(
            sample,
            bins=bins,
            density=True,
            alpha=0.4,
            label="Sample"
        )

    ax.set_xlabel("x")
    ax.legend()

    return ax
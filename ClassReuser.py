from matplotlib import cm
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import gammaln
from Uge7.week07 import DescriptorBase
from scipy.spatial.distance import pdist
import torch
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
        self.potential_energy =  lambda x : self.spring.potential_energy(x)
        self.probdens =  lambda x : (np.sqrt(self.spring.k / (2 * np.pi * self.kt ))* np.exp(-self.potential_energy(x) / self.kt))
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
        delta_e = (self.spring.potential_energy(proposed_x) - self.spring.potential_energy(current_x))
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
        V = self.potential_energy(xs)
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
            observable = self.potential_energy

        values = [observable(x) for x in self.sample]

        return np.mean(values)
    
    @kt.setter
    def kt(self,new_kt):
        if new_kt != self.kt:
            self._kt = new_kt
            self._sample = None
        

    def numerical_int(self, observable = None):
        if observable is None:
            observable = self.potential_energy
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
        return self.calc.potential_energy(self.x)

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
        j = np.random.rand() #Noget med at den ikke forslår bevægelse i begge retninger, men egentlig kun i positive retninger?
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

def entropy(E, N, kb = 1, hbar_omega = 1, delta_E = 1):
    E = np.asarray(E, dtype = float)

    log_Omega = ((N - 1) * np.log(E) - gammaln(N) - N * np.log(hbar_omega) + np.log(delta_E)) 
    return kb * log_Omega


class LatticeSystem:
    def __init__(self,size = 3):
        self.size = size
        self.sites = []
        for y in range(self.size):
            for x in range(self.size):
                self.sites.append((x,y))

        self.microstates = []

        for i in range(len(self.sites)):
            for j in range(i + 1, len(self.sites)):
                self.microstates.append((self.sites[i], self.sites[j]))
        self.Energy = np.array([self.potential_energy(state) for state in self.microstates])

    def potential_energy(self, state):
            position1, position2 = state
            dx = abs(position1[0] - position2[0])
            dy = abs(position1[1] - position2[1])

            if dx + dy == 1:
                return -0.5
            elif dx == 1 and dy == 1:
                return -0.25

            return 0.0

    def count_microstates(self):
        energies, counts = np.unique(self.Energy, return_counts=True)
        return energies, counts

    #Sums of the probablity distribution should be equal to 1 as per equation 14 in week05 exercises
    def normalization(self, P):
        return np.sum(P)

    def expectation_energy(self, P):
        P = np.asarray(P)
        return np.sum(P * self.Energy)
    
    def boltzmann(self, beta):
        boltzmann_factors = np.exp(-beta * self.Energy)
        Z = np.sum(boltzmann_factors)

        P = boltzmann_factors / Z

        return P,Z

    def gibbs_entropy(self, P):
        P = np.asarray(P)
        P_positive = P[P > 0]

        return -np.sum(P_positive * np.log(P_positive))

class TwoBinsDescriptor(DescriptorBase):
    centers = [1,1.5]
    edges = list(np.array(centers) - 0.25) + [centers[-1] + 0.25]
    width = (centers[1] - centers[0]) * 0.8
    ylim = [0,4.5]

    def __call__(self,pos):
        dist_vector = pdist(pos)
        hist = np.histogram(dist_vector,self.edges)
        return hist[0].tolist()


class ScalarField(torch.nn.Module):
    def __init__(self, f, P0=[0.5, 0.5]):
        super().__init__()
        self.f = f
        self.P0 = torch.nn.Parameter(torch.tensor(P0, requires_grad=True))


    def forward(self):
        y = self.f(self.P0[0], self.P0[1])  # A forward pass
        return y


class Parabola(torch.nn.Module):
    def __init__(self, a=1.0, b=1.0, c=1.0):
        super().__init__()

        self.a = torch.nn.Parameter(torch.tensor(a))
        self.b = torch.nn.Parameter(torch.tensor(b))
        self.c = torch.nn.Parameter(torch.tensor(c))

    def forward(self, x):
        return self.a * x**2 + self.b * x + self.c

class Gaussian(torch.nn.Module):
    def __init__(self, x0=0.0, sigma=1.0, A=1.0):
        super().__init__()
        self.x0 = torch.nn.Parameter(torch.tensor(x0))
        self.sigma = torch.nn.Parameter(torch.tensor(sigma))
        self.A = torch.nn.Parameter(torch.tensor(A))

    def forward(self,x):
        gaussian =  self.A * torch.exp(-(x - self.x0)**2 / (2 * self.sigma**2))
        return gaussian
        

class Circle(torch.nn.Module):
    def __init__(self, x0=0.0, y0=0.0, r=1.0):
        super().__init__()
        self.x0 = torch.nn.Parameter(torch.tensor(x0))
        self.y0 = torch.nn.Parameter(torch.tensor(y0))
        self.r = torch.nn.Parameter(torch.tensor(r))

    def forward(self,x,y):
        distances = torch.sqrt((x-self.x0)**2 + (y - self.y0)**2)
        return distances

class SpringSystem(torch.nn.Module):
    def __init__(self,l0,k, positions):
        super().__init__()
        self.l0 = l0
        self.k = k
        self.positions = torch.nn.Parameter(torch.tensor(positions),requires_grad=True)

    #Finding the length of the spring given the anchor points and the position of the bead. 
    #Current variant accepts the anchors via the positions list. Here the first index on the list is the anchor points.
    def length(self,i):
        x0 = self.positions[i + 1,0] - self.positions[i,0]
        y0 = self.positions[i + 1,1] - self.positions[i,1]
        l = torch.sqrt(x0**2 + y0**2)
        return l

    def forward(self):
        energy_sum = 0.0
        for i in range(len(self.positions) - 1):
            l = self.length(i)
            energy = 0.5 * self.k * (l - self.l0)**2
            energy_sum += energy
        return energy_sum
        

class SpringSystemWithGravity(SpringSystem):
    def forward(self):
        spring_energy = super().forward()
        gravitational_energy = torch.sum(self.positions[:, 1])  # Assuming y is the vertical direction. This is because the gravitational energy is the sum of each of the beads potential energy.
        energy_sum = spring_energy + gravitational_energy
        return energy_sum
        

class YourModelName(torch.nn.Module):
    def __init__(self,bias=False): #Changed it so it can be set to true or false. Thereby removing the need for more layers and hardcoding
        super().__init__()
        self.layer1 = torch.nn.Linear(1,1, bias = bias) #Bias = False to 
    #A single affine layer  s.15 
    def forward(self, x):
        x =  x.view(-1,1)
        x = self.layer1(x)
        return x.flatten()


class YourModelNameWithSiLU(torch.nn.Module):
    def __init__(self): #Removed the bias line cause it didn't make sense
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(1,1),
            torch.nn.SiLU(),
            torch.nn.Linear(1,1)
        )

    def forward(self, x):
        x = x.view(-1,1)
        x = self.net(x)
        return x.flatten() 

class YourModelNameWithTwoSiLU(torch.nn.Module):
    def __init__(self): 
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(1,1),
            torch.nn.SiLU(),
            torch.nn.Linear(1,1),
            torch.nn.SiLU()
        )

    def forward(self, x):
        x = x.view(-1,1)
        x = self.net(x)
        return x.flatten() 

class YourModelNameWithSiLUButBroad(torch.nn.Module):
    def __init__(self): 
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(1,8), #Since we have input output in that order we want it to take 1 value of x and return 8 values of x
            torch.nn.SiLU(),
            torch.nn.Linear(8,1), #Same but in the other order.
        )

    def forward(self, x):
        x = x.view(-1,1)
        x = self.net(x)
        return x.flatten() 


class OverParameterizedModel(torch.nn.Module):
    #Model that follows the 1->8->8->8->1 architecture.
    def __init__(self): 
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(1,8), #Since we have input output in that order we want it to take 1 value of x and return 8 values of x
            torch.nn.SiLU(),
            torch.nn.Linear(8,8),
            torch.nn.SiLU(),
            torch.nn.Linear(8,8),
            torch.nn.SiLU(),
            torch.nn.Linear(8,1)
        )

    def forward(self, x):
        x = x.view(-1,1)
        x = self.net(x)
        return x.flatten() 


class PhysicsAgnostic(torch.nn.Module):
    def __init__(self, N_depth = 2, N_hidden_width=8): 
        super().__init__()
        layers = [torch.nn.Linear(1, N_hidden_width), torch.nn.SiLU()]    
        for _ in range(N_depth - 2):
            layers += [torch.nn.Linear(N_hidden_width,N_hidden_width), torch.nn.SiLU()]
        layers += [torch.nn.Linear(N_hidden_width,1)]
        self.layers = torch.nn.Sequential(*layers)
        self.N_epochs_trained = 0

    def forward(self, x):
        return self.layers(x)

    def prediction_and_derivative(self, x):
        prediction = self.forward(x)
        derivative = torch.autograd.grad(prediction, x, grad_outputs=torch.ones_like(prediction), create_graph=True)[0]
        return prediction, derivative

    def pinn_loss(self, t0, y0, t_random):
        loss_initial = ((self(t0) - y0)**2).mean()

        y_random, dydt_random = self.prediction_and_derivative(t_random)
        rhs = 0.9 * y_random**2 * torch.cos(t_random)

        loss_physics = ((dydt_random - rhs)**2).mean()
        return loss_initial + loss_physics
    
    def train_pinn(self, t0, y0, tmin, tmax, epochs = 2500, lr=1e-3, on_checkpoint=None):
        optimizer = torch.optim.Adam(self.parameters(),lr=lr)
        for epoch in range(epochs):
            optimizer.zero_grad()

            t_random = tmin + (tmax - tmin) * torch.rand(10, 1)
            t_random.requires_grad_(True)

            loss = self.pinn_loss(t0, y0, t_random)
            loss.backward()
            optimizer.step()
            if (epoch + 1) % (epochs // 5) == 0:
                print(f"Epoch {epoch + 1}/{epochs}, Loss: {loss.item():.4f}")
                if on_checkpoint is not None:
                    on_checkpoint(epoch + 1, self)

class RadioactiveDecay(PhysicsAgnostic):
    def __init__(self, lambda0=0.1,w_physics=1.0):
        super().__init__()
        lambda0 = torch.tensor(lambda0, dtype=torch.float32)
        l0 = torch.log(torch.expm1(lambda0))
        self.l0 = torch.nn.Parameter(l0)
        self.w_physics = w_physics

    def rhs(self, c):
        return -self.decay_constant_calc() * c

    def decay_constant_calc(self):
        return torch.nn.functional.softplus(self.l0)
    
    def pinn_loss(self, t0, y0, t_random):
        loss_data, loss_physics = self.loss_components(t0, y0, t_random)
        return loss_data + self.w_physics * loss_physics

    def loss_components(self, t0, y0, t_random):
        loss_initial = ((self(t0) - y0)**2).mean()
        c_random, dcdt = self.prediction_and_derivative(t_random)

        loss_physics = ((dcdt - self.rhs(c_random))**2).mean()
        return loss_initial, loss_physics


class Potential2D:
    xmin = -5
    xmax = 5
    ymin = -5
    ymax = 5
    @classmethod
    def limits(cls):
        return ([cls.xmin , cls.xmax], [cls.ymin , cls.ymax])
    x1, y1 = -2.0, 0.0
    x2, y2 = 2.0, 0.0
    alpha = 10.0
    def __init__(self , k1x=2.0, k1y=5.0,
            k2x=2.0, k2y=0.5, deltaE=1):
        self.k1x = k1x
        self.k1y = k1y
        self.k2x = k2x
        self.k2y = k2y
        self.deltaE = deltaE
    def V1(self , x, y):
        return 0.5 * (self.k1x * (x - self.x1)**2 + self.k1y * (y - self.y1)**2)
    def V2(self , x, y):
        return 0.5 * (self.k2x * (x - self.x2)**2 + self.k2y * (y - self.y2)**2) + self.deltaE
    
    def V(self, x, y):
        a = -self.alpha * self.V1(x, y)
        b = -self.alpha * self.V2(x, y)
        return -np.logaddexp(a, b) / self.alpha

    def metropolis_Monte_Carlo(self, kt, n_steps=100000, x0=0, y0=0, step_size=0.5):
        x = x0
        y = y0
        sample = []
        for _ in range(n_steps):
            new_x = np.random.uniform(self.xmin, self.xmax)
            new_y = np.random.uniform(self.ymin, self.ymax)

            delta_e = self.V(new_x, new_y) - self.V(x, y)
            
            if delta_e <= 0:
                    x = new_x
                    y = new_y
            elif np.random.rand() < np.exp(-delta_e / kt):
                    x = new_x
                    y = new_y
            sample.append((x,y))
        return np.array(sample)

##Qoute: "The main reason behind this is that when the inputs are very small to exceed the normal range of the floating point numbers, then summing up the exponentials within the logarithm function doesn’t return accurate results. 
## Thusly, logaddexp( ) is predominantly used in statistics for returning accurate results, when the calculated probabilities of events are very small."
#I forhold til at bruge np.logaddexp() i stedet for np.log(np.exp() + np.exp()) Source : https://www.askpython.com/python-modules/numpy/numpy-logaddexp

    def contour_of_potential_energy(self , ax):
        Nc = 50
        Xs, Ys = np.meshgrid(np.linspace(self.xmin , self.xmax , Nc),np.linspace(self.ymin , self.ymax , Nc))
        Es = self.V(Xs, Ys)
        levels = np.geomspace(1, 10, 6)
        ax.contourf(Xs, Ys, Es, levels=levels , cmap=cm.YlGnBu)
        ax.contour(Xs, Ys, Es, levels=levels , colors="k")
        ax.set_title("V(x,y)")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(True)
                      
    def plot1d(self , ax):
        xs = np.linspace(self.xmin , self.xmax , 1000)
        zs = self.V(xs, 0)
        ax.plot(xs, zs)
        ax.set_title("V(x,0)")
        ax.set_ylim([-0.5, 13.5])
        ax.grid(True)


class Calc(torch.nn.Module):
    def __init__(self , r0=1.0, a=4.0, eps=2.5, rcut=1.0, lamb=0.5, gauss_r0=np.sqrt(2.0), gauss_sig=0.05, gauss_eps=-10.):
        super().__init__()
        # Learnable parameters
        self.r0 = torch.nn.Parameter(torch.tensor(r0))
        self.a = torch.nn.Parameter(torch.tensor(a))
        self.eps = torch.nn.Parameter(torch.tensor(eps))
        self.gauss_r0 = torch.nn.Parameter(torch.tensor(gauss_r0))
        self.gauss_sig = torch.nn.Parameter(torch.tensor(gauss_sig))
        self.gauss_eps = torch.nn.Parameter(torch.tensor(gauss_eps))
        self.rcut = torch.nn.Parameter(torch.tensor(rcut))
        self.lamb = torch.nn.Parameter(torch.tensor(lamb))

    def cosine_cutoff(self , r):
        f = torch.zeros_like(r)
        mask1 = r <= self.rcut
        mask2 = (r > self.rcut) & (r < self.rcut + self.lamb)
        f[mask1] = 1.0
        f[mask2] = 0.5 + 0.5 * torch.cos(torch.pi * (r[mask2] - self.rcut) / self.lamb)
        return f
    def V(self , r):
        f = self.cosine_cutoff(r)
        g = self.gauss_eps * torch.exp(-((r - self.gauss_r0)**2) / self. gauss_sig**2)
        morse = self.eps * ((1.0 - torch.exp(-self.a * (r - self.r0)))**2 - 1.0)
        return f * (g + morse)
    def forward(self , r):
        return self.V(r)


#plotter function for all nessecary systems used throughout the course. Hopefully.
def plot_system(
    system=None,
    xmin=-3,
    xmax=3,
    kt=None,
    sample=None,
    ax=None,
    N=1000,
    bins=50,
    plot_potential=True,
    plot_probability=True,
    x=None,
    y=None,
    label=None):

    if ax is None:
        fig, ax = plt.subplots()

    ax.grid(True)

    if x is not None and y is not None:
        ax.plot(x, y, label=label)

        if label is not None:
            ax.legend()

        return ax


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
        ax.hist(sample, bins=bins, density=True, alpha=0.4, label="Sample")

    ax.set_xlabel("x")
    ax.legend()
    return ax
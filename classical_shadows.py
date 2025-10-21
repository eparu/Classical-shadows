import numpy as np
from quspin.basis import spinful_fermion_basis_general
from quspin.operators import hamiltonian, quantum_operator, exp_op
from numpy.random import uniform, normal 
from scipy.stats import unitary_group
import os




class FermiHubbardModel:
    def __init__(self, Lx, Ly, N_up=None, N_down=None, Lx_sublattice=None, Ly_sublattice=None, full_basis=False, delta_t=1.0, t1=10.0, J=1.0, U=1.0, W=1.0, disorder_type="SD", disorder_seed=42):
    
        self.Lx = Lx
        self.Ly = Ly
        if Lx_sublattice is None:
            self.Lx_sublattice = Lx
        else:
            self.Lx_sublattice = Lx_sublattice

        if Ly_sublattice is None:
            self.Ly_sublattice = Ly
        else:
            self.Ly_sublattice = Ly_sublattice

        self.sublattice_indices = [self.coord_to_index(x, y)
                                for y in range(self.Ly_sublattice) for x in range(self.Lx_sublattice)]
        
        self.full_basis = full_basis
    
        self.J = J
        self.U = U
        self.W = W
        self.delta_t = delta_t
        self.t1 = t1
        self.t0 = 0
        self.N_2d = Lx * Ly

        if N_up is None:
            self.N_up = self.N_2d // 2 + self.N_2d % 2
        else:
            self.N_up = N_up
        if N_down is None:
            self.N_down = self.N_2d // 2
        else:
            self.N_down = N_down

        self.N_tstep = int(self.t1 / delta_t)
        self.disorder_seed = disorder_seed
        self.disorder_type = disorder_type
        np.random.seed(self.disorder_seed)
        self.args = {"check_symm": False, "check_herm": False}
        self._build_basis()
        self._build_static_terms()

    def coord_to_index(self, x, y):
        return y * self.Lx + x

    def _build_basis(self):
        if self.full_basis:
            self.basis = spinful_fermion_basis_general(
                self.N_2d,
                double_occupancy=True
            )
        else:
            self.basis = spinful_fermion_basis_general(
                self.N_2d,
                Nf=(self.N_up, self.N_down),
                double_occupancy=True
            )

    def _build_static_terms(self):
        interaction = [[self.U, i, i] for i in range(self.N_2d)]
        hopping_left, hopping_right = [], []

        for y in range(self.Ly_sublattice):
            for x in range(self.Lx_sublattice):
                i = self.coord_to_index(x, y)
                if x < self.Lx_sublattice - 1:
                    j = self.coord_to_index(x+1, y)
                    hopping_right.append([-self.J, i, j])
                    hopping_left.append([self.J, i, j])
                if y < self.Ly_sublattice - 1:
                    j = self.coord_to_index(x, y+1)
                    hopping_right.append([-self.J, i, j])
                    hopping_left.append([self.J, i, j])

        self.static = [
            ["+-|", hopping_left],
            ["-+|", hopping_right],
            ["|+-", hopping_left],
            ["|-+", hopping_right],
            ["n|n", interaction]
        ]

    def _time_dependence_of_disorder(self, t, ind):
        t_ind = int(t / self.delta_t)
        coefs = self.disorder_list[ind]

        if t_ind == len(coefs):
            return coefs[-1]
        if t_ind > len(coefs):
            raise ValueError("t_ind exceeds the length of the disorder coefficients.")
        return coefs[t_ind]

    def _update_disorder(self, seed=None):
        if seed is not None:
            np.random.seed(seed)

        if self.disorder_type == "SD":
            self.disorder_list = np.random.normal(0, self.W, size=(2*len(self.sublattice_indices), self.N_tstep))

        elif self.disorder_type == "SI":
            disorder_list = np.random.normal(0, self.W, size=(len(self.sublattice_indices), self.N_tstep))
            self.disorder_list = np.concatenate([disorder_list, disorder_list])

        elif self.disorder_type == "ESD":
            disorder_list = np.random.normal(0, self.W, size=(len(self.sublattice_indices), self.N_tstep))
            self.disorder_list = np.concatenate([disorder_list, -disorder_list])

        elif self.disorder_type == "combined":
            self.disorder_list = []
            for t in range(self.N_tstep):
                disorder_t = np.random.normal(0, self.W, size=len(self.sublattice_indices))
                if t % 2 == 0:
                    full_disorder = np.concatenate([disorder_t, -disorder_t])
                else:
                    full_disorder = np.concatenate([disorder_t, disorder_t])
                self.disorder_list.append(full_disorder)
            self.disorder_list = np.array(self.disorder_list).T

        else:
            raise ValueError("Unknown disorder type: {}".format(self.disorder_type))
        

    def _build_dynamic_terms(self):
        self.dynamic = [
            ["n|", [[1.0, i]], self._time_dependence_of_disorder, [i]] for i in self.sublattice_indices] +[
            ["|n", [[1.0, i]], self._time_dependence_of_disorder, [self.N_2d+i]] for i in self.sublattice_indices]
        
    def _build_hamiltonian(self):
        self._H = hamiltonian(self.static, self.dynamic, basis=self.basis, dtype=np.complex64, **self.args)
    
    def update_dynamic_term(self, seed=None):
        self._update_disorder(seed=seed)
        self._build_dynamic_terms()
        self._build_hamiltonian()


    @property
    def Sz(self):
        if not hasattr(self, "_Sz"):
            up_list    = [[ 0.5, i] for i in range(self.N_2d)]
            dn_list    = [[-0.5, i] for i in range(self.N_2d)]
            self._Sz = quantum_operator({"S_z_total": [["n|", up_list], ["|n", dn_list]]}, basis=self.basis)
        return self._Sz
    
    @property 
    def H(self):
        return hamiltonian(self.static, [], basis=self.basis, dtype=np.complex64, **self.args)
            
    @property
    def ground_state(self):

        if not hasattr(self, "_ground_state"):
            _, self._ground_state = self.H.eigsh(0, k=1, maxiter=1e4, which="SA")
        return self._ground_state

    def direct_evolution(self, v0, t1=None, seed=42, dm=False):
        if t1 is None:
            t1 = self.t1
        elif t1 > self.t1:
            raise ValueError("t_final must be less than or equal to t_fina; of the model.")
        eom = "LvNE" if dm else "SE"

        self.update_dynamic_term(seed=seed)
        solver_args = {'nsteps': 1e6}
        psi_t = self._H.evolve(v0, self.t0, t1, eom=eom, solver_name="vode", **solver_args)
        #psi_t = self._H.evolve(v0, self.t0, t1, eom=eom)
        return psi_t
    
    def reversed_evolution(self, v0, t1=None, seed=42, dm=False):
        if t1 is None:
            t1 = self.t1
        elif t1 > self.t1:
            raise ValueError("t_final must be less than or equal to t_fina; of the model.")
        
        eom = "LvNE" if dm else "SE"
        
        self.update_dynamic_term(seed=seed)
        solver_args = {'nsteps': 1e4}
        psi_t = self._H.evolve(v0, t1, self.t0, eom=eom, solver_name="vode", **solver_args)

        #psi_t = self._H.evolve(v0, t1, self.t0, eom=eom)
        return psi_t
    


class HaarUnitaries:
    def __init__(self, Lx, Ly, full_basis=False, preserve_Sz=False):
        self.Lx = Lx
        self.Ly = Ly
        self.N_2d = Lx * Ly

        self.full_basis = full_basis
        self.preserve_Sz = preserve_Sz
        
        self._build_basis()
        if preserve_Sz == False:
            self._mark_Sz_blocks()
    
    @property
    def Sz_blocks(self):
        if self.preserve_Sz == False:
            raise ValueError("Sz_blocks are not defined for HaarUnitaries with preserve_Sz=False")
        if not hasattr(self, "_Sz_blocks"):
            self._mark_Sz_blocks()
        return self._Sz_blocks
    @property
    def Sz(self):
        if not hasattr(self, "_Sz"):
            up_list    = [[ 0.5, i] for i in range(self.N_2d)]
            dn_list    = [[-0.5, i] for i in range(self.N_2d)]
            self._Sz = quantum_operator({"S_z_total": [["n|", up_list], ["|n", dn_list]]}, basis=self.basis)
        return self._Sz

    def haar_unitary_preserving_sz(self, seed=None):
        dim = self.basis.Ns
        rng = np.random.default_rng(seed)

        sz_sectors = {}
        for i in range(dim):
            basis_state = np.zeros(dim, dtype=complex)
            basis_state[i] = 1.0
            weight = self.Sz.expt_value(basis_state)
            sz_sectors.setdefault(weight, []).append(i)

        U = np.zeros((dim, dim), dtype=complex)
        for sector_indices in sz_sectors.values():
            block_dim = len(sector_indices)
            if block_dim == 1:
                # 1D block: just put identity (phase freedom optional)
                U[sector_indices[0], sector_indices[0]] = 1.0
                continue

            block_U = unitary_group.rvs(block_dim, random_state=rng)

            for i, row_idx in enumerate(sector_indices):
                for j, col_idx in enumerate(sector_indices):
                    U[row_idx, col_idx] = block_U[i, j]

        return U


    def _build_unitary(self, seed=None):
        if not self.preserve_Sz:
            return unitary_group.rvs(self.basis.Ns, random_state=seed)
        else:
            return self.haar_unitary_preserving_sz(seed=seed)
        
    def _build_basis(self):
        if self.full_basis:
            self.basis = spinful_fermion_basis_general(
                self.N_2d,
                double_occupancy=True
            )
        else:
            self.basis = spinful_fermion_basis_general(
                self.N_2d,
                Nf=(self.N_2d//2 + self.N_2d%2, self.N_2d//2),
                double_occupancy=True
            )

    def _mark_Sz_blocks(self):
        self._Sz_blocks = {}
        for i in range(self.basis.Ns):
            basis_state = np.zeros(self.basis.Ns, dtype=complex)
            basis_state[i] = 1.0
            weight = self.Sz.expt_value(basis_state)
            self._Sz_blocks.setdefault(weight, []).append(i)


    def direct_evolution(self, v0, seed=None, dm=False):
        U = self._build_unitary(seed=seed)
        if dm == False:
            psi_t = np.dot(U, v0)
        else:
            psi_t = np.dot(U, v0)
            psi_t = np.dot(psi_t, U.conj().T)
        return psi_t
    
    def reversed_evolution(self, v0, seed=None, dm=False):
        U = self._build_unitary(seed=seed)
        if dm == False:
            psi_t = np.dot(U.conj().T, v0)
        else:
            psi_t = np.dot(U.conj().T, v0)
            psi_t = np.dot(psi_t, U)
        return psi_t
    

    
class ClassicalShadow():
    def __init__(self, model, psi0, n_shots=None, unitaries_seed=None, measurement_seed=None):
        self.model = model
        self.psi0 = psi0
        self.n_shots = n_shots

        if np.ndim(self.psi0) == 2 and self.psi0.shape[0] == self.psi0.shape[1]:
            self.density_matrix = True
            self.d = self.psi0.shape[0]
        else:
            self.density_matrix = False
            self.d = len(self.psi0.flatten())
            
        
        self.rng_measurement = np.random.default_rng(measurement_seed)
        self.unitaries_seed = unitaries_seed
    

    @property
    def measurement_outcome(self):
        if not hasattr(self, "_measurement_outcome"):
            self.measure()
        return self._measurement_outcome

    def measure(self):
    
        psi = self.model.direct_evolution(self.psi0, seed=self.unitaries_seed, dm=self.density_matrix)

        if self.density_matrix:
            probabilities = [np.real(psi[i, i]) for i in range(psi.shape[0])]
        else:
            probabilities = np.absolute(psi)**2

        assert np.abs(np.sum(probabilities)-1) <= 1e-4, print("sum of probabilities is not 1, sum=", np.sum(probabilities))
        probabilities /= np.sum(probabilities)

        if self.n_shots == None:
            self._measurement_outcome = probabilities
        else:
            self._measurement_outcome = self.rng_measurement.choice(np.arange(self.d), size=self.n_shots, p=probabilities)

        #indices of the measurement outcome
       
        return self._measurement_outcome
    
        
    def _one_shot_preshadow(self, outcome_index):
        outcome = np.zeros(self.d, dtype=np.complex64)
        outcome[outcome_index] = 1.0
        # reverse the random quench
        outcome = self.model.reversed_evolution(outcome, seed=self.unitaries_seed)
        return outcome
    
    
    def construct_shadow(self):
    
        if self.n_shots is None:
            probabilities = self.measure()
            rho_shadow = np.zeros((self.d, self.d), dtype=np.complex64)

            for i in range(len(probabilities)):
                if probabilities[i] < 1e-8:
                    continue
                outcome = np.zeros(self.d, dtype=np.complex64)
                outcome[i] = 1.0

                rho_shadow += probabilities[i] * ((self.d+1)*np.outer(outcome, np.conj(outcome)) - np.eye(len(rho_shadow)))

            self.rho_shadow = rho_shadow
        else:

            outcome_indices = self.measure()
            rho_shadow = np.zeros((self.d, self.d), dtype=np.complex64)

            for index_outcome in outcome_indices:
                outcome = self._one_shot_preshadow(index_outcome)
                rho_shadow += np.outer(outcome, np.conj(outcome))
            rho_shadow /= self.n_shots   

            rho_shadow += (self.d+1) * rho_shadow-np.eye(len(rho_shadow))
            self.rho_shadow = rho_shadow

    def get_shadow(self):
        if not hasattr(self, "rho_shadow"):
            self.construct_shadow()
        return self.rho_shadow



def median_of_means(results_list, N, K):
    assert len(results_list) >= N * K, "Not enough samples for the requested (N, K) configuration"
    means = []
    for k in range(K):
        # Indices for the k-th batch
        start = k * N
        end = start + N
        batch_shadows = results_list[start:end]
        
        # Compute mean for the batch
        batch_mean = np.mean(batch_shadows)
        means.append(batch_mean)
    
    # Return the median of the batch means
    return np.median(means)



def estimate_observables_parallel(i, psi0, operators_list, **model_kwargs):
    model = FermiHubbardModel(**model_kwargs)
    
    shadow = ClassicalShadow(model, psi0, unitaries_seed=i, measurement_seed=i)
    shadow = shadow.get_shadow()
    results = np.zeros(len(operators_list), dtype=float)

    for i in range(len(operators_list)):
        result = operators_list[i].expt_value(shadow)
        results[i] = np.real(result)
    return results


def make_shadow(i, psi0, **model_kwargs):
    model = FermiHubbardModel(**model_kwargs)
    shadow = ClassicalShadow(model, psi0, unitaries_seed=i, measurement_seed=i)
    return shadow.get_shadow()


def make_shadow_from_model(i, psi0, model):
    shadow = ClassicalShadow(model, psi0, unitaries_seed=i, measurement_seed=i)
    return shadow.get_shadow()


def generate_one_shadow(i, psi0, prefix, **model_kwargs):
    """
    Generate one classical shadow and save it to file.
    """
    shadow = make_shadow(i, psi0, **model_kwargs)
    #save shadow to file
    file_name = f"data_{model_kwargs['disorder_type']}_{model_kwargs['Lx']}x{model_kwargs['Ly']}/{prefix}"
    #create directory if it does not exist
    if not os.path.exists(file_name):
        os.makedirs(file_name)
    
    file_path = os.path.join(file_name, 
                             f"tf{model_kwargs['t1']}_deltat{model_kwargs['delta_t']}_shadow_{i}.npz")
    np.savez(file_path, shadow)



def load_shadow(i, prefix, **model_kwargs):
    """
    Load one classical shadow from file.
    """
    file_name = f"data_{model_kwargs['disorder_type']}_{model_kwargs['Lx']}x{model_kwargs['Ly']}/{prefix}"
    file_path = os.path.join(file_name, 
                             f"tf{model_kwargs['t1']}_deltat{model_kwargs['delta_t']}_shadow_{i}.npz")
    data = np.load(file_path)
    return data["arr_0"]

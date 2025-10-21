### Classical Shadows with Quenched Disorder in Cold Atoms

This project implements the **classical shadows** protocol for quantum state tomography, as introduced in [this paper](https://arxiv.org/pdf/2002.08953), tailored for a cold atoms platform.

A key difference from the standard protocol is the method for generating random unitaries. Instead of unitaries which form 2-design, we use unitaries formed by a sequence of quantum quenches, each of duration $\Delta t$.

The unitary evolution is given by:

$$
U = \prod_{\alpha=1}^n e^{-i \Delta t  H_\alpha}
$$

Each generator $H_\alpha$ in the sequence is a quenched Hamiltonian defined as:

$$
H_\alpha = H_{FH} + \sum_{i,\sigma} h^\alpha_{i\sigma} n_{i\sigma}
$$

where:
- $H_{FH}$ is the Fermi-Hubbard Hamiltonian:
  $H_{FH} = -t \sum_{\langle ij\rangle,\sigma} (c_{i\sigma}^\dagger c_{j\sigma} + h.c.) + U \sum_i n_{i\uparrow} n_{i\downarrow}$
- $\sum_{i,\sigma} h^\alpha_{i\sigma} n_{i\sigma}$ represents a local disorder potential applied during the $\alpha$-th quench.

Disorder potential parameter $ h^\alpha_{i\sigma}$ is generated randomly from normal distribution.

The following models for the quench potential $ h_{i\sigma}^\alpha $ are implemented:

1.  **Spin-Independent (SI) Disorder:**

    The same random potential is applied to both spin up and down
    
    $$h_{i\uparrow} = h_{i\downarrow} \sim \mathcal{N}(0, W)$$
    
    This model is easier to implement experimentally.

2.  **Spin-Dependent (SD) Disorder:**
   
    Independent random potentials are applied to each different spins.
    
    $$h_{i\uparrow} \sim \mathcal{N}(0, W), \quad h_{i\downarrow} \sim \mathcal{N}(0, W)$$

3.  **Easy Spin-Dependent (ESD) Disorder:**
    Potential for spin-down is the negative of the potential for spin-up:
   $$h_{i\uparrow} \sim \mathcal{N}(0, W), \quad h_{i\downarrow} = -h_{i\uparrow}$$


# Final-unitary control: model-based learning vs. reinforcement learning

Two learners correct the same control pulse for the same unknown flux crosstalk on a simulated two-transmon device. This file explains how each one works and compares them.

**Result:** fit-replan is better on the device it is asked to fix. It reaches a final-map fidelity of 0.998 after 2 hardware pulses. The RL, a model-free contextual bandit set up as in Jaouadi & Ashhab, trains on 10^5 simulated devices. With PPO it then corrects the hardware in one pulse to 0.929 (median of 3 seeds), if it is told the crosstalk. SAC, the paper's best agent, reaches only 0.48 with the paper's settings.

If the hardware also has an error outside fit-replan's fit, the ranking depends on the error. With a flux offset, RL beats fit-replan, which stays near 0.4 for an offset on qubit 2. In the two flux-offset cases where it was tried, map-fit-replan beat both.

## Files

| File | Role |
|---|---|
| `two_qubit_model.py` | Hamiltonian, controls, simulator |
| `ilc.py` | Simulator-side learners: `run_final_unitary_ilc` (fit-replan, map-fit-replan), `run_nominal_ilc` (ilc-nominal), `run_fitted_ilc` (ilc-fitted) |
| `rl_control.py` | RL version: batched simulator, bandit environment, policy, PPO |
| `Qutip_Sim_Final_Unitary_ILC.ipynb` | Original ILC study |
| `Qutip_Sim_Final_Unitary_RL.ipynb` | RL version and the comparison reported here |
| `data/rl_vs_ilc.npz` | Saved results behind the RL notebook's figures and tables |
| `experiments_swap.py` | Batch runner for the four model-based methods (`data/swap/`) |
| `Results_SWAP.ipynb` | Report figures: the four methods and RL |

Units are ns, GHz, mA and pH throughout.

## The problem

- **Nominal pulse:** a π pulse on qubit 1, then a flux pulse that swaps the excitation to qubit 2. It has 2438 slices on 6 channels (`I1, I2, ux1, ux2, uy1, uy2`).
- **Mismatch:** the pulse was designed for a crosstalk of `M[0,1] = M[1,0] =` 0.05 pH, but the "hardware" has 0.55 pH. Fidelity drops to 0.037.
- **Goal:** change the pulse so that the hardware's final unitary matches the nominal one, `U_TARGET`, for every computational input.
- **Score:** final-map fidelity, $|\mathrm{Tr}(A^\dagger B)|^2 / (\mathrm{Tr}(A^\dagger A)\,\mathrm{Tr}(B^\dagger B))$ on the computational block. It is computed exactly, for logging only. Neither learner sees it.

Both learners describe corrections with SVD modes: $\Delta a = V_r c$, where $V_r$ holds the top $r$ right-singular vectors of $J_U = \partial U_T/\partial a$. The main comparison uses $r = 8$.

## Method names

The report compares four model-based methods and RL. Their names place them among standard robotics / ILC methods:

| Name | Pulse update | Robotics / control analogue |
|---|---|---|
| `fit-replan` | fit 2 crosstalk terms, re-plan on the fitted model | grey-box system ID, then re-optimise (the "two-step" approach) |
| `map-fit-replan` | same, MAP fit of 11 parameters with priors | same, with a Bayesian fit |
| `ilc-nominal` | one step along the measured error, nominal model's Jacobian | classic model-based (plant-inversion) ILC |
| `ilc-fitted` | same step, Jacobian of the fitted model | ILC with an identified learning matrix (qilc's `svd_fitted`) |

The two ILC methods start from the nominal pulse and take one step per pulse from the measured error, a_{k+1} = a_k − γ V_r c with c fitted to e_k = y_meas − y_target. They track the nominal trajectory at every measured time (4 times × 2 states × 6 Paulis), which gives the step more data than the final time alone, at the cost of not optimizing the final-map fidelity directly. As in lecture-style ILC this is an inexact Newton step: the residual is the true one, only the Jacobian is approximate. The two re-plan methods use the hardware data only to fit the model, then optimize the final-map fidelity offline on it, so they converge to the optimum of the fitted model.

Older runs named `ilc`, `map` and `nofit` are fit-replan, map-fit-replan and ilc-nominal.

## How fit-replan works

Each iteration of `run_final_unitary_ilc`:

1. **Measures** one pulse at 4 times, on 2 input states, for 6 Pauli observables (1000 shots each).
2. **Fits** two crosstalk parameters, `M[0,1]` and `M[1,0]`, to all the data so far.
3. **Plans** a new pulse on the fitted model with Gauss-Newton steps in the top 8 SVD modes of $J_U = \partial U_T/\partial a$, recomputing $J_U$ and its modes at each step.

The hardware only has to reveal two numbers. Exact gradients from the model do the rest. The first fit is ambiguous: after one pulse it gives `M[1,0]` = −0.45 instead of 0.55, and the second pulse resolves it.

## How the RL works

The RL follows the residual contextual-bandit calibration of Jaouadi & Ashhab, [PRA 114, 022463 (2026)](https://journals.aps.org/pra/pdf/10.1103/717q-ypkg), Sec. IV, with the crosstalk in place of the paper's qutrit frequency offsets. `train_agent` runs one-step episodes (Sec. IV.C):

1. **Device:** draw $(\delta m_{12}, \delta m_{21}) \sim \mathcal N(0, \sigma_m^2)$ with $\sigma_m$ = 0.5 pH, so $m_{12} = 0.05 + \delta m_{12}$ and $m_{21} = 0.05 + \delta m_{21}$. The hardware is a 1σ device.
2. **Baseline:** $F_{\rm base}$, the fidelity of the nominal pulse on that device.
3. **Context:** $o = (\delta m_{12}, \delta m_{21})/\sigma_m$. The hardware's context is (1, 1).
4. **Action:** $a \in [-1, 1]^{120}$, i.e. $K = 20$ cosine coefficients for each of the 6 channels.
5. **Pulse:** Eq. (9) of the paper, $\Delta a_i(j) = \sum_{k=1}^{K} s_i a_{ik} \cos[\pi k (j+1/2)/N]$, with $s_i$ = 0.05 mA on the currents and 0.02 GHz on the drives.
6. **Reward:** $r = F_{\rm RL} - F_{\rm base}$, where $F$ is the paper's average gate fidelity (Eq. 7) on the computational block, leakage-aware and divided by its value at the target (0.983, because the target map leaks slightly). The episode ends.

The agent is model-free. It sees only the context and the reward, never the Hamiltonian, a gradient or the SVD modes. As in the paper, training runs on simulated devices. Afterwards, correcting a device takes one forward pass and one pulse, but it needs that device's crosstalk as the context.

**Agents.** As in the paper, both use two hidden layers of 256 ReLU units and a learning rate of 3e-4. The discount factor and target networks have no effect on one-step episodes. Other settings:
- **PPO:** 64 episodes per update, 10 epochs, clip 0.2, state-independent log std starting at −4.
- **SAC:** twin critics, automatic entropy tuning with target entropy −360, 2048 warm-up episodes, 0.25 gradient steps per episode.

Training uses 10^5 episodes per run with rewards from a single-precision simulator. That simulator differs from the double-precision one by 2e-5 and is about twice as fast. Every reported fidelity uses double precision.

### Differences from the paper

| | Paper | Here |
|---|---|---|
| Uncertain parameters, context | $\delta\omega_1, \delta\omega_2$ | $\delta m_{12}, \delta m_{21}$ |
| Baseline pulse | GRAPE | nominal pulse |
| Channels × K | 2 × 20 = 40 | 6 × 20 = 120 |
| Nominal pulse on the test device | 0.92 | 0.037 |
| Agents | SAC, TD3, DDPG, PPO | SAC, PPO |

These choices were forced by the problem:

- **All six channels.** The cosine basis has no constant term, since k starts at 1. The crosstalk correction follows the flux pulse and has a nonzero mean, so on the flux channels alone the basis caps the hardware fidelity at 0.976. On all six channels the cap is 0.99995. Both numbers come from a search with exact hardware gradients (`basis_ceiling`). It is an oracle, not a learner: these caps bound what any agent could reach with the basis and are not RL results.
- **Action scale and initial exploration.** The paper gives no scale. Here the box must reach about 0.03–0.07 mA for 1–2σ devices, but the gate already breaks for random coefficients of about 0.003 mA. So the agents start at the nominal pulse, with output layers near zero, and with small exploration. With a larger scale or wider exploration, both agents collapsed.
- **Simulator.** The simulator uses scaling and squaring, so that large trial pulses stay unitary. Without it, SAC exploited Taylor-step errors and reported fidelities above 1.

## Results

### The hardware device

The notebook shows each learner's final pulse and the populations from |00⟩ during the gate (same plots as the ILC notebook) right after this comparison. The RL pulses ripple on all six channels, a side effect of the cosine basis; the ILC pulse stays close to the nominal one.

PPO: 3 seeds. SAC: 1 seed. ILC: 5 seeds. "Pulses" counts pulses played on the hardware. All RL rows are one forward pass of the trained policy.

| | fit-replan | RL |
|---|---|---|
| Final fidelity, median | 0.9982 | 0.9687 |
| Final fidelity, range | 0.9981–0.9983 | 0.6754–0.9713 |
| Pulses to reach 0.90 | 2 | 456 (4 of 5 seeds) |
| Pulses to reach 0.965 | 2 | 736 (4 of 5 seeds) |
| Shots to reach 0.965 | 96 thousand | 11.8 million (4 of 5 seeds) |
| Pulses to reach 0.99 | 2 | never |
| Simulation time per run | 163 s | 80 s |

RL costs are medians over the seeds that got there. Simulation time does not measure learning efficiency: fit-replan spends its time on model fits and planning, and the RL code uses a faster batched simulator. On a real device, pulses and shots are the cost that matters.

### Where the RL error comes from

| Modes | fit-replan | RL | Best possible with the fixed modes |
|---|---|---|---|
| 4 | 0.9958 | 0.9493 | 0.9566 |
| 8 | 0.9982 | 0.9676 | 0.9714 |
| 16 | 0.9996 | 0.9663 | 0.9714 |
| 32 | 0.9689 | 0.9885 | 0.9921 |

This table is one seed per entry. The last column comes from a search with exact hardware gradients (`subspace_ceiling`). It is a local search, so the true limit could be slightly higher.

- **The fixed modes are the main limit.** RL lands within 0.01 of the best its modes allow at every rank. The modes come from the wrong (offline) model, where `I2` barely affects the gate, so they contain almost no `I2` correction. fit-replan recomputes its modes on the fitted model and does correct `I2`.
- **Shot noise is not the limit.** With an exact reward, RL at rank 8 reaches 0.9693, about the same.
- **RL can get stuck.** Seed 4 settled at 0.68. A gradient search started from the nominal pulse stops at a similar fidelity, which suggests a local optimum.
- **More modes help RL and hurt fit-replan at rank 32.** This is one seed, so treat it as a lead, not a finding.

### Ensemble of devices (paper Sec. VI.D)

These are 100 new devices from the noise model, scored by normalized average fidelity, mean ± std.

| Pulse | Mean survival |
|---|---|
| Nominal | 0.178 |
| State-conditioned RL | 0.958 |
| Gate-task RL | 0.956 |
| fit-replan | 0.989 |

Choosing a pulse per state gained almost nothing. The pulses picked for the four basis states all score about 0.97 as gates, so the network learned nearly the same correction for every input. That makes sense: crosstalk is a property of the device, not of the input state.

### An error fit-replan isn't told about

The hardware gets a second error on top of the 0.55 pH crosstalk. fit-replan still fits only the two crosstalk parameters. The RL policies get the true crosstalk (1, 1) as context, and their training never contained such an error; they are evaluated once, with no retraining. Entries are the final fidelity, median of 3 seeds with the range in brackets. SAC has 1 seed.

| Hidden error | fit-replan | PPO | SAC | map-fit-replan (1 seed) |
|---|---|---|---|---|
| `J` −20% | **0.941** (0.940–0.941) | 0.836 (0.820–0.842) | 0.457 | |
| `J` −10% | **0.980** (0.979–0.980) | 0.890 (0.873–0.896) | 0.471 | |
| `J` +10% | **0.992** (0.992–0.993) | 0.951 (0.937–0.962) | 0.480 | |
| `J` +20% | **0.960** (0.960–0.962) | 0.956 (0.945–0.970) | 0.475 | |
| Qubit 1 offset −0.01 Φ₀ | **0.814** (0.813–0.853) | 0.179 (0.117–0.202) | 0.011 | |
| Qubit 1 offset +0.01 Φ₀ | 0.905 (0.648–0.917) | 0.256 (0.220–0.340) | 0.079 | **0.986** |
| Qubit 2 offset −0.02 Φ₀ | **0.444** (0.443–0.445) | 0.057 (0.046–0.108) | 0.018 | |
| Qubit 2 offset +0.02 Φ₀ | 0.397 (0.395–0.402) | 0.033 (0.017–0.061) | 0.020 | **0.967** |

- **Wrong `J`:** fit-replan still finds the right crosstalk (about 0.55), so it only loses what the wrong `J` costs.
- **Flux offset:** fit-replan explains the offset as crosstalk and fits wrong values, such as 1.58 and −0.58. It then plans on a wrong model, and more iterations do not reliably help.
- **fit-replan can tell that something is wrong.** In these runs its misfit (chi2 per measurement, about 1 for a correct model) ended between 7 and 147.
- **RL can still get stuck.** One seed in three did so in three of the eight cases. RL also still needs thousands of pulses; the model-based methods use 6.
- **map-fit-replan beat RL in both cases tried.** It fits 11 parameters with priors. It did not recover the true offsets (for qubit 2 it fitted 0.008 instead of 0.02), so a good pulse here does not mean a correct model.

## Limits of the comparison

- **The main comparison tells fit-replan what is wrong.** It fits exactly the two parameters that differ. The hidden-error section removes that advantage.
- **The hidden-error runs are few.** They use 3 seeds, and only 1 for the MAP fit, which was tried on two of the eight errors.
- **The measurements differ.** The model-based methods use Pauli expectations at several times; RL uses survival probabilities at the final time. Shot counts are comparable, but the data are not identical.
- **RL was tuned lightly.** Batch size and learning rate came from a sweep of five settings, with one or two seeds each, judged by the true fidelity. A learning rate of 3e-3 was unstable. Other algorithms such as SAC might need fewer pulses, but with the same modes they face the same limit.
- **Everything is simulated**, without decoherence or drift.

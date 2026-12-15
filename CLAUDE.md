# Final-unitary control: SVD-ILC vs. reinforcement learning

Two learners correct the same control pulse on the same simulated two-transmon device. This file explains how each one works and compares them.

**Result:** the ILC is better when it knows which parameters are wrong. It reaches a final-map fidelity of 0.998 after 2 hardware pulses. RL levels off at about 0.97 after roughly 700 pulses, and one seed in five gets stuck at 0.68. Most of RL's remaining error comes from the fixed pulse modes it was given, not from the learning.

If the hardware also has an error outside the ILC's fit, the ranking depends on the error. With a flux offset, RL beats the standard ILC, which stays near 0.4 for an offset on qubit 2. In the two flux-offset cases where it was tried, the MAP-fit ILC beat both.

## Files

| File | Role |
|---|---|
| `two_qubit_model.py` | Hamiltonian, controls, simulator |
| `ilc.py` | SVD-ILC; the final-unitary loop is `run_final_unitary_ilc` |
| `rl_control.py` | RL version: batched simulator, bandit environment, policy, PPO |
| `Qutip_Sim_Final_Unitary_ILC.ipynb` | Original ILC study |
| `Qutip_Sim_Final_Unitary_RL.ipynb` | RL version and the comparison reported here |
| `data/rl_vs_ilc.npz` | Saved results behind the RL notebook's figures and tables |

The RL notebook needs `qutip>=5` and `torch` (both in `requirements.txt`). A full run takes about 45 minutes on a laptop CPU up to the hidden-error section, which adds well over an hour using 5 parallel processes. Units are ns, GHz, mA and pH throughout.

## The problem

- **Nominal pulse:** a π pulse on qubit 1, then a flux pulse that swaps the excitation to qubit 2. It has 2438 slices on 6 channels (`I1, I2, ux1, ux2, uy1, uy2`).
- **Mismatch:** the pulse was designed for a crosstalk of 0.05 pH, but the "hardware" has 0.55 pH. Fidelity drops to 0.037.
- **Goal:** change the pulse so that the hardware's final unitary matches the nominal one, `U_TARGET`, for every computational input.
- **Score:** final-map fidelity, $|\mathrm{Tr}(A^\dagger B)|^2 / (\mathrm{Tr}(A^\dagger A)\,\mathrm{Tr}(B^\dagger B))$ on the computational block. It is computed exactly, for logging only. Neither learner sees it.

Both learners describe corrections with SVD modes: $\Delta a = V_r c$, where $V_r$ holds the top $r$ right-singular vectors of $J_U = \partial U_T/\partial a$. The main comparison uses $r = 8$.

## How the ILC works

Each iteration of `run_final_unitary_ilc`:

1. **Measures** one pulse at 4 times, on 2 input states, for 6 Pauli observables (1000 shots each).
2. **Fits** two crosstalk parameters, `M[0,1]` and `M[1,0]`, to all the data so far.
3. **Plans** a new pulse on the fitted model with Gauss-Newton steps, recomputing $J_U$ and its modes at each step.

The hardware only has to reveal two numbers. Exact gradients from the model do the rest.

## How the RL works

`train_rl` treats the problem as a one-step contextual bandit, trained with PPO:

1. **Input:** the state vectors of the four computational inputs. Each goes through the same small network, and the results are averaged.
2. **Output:** the mean and width of a Gaussian over the 8 mode coefficients $c$.
3. **Episode:** sample $c$, play $a_0 + V_r c$ on the hardware, measure the reward.
4. **Reward:** survival probability averaged over 16 product probe states (1000 shots each): apply the pulse, undo the target map, count returns.
5. **Update:** PPO on batches of 16 pulses, 300 updates.

RL uses the offline model once, to get the modes and the target. After that it has no model and no gradients.

**Why the network sees all four inputs at once.** A gate needs one pulse that works for every input, so the pulse cannot depend on the input state. The network's input is therefore constant in this task, and it learns a single distribution. The notebook also trains a version that sees one state at a time and may choose a different pulse for each (last section below).

**Relation to the paper.** The bandit formulation and the low-dimensional residual correction follow Jaouadi & Ashhab, [PRA 114, 022463 (2026)](https://journals.aps.org/pra/pdf/10.1103/717q-ypkg). The differences:

| | Paper | Here |
|---|---|---|
| Network input | device frequency offsets | input state vectors |
| Action basis | 20 cosines per channel | 8 SVD modes shared by all channels |
| Training | many simulated devices | one device |
| Algorithms | SAC, TD3, DDPG, PPO | PPO |

## Results

Five shot-noise seeds each, rank 8. "Pulses" counts distinct pulses played on the hardware.

| | SVD-ILC | RL |
|---|---|---|
| Final fidelity, median | 0.9982 | 0.9687 |
| Final fidelity, range | 0.9981–0.9983 | 0.6754–0.9713 |
| Pulses to reach 0.90 | 2 | 456 (4 of 5 seeds) |
| Pulses to reach 0.965 | 2 | 736 (4 of 5 seeds) |
| Shots to reach 0.965 | 96 thousand | 11.8 million (4 of 5 seeds) |
| Pulses to reach 0.99 | 2 | never |
| Simulation time per run | 163 s | 80 s |

RL costs are medians over the seeds that got there. Simulation time does not measure learning efficiency: the ILC spends its time on model fits and planning, and the RL code uses a faster batched simulator. On a real device, pulses and shots are the cost that matters.

### Where the RL error comes from

| Modes | ILC | RL | Best possible with the fixed modes |
|---|---|---|---|
| 4 | 0.9958 | 0.9493 | 0.9566 |
| 8 | 0.9982 | 0.9676 | 0.9714 |
| 16 | 0.9996 | 0.9663 | 0.9714 |
| 32 | 0.9689 | 0.9885 | 0.9921 |

This table is one seed per entry. The last column comes from a search with exact hardware gradients (`subspace_ceiling`). It is a local search, so the true limit could be slightly higher.

- **The fixed modes are the main limit.** RL lands within 0.01 of the best its modes allow at every rank. The modes come from the wrong (offline) model, where `I2` barely affects the gate, so they contain almost no `I2` correction. The ILC recomputes its modes on the fitted model and does correct `I2`.
- **Shot noise is not the limit.** With an exact reward, RL at rank 8 reaches 0.9693, about the same.
- **RL can get stuck.** Seed 4 settled at 0.68. A gradient search started from the nominal pulse stops at a similar fidelity, which suggests a local optimum.
- **More modes help RL and hurt the ILC at rank 32.** This is one seed, so treat it as a lead, not a finding.

### State-conditioned RL

Here the network sees one input state and picks a pulse for it. It trains on random states and is scored by mean survival on 64 held-out states.

| Pulse | Mean survival |
|---|---|
| Nominal | 0.178 |
| State-conditioned RL | 0.958 |
| Gate-task RL | 0.956 |
| SVD-ILC | 0.989 |

Choosing a pulse per state gained almost nothing. The pulses picked for the four basis states all score about 0.97 as gates, so the network learned nearly the same correction for every input. That makes sense: crosstalk is a property of the device, not of the input state.

### An error the ILC isn't told about

The hardware gets a second error on top of the 0.55 pH crosstalk. The ILC still fits only the two crosstalk parameters, and all settings are unchanged. Entries are the final fidelity, median of 3 seeds with the range in brackets.

| Hidden error | SVD-ILC | RL | MAP-fit ILC (1 seed) |
|---|---|---|---|
| `J` −20% | **0.941** (0.940–0.941) | 0.874 (0.872–0.876) | |
| `J` −10% | **0.980** (0.979–0.980) | 0.930 (0.923–0.932) | |
| `J` +10% | **0.992** (0.992–0.993) | 0.983 (0.806–0.987) | |
| `J` +20% | 0.960 (0.960–0.962) | **0.995** (0.764–0.998) | |
| Qubit 1 offset −0.01 Φ₀ | 0.814 (0.813–0.853) | **0.977** (0.734–0.981) | |
| Qubit 1 offset +0.01 Φ₀ | 0.905 (0.648–0.917) | 0.943 (0.941–0.944) | **0.986** |
| Qubit 2 offset −0.02 Φ₀ | 0.444 (0.443–0.445) | **0.978** (0.977–0.978) | |
| Qubit 2 offset +0.02 Φ₀ | 0.397 (0.395–0.402) | 0.929 (0.920–0.929) | **0.967** |

- **Wrong `J`:** the ILC still finds the right crosstalk (about 0.55), so it only loses what the wrong `J` costs.
- **Flux offset:** the ILC explains the offset as crosstalk and fits wrong values, such as 1.58 and −0.58. It then plans on a wrong model, and more iterations do not reliably help.
- **The ILC can tell that something is wrong.** In these runs its misfit (chi2 per measurement, about 1 for a correct model) ended between 7 and 147.
- **RL can still get stuck.** One seed in three did so in three of the eight cases. RL also still needs thousands of pulses; the ILC variants use 6.
- **The MAP-fit ILC beat RL in both cases tried.** It fits 11 parameters with priors. It did not recover the true offsets (for qubit 2 it fitted 0.008 instead of 0.02), so a good pulse here does not mean a correct model.

## Limits of the comparison

- **The main comparison tells the ILC what is wrong.** It fits exactly the two parameters that differ. The hidden-error section removes that advantage.
- **The hidden-error runs are few.** They use 3 seeds, and only 1 for the MAP fit, which was tried on two of the eight errors.
- **The measurements differ.** The ILC uses Pauli expectations at several times; RL uses survival probabilities at the final time. Shot counts are comparable, but the data are not identical.
- **RL was tuned lightly.** Batch size and learning rate came from a sweep of five settings, with one or two seeds each, judged by the true fidelity. A learning rate of 3e-3 was unstable. Other algorithms such as SAC might need fewer pulses, but with the same modes they face the same limit.
- **Everything is simulated**, without decoherence or drift.

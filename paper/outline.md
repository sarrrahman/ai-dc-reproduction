# Reproducing "Coordinated Cooling and Compute Management for AI Datacenters"

## Sections
1. Abstract
2. Introduction and reproduction scope
3. Background and related work
4. Experimental setup and deviations
5. System models and hierarchical control
6. Results by comparability tier
7. Reproducibility findings
8. Extensions (kept separate from the reproduction)
9. Limitations and conclusion

## Scope (draft)
This work reproduces Abera and Chen on a single RTX 5060 Ti 16 GB desktop (Ryzen 7 7700) and a laptop.
Tier A: direct comparison with printed values (class mix, LSTM, DistilBERT). Tier B: relative changes in
simulation (thermal model, MPC vs PID, TP MILP, dispatch, sensitivity). Tier C: trends on local hardware
(power and temperature refits, DVFS). Tier D: not comparable (multi-GPU TP, 70B, physical cooling).
TP=1 is a measurement anchor only; the TP MILP chooses among TP2, TP4 and TP8.

## Dataset and class mix (draft)
We use the Azure LLM inference trace 2024: Code (10-16 May) and Conversation (12-18 May). We align their
five-day overlap (12-16 May; 240 30-min bins with no gaps) and take a 0.5% random sample of it (170,359
requests). Requests are labelled Short, Medium or Long with the Table VIII thresholds, taking the higher
class when context and generated lengths disagree. On a stratified 80/10/10 split (136,286 / 17,034 /
17,039) the test mix is 6.82 / 34.43 / 58.75%, against 3.6 / 39.2 / 57.2% in the paper (largest gap 4.77
points). A 4,096-token limit would remove 12.74% of requests on context length, or 13.35% on context plus
output; all of these are Long. A context-length threshold rule reaches 99.17% test accuracy, above the
91% the paper reports for DistilBERT; our class mix differs, and our DistilBERT is not yet trained.

## Notation
| Symbol | Meaning | Unit |
|---|---|---|
| theta_c, theta_s, theta_h | cold-zone, exhaust, hot-zone temperature | C |
| theta_ret, theta_RCU | return and supply air temperature | C |
| theta_GPU | GPU temperature | C |
| Phi_RCU | supply airflow | m3/s |
| P_GPU, f, u | GPU power, clock, utilisation | W, MHz, 0-1 |
| a0..a3 | power model coefficients (Eq. 10) | W, W/MHz |
| beta0, beta1, gamma | temperature model coefficients (Eq. 11) | 1/s, C/(W s), C/s |
| alpha0..alpha2 | COP coefficients (Eq. 6) | - |
| delta0..delta2 | fan power coefficients (Eq. 8) | W units |
| L_t = [n_t, g_t] | context and generated tokens per interval | tokens |
| Y_m,w | number of TPm pools in window w | count |
| C_m,w | capacity of a TPm pool per window | tokens |
| T_S, N_p | control sampling time, MPC horizon | s, steps |

## Core references (check each before citing)
- Abera and Chen, Coordinated cooling and compute management for AI datacenters, arXiv:2601.08113v2.
- Stojkovic et al., DynamoLLM, HPCA 2025.
- Stojkovic et al., TAPAS, ASPLOS 2025.
- Kwon et al., PagedAttention, SOSP 2023.
- Sanh et al., DistilBERT, arXiv:1910.01108, 2019.
- Liu et al., J. Build. Eng. 58, 105013, 2022 (rack thermal model).
- Guerreiro et al., IEEE TPDS 30(11), 2019 (GPU power model).
- Microsoft Azure, Azure LLM inference dataset 2024.

## Deviations
- 1x RTX 5060 Ti instead of 8x V100 / A100; TP2/4/8 simulated.
- Planned serving model: Qwen2.5-7B FP8 instead of Llama-2-7B.
- Static baseline: trace scaled to a 14-server peak (Fig. 3b); cooling setpoints are placeholders.
- Table IX gives T_S = 30 s; the text says cooling updates every 60 s.

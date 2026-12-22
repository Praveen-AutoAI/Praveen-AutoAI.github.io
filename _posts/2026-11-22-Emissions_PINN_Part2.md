---
layout: post
title: "Engineering Application of PINN - Three-way Catalyst(TWC) Modelling for Accelerated Product Development _ Test_Part-2"
description: "Automotive Emission modelling using PINN"
date: 2026-08-04
image: /assets/images/Emissions/Catalyst.jpg
categories: ["PINN for Catalyst Characterization"]
tags: [Machine Learning, Engineering, Scientific Machine Learning, PINN, SciML, Physics, Deep Learning, AI]
math: true
---

<style>
  .post-title,
  header h1,
  article h1:first-of-type {
    font-size: 1.75rem !important;
    color: #1a56db !important;
  }
  .callout-blue {
    background-color: #eff6ff;
    border-left: 4px solid #1a56db;
    padding: 12px 16px;
    margin: 16px 0;
    border-radius: 6px;
    color: #1e3a8a;
  }
</style>

---

### Check out the Part-1 for detail Background and  Context of the problem

### Background & Objective

**Three-way catalysts (TWCs)** are essential in gasoline aftertreatment systems for simultaneously converting carbon monoxide (CO), unburned hydrocarbons (HC), and nitrogen oxides ($\mathrm{NO}_x$) into less harmful emissions. Because TWC performance is governed by the coupled effects of exhaust gas transport, heat transfer, oxygen storage/release, and surface reaction kinetics, dynamic models must accurately capture conversion efficiency across transient events like cold starts, load steps, and rich-lean transitions.

<img src="/assets/images/Emissions/Catalyst.jpg" alt="Automotive Catalytic Converter" width="550" style="display: block; margin: 16px auto;">

In automotive OEM workflows, TWC models are critical for ECU control strategy development, model-based calibration, on-board diagnostics (OBD), and virtual vehicle simulations. However, traditional 1D distributed-parameter and reaction-kinetics models typically require **6–8 weeks** of specialized engineering effort to calibrate.

> **Objective:** Develop a **Physics-Informed Neural Network (PINN)** TWC model that combines domain physics with experimental data to capture transient catalyst dynamics—accelerating upstream aftertreatment development and reducing physical testing effort while maintaining engineering-grade accuracy.

<div class="callout-blue">
  <strong>Objective:</strong> Develop a <strong>Physics-Informed Neural Network (PINN)</strong> TWC model that combines domain physics with experimental data to capture transient catalyst dynamics—accelerating upstream aftertreatment development and reducing physical testing effort while maintaining engineering-grade accuracy.
</div>

### System Physics and Contraints

### Physics & Constraints for PINN-Based TWC Modeling

To prevent a neural network from making physically impossible predictions during cold starts or aggressive transients, we embed simplified **lumped conservation laws** and **physical boundary constraints** directly into the PINN architecture and loss function.

---

#### 1. Governing Catalyst Physics (Reduced-Order Equations)

Rather than solving stiff 1D partial differential equations across dozens of axial cells, a control-oriented PINN captures the dominant physical states using three coupled equations:

##### A. Catalyst Brick Thermal Energy Balance
The conversion efficiency of a TWC is governed primarily by the substrate (brick) temperature ($T_s$). Its transient evolution balances convective heat transfer from the exhaust gas, exothermic heat released by oxidation reactions, and heat loss to the surroundings:

$$
C_{\mathrm{th}} \frac{dT_s}{dt} = \dot{m}_{\mathrm{exh}} c_{p,\mathrm{exh}} (T_{\mathrm{in}} - T_s) + \sum_{r} (-\Delta H_r) R_r - h_{\mathrm{amb}} A_{\mathrm{ext}} (T_s - T_{\mathrm{amb}})
$$

where:
* ($C_{\mathrm{th}}$): Effective thermal capacitance of the catalyst monolith.
* ($\dot{m}_{\mathrm{exh}}, c_{p,\mathrm{exh}}$): Exhaust mass flow rate and specific heat capacity.
* ($T_{\mathrm{in}}, T_s, T_{\mathrm{amb}}$): Catalyst inlet gas, brick, and ambient temperatures.
* ($\Delta H_r, R_r$): Enthalpy of reaction and reaction rate for species ($r$).

##### B. Oxygen Storage Capacity (OSC) Dynamics
Ceria ($\mathrm{CeO}_2$) in the washcoat stores oxygen under lean conditions and releases it under rich conditions to buffer air-fuel ratio ($\lambda$) oscillations. Defining the fractional oxygen storage level as ($\theta_{\mathrm{OSC}} \in [0, 1]$):

$$
\Psi_{\mathrm{OSC}} \frac{d\theta_{\mathrm{OSC}}}{dt} = R_{\mathrm{ox}}(T_s, C_{\mathrm{O}_2})(1 - \theta_{\mathrm{OSC}}) - R_{\mathrm{red}}(T_s, C_{\mathrm{CO}}, C_{\mathrm{HC}})\,\theta_{\mathrm{OSC}}
$$

where:
* ($\Psi_{\mathrm{OSC}}$): Total active oxygen storage capacity of the aged/fresh brick.
* ($R_{\mathrm{ox}}, R_{\mathrm{red}}$): Temperature-dependent oxygen adsorption (lean) and release (rich) rates.

##### C. Species Mass Balance & Light-Off Kinetics
For each regulated pollutant ($i \in \{\mathrm{CO}, \mathrm{HC}, \mathrm{NO}_x\}$), the tailpipe outlet concentration ($C_{i,\mathrm{out}}$) depends on the engine-out feedgas concentration ($C_{i,\mathrm{in}}$), space velocity, brick temperature ($T_s$), and oxygen storage state ($\theta_{\mathrm{OSC}}$):

$$
\tau_{\mathrm{res}} \frac{dC_{i,\mathrm{out}}}{dt} = C_{i,\mathrm{in}} - C_{i,\mathrm{out}} - \tau_{\mathrm{res}} \, k_i(T_s) \, f_i(C_{i,\mathrm{in}}, \theta_{\mathrm{OSC}})
$$

with Arrhenius temperature dependence governing the light-off curve:

$$
k_i(T_s) = A_i \exp\left(-\frac{E_{a,i}}{R \, T_s}\right)
$$

---

#### 2. Physical Constraints Embedded in the PINN

These physical laws translate into **hard architectural constraints** (enforced via activation functions) and **soft physics loss terms** ($\mathcal{L}_{\mathrm{physics}}$) during training:

* **Non-Negativity of Concentrations & Rates:**
  * Tailpipe species concentrations and reaction rates cannot be negative:
  $$
  C_{i,\mathrm{out}}(t) \ge 0, \qquad R_r(t) \ge 0
  $$
  * *Implementation:* Apply `Softplus` or `ReLU` output activations on predicted concentrations and learned kinetic parameters ($A_i > 0, E_{a,i} > 0$).

* **Mass Conservation (Conversion Efficiency Bounds):**
  * Without secondary pollutant formation, tailpipe emissions cannot exceed engine-out feedgas levels during normal operation:
  $$
  0 \le C_{i,\mathrm{out}}(t) \le C_{i,\mathrm{in}}(t) \quad \Longleftrightarrow \quad 0 \le \eta_i(t) \le 1
  $$
  * *Implementation:* Parameterize the network to predict conversion efficiency ($\eta_i \in [0, 1]$) using a `Sigmoid` layer, then compute $C_{i,\mathrm{out}} = C_{i,\mathrm{in}}(1 - \eta_i)$.

* **Bounded Oxygen Storage State:**
  * Fractional oxygen coverage must remain strictly between empty ($0$) and saturated ($1$):
  $$
  0 \le \theta_{\mathrm{OSC}}(t) \le 1
  $$
  * *Implementation:* Enforce via `Sigmoid` state projection or penalize violations via $\mathcal{L}_{\mathrm{OSC}} = \max(0, -\theta_{\mathrm{OSC}})^2 + \max(0, \theta_{\mathrm{OSC}} - 1)^2$.

* **Thermodynamic Exothermicity Consistency:**
  * Oxidation of $\mathrm{CO}$ and $\mathrm{HC}$ is exothermic ($\Delta H_r < 0$). Active pollutant conversion must produce a corresponding rise in brick temperature ($T_s$) proportional to the converted mass flow.

* **Cold-Start Initial & Light-Off Boundary Conditions:**
  * At cold-start initialization ($t = 0$), brick temperature equals ambient/soak temperature ($T_s(0) = T_{\mathrm{soak}}$) and catalytic conversion efficiency approaches zero ($\eta_i(T_{\mathrm{amb}}) \approx 0$).
  * Above light-off temperature ($T_s > T_{50}$), conversion efficiency increases monotonically with brick temperature under stoichiometric conditions ($\frac{\partial \eta_i}{\partial T_s} \ge 0$).

---

#### 3. Composite PINN Training Loss

The total loss function balances experimental chassis-dyno measurements against the ODE residuals and constraint penalties:

$$
\mathcal{L}_{\mathrm{total}} = w_{\mathrm{data}} \mathcal{L}_{\mathrm{data}} + w_{\mathrm{thermal}} \mathcal{L}_{\mathrm{ODE},T} + w_{\mathrm{OSC}} \mathcal{L}_{\mathrm{ODE},\theta} + w_{\mathrm{phys}} \mathcal{L}_{\mathrm{constraints}}
$$

<div class="callout-blue">
  <strong>Why This Works Better Than Pure ML:</strong> Even if a test cycle lacks data in a specific cold-start or high-load region, the thermal ODE residual ($\mathcal{L}_{\mathrm{ODE},T}$) and conversion bounds ($0 \le \eta_i \le 1$) prevent the network from predicting negative tailpipe emissions or instantaneous light-off before the brick warms up.
</div>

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

<div class="callout-blue">
  <strong>Objective:</strong> Develop a <strong>Physics-Informed Neural Network (PINN)</strong> TWC model that combines domain physics with experimental data to capture transient catalyst dynamics—accelerating upstream aftertreatment development and reducing physical testing effort while maintaining engineering-grade accuracy.
</div>

### Input and Target Features

The signals available and relevant for downstream pollutant prediction are grouped by their modeling role below:

| Role | Feature Category | Specific Signals |
| :--- | :--- | :--- |
| **Input Features** | Operating & Flow Conditions | • Vehicle speed<br>• Exhaust flow rate<br>• Upstream gas temperature |
| **Input Features** | Upstream Exhaust Composition Flow Rate | • Hydrocarbons ($\mathrm{HC}$)<br>• Carbon monoxide ($\mathrm{CO}$)<br>• Nitrogen oxides ($\mathrm{NO}_x$)<br>• Oxygen ($\mathrm{O}_2$)<br>• Carbon dioxide ($\mathrm{CO}_2$) |
| **Target Features** | Downstream Pollutant Composition Flow Rate | • Hydrocarbons ($\mathrm{HC}$)<br>• Carbon monoxide ($\mathrm{CO}$)<br>• Nitrogen oxides ($\mathrm{NO}_x$) |
| **Additional Modelling Inputs** | Internal & Outlet Thermal States | • Mid-catalyst temperature<br>• Downstream gas temperature |


### Governing Physics & Mathematical Constraints In Catalyst System

To ensure the neural network respects physical laws across cold starts and aggressive drive-cycle transients, governing mechanism and physical mechanism is formulated as an explicit mathematical constraint in the PINN architecture and loss function. 

---

#### 1. Reaction Kinetics (Arrhenius Law)

How fast pollutants react inside a catalytic converter depends exponentially on the catalyst substrate temperature. Rather than letting the neural network fit arbitrary temperature curves, reaction rate constants are governed by the Arrhenius equation—capturing the sharp nonlinear shift from a cold, inactive catalyst to a hot, fully active one:

$$
k = A \exp\left(-\frac{E_{a}}{R T_{s}}\right)
$$

* **Cold substrate (low temperature):** The exponential term stays near zero, keeping reaction rates negligible.
* **Hot substrate (high temperature):** Reaction rates accelerate rapidly as thermal energy overcomes the activation energy barrier.
* **Mathematical Constraint:** Both the pre-exponential factor and activation energy are constrained to be strictly positive so that reaction rates never become negative and always increase smoothly with temperature:

$$
A > 0, \qquad E_{a} > 0
$$

---

#### 2. Light-Off Temperature Threshold

A three-way catalyst shows virtually no chemical activity below its light-off temperature (typically around **550 K**). Once the catalyst brick warms past this threshold, pollutant conversion efficiency rises sharply and steadily until reaching mass-transfer limits:

$$
\eta_{i}(T_{s}) \approx 0 \quad \text{for } T_{s} < 550\ \mathrm{K}, \qquad \frac{\partial \eta_{i}}{\partial T_{s}} \ge 0
$$

* **Below light-off (< 550 K):** Exhaust pollutants pass through the catalyst largely unconverted during engine cold start.
* **Above light-off (> 550 K):** Conversion efficiency climbs monotonically as substrate temperature rises.
* **Mathematical Constraint:** Penalizing conversion below 550 K and enforcing a non-negative temperature slope via automatic differentiation prevents the PINN from predicting premature pollutant conversion during cold starts.

---

#### 3. Species Mass Balance & Conversion Bounds

Mass conservation dictates that downstream tailpipe pollutant flow rates for CO, HC, and NOx cannot be negative and cannot exceed the incoming engine-out feedgas flow rates under normal catalytic operation:

$$
0 \le \dot{m}_{i,\mathrm{out}}(t) \le \dot{m}_{i,\mathrm{in}}(t) \quad \Longleftrightarrow \quad 0 \le \eta_{i}(t) \le 1
$$

* **Mathematical Constraint:** Bounding the predicted conversion efficiency between 0 and 1 via a sigmoid output layer guarantees physically valid, non-negative tailpipe emissions at every time step:

$$
0 \le \eta_{i} \le 1, \qquad \dot{m}_{i,\mathrm{out}} = \dot{m}_{i,\mathrm{in}}(1 - \eta_{i})
$$

---

#### 4. Carbon Balance ($\mathrm{CO}_{2}$ Conservation)

Because upstream hydrocarbons ($\mathrm{HC}$) and carbon monoxide ($\mathrm{CO}$) are oxidized directly into carbon dioxide ($\mathrm{CO}_{2}$), total molar carbon flow across the catalyst monolith must remain conserved between inlet and outlet:

$$
\dot{n}_{\mathrm{CO,in}} + \alpha \dot{n}_{\mathrm{HC,in}} + \dot{n}_{\mathrm{CO_2,in}} = \dot{n}_{\mathrm{CO,out}} + \alpha \dot{n}_{\mathrm{HC,out}} + \dot{n}_{\mathrm{CO_2,out}}
$$

* **Mathematical Constraint:** Linking molar flow rates through the effective fuel carbon number ties CO and HC oxidation directly to stoichiometric O₂ consumption and downstream CO₂ generation:

---

#### 5. Oxygen Stoichiometry & Redox Selectivity

How a catalyst converts pollutants depends on whether the incoming exhaust gas is **oxygen-rich (lean)** or **fuel-rich (rich)**. We track this by comparing the total oxidizing species (O₂ and NOx) against the total reducing species (CO and HC) entering the catalyst:

$$
\Delta \dot{n}_{\mathrm{O_2,net}} = \dot{n}_{\mathrm{O_2,in}} + \frac{1}{2}\dot{n}_{\mathrm{NO_x,in}} - \left(\frac{1}{2}\dot{n}_{\mathrm{CO,in}} + \beta \dot{n}_{\mathrm{HC,in}}\right)
$$

* **Lean conditions (excess O₂):** Oxidation dominates—CO and HC are converted efficiently, while NOx reduction drops because excess oxygen blocks active sites.
* **Rich conditions (O₂ deficit):** NOx is reduced using CO and HC, while any remaining unoxidized CO and HC break through to the tailpipe.
* **Mathematical Constraint:** Conditioning the predicted conversion efficiencies on this net oxygen balance ensures the PINN captures realistic rich-to-lean pollutant breakthroughs during air-fuel ratio transitions.


---

#### 6. Oxygen Storage Capacity (OSC) Dynamics

Ceria (**CeO₂**) inside the catalyst washcoat acts like an internal oxygen sponge—soaking up excess oxygen during lean driving and releasing it to oxidize **CO** and **HC** during rich acceleration spikes. We track this hidden buffer using a fractional oxygen storage level bounded between empty (**0**) and completely full (**1**):

$$
0 \le \theta_{\mathrm{OSC}}(t) \le 1, \qquad \Psi_{\mathrm{OSC}} \frac{d\theta_{\mathrm{OSC}}}{dt} = R_{\mathrm{ox}}(1 - \theta_{\mathrm{OSC}}) - R_{\mathrm{red}}\theta_{\mathrm{OSC}}
$$

* **Lean phases (oxygen adsorption):** When excess oxygen is present, the buffer fills up toward 1, dampening downstream NOx spikes.
* **Rich phases (oxygen release):** When oxygen drops, stored oxygen is released to continue oxidizing CO and HC until the buffer empties toward 0.
* **Mathematical Constraint:** Keeping the storage state strictly between 0 and 1 and tying its rate of change to lean/rich stoichiometry gives the PINN physical memory—allowing it to predict delayed CO or NOx breakthroughs once the oxygen buffer saturates or depletes.

---

#### 7. Space Velocity & Residence-Time Effect

When the engine runs at higher loads or speeds, the total exhaust flow rate increases and gas rushes through the catalyst channels much faster. Because the exhaust spends less time inside the monolith (shorter residence time), pollutants have less opportunity to diffuse onto the washcoat surface and react:

$$
\frac{\partial \eta_{i}}{\partial \dot{m}_{\mathrm{exh}}} \le 0
$$

* **Low exhaust flow (idle / light cruise):** Longer residence time gives catalytic reactions more time to complete, yielding higher conversion efficiency.
* **High exhaust flow (hard acceleration / highway load):** Shorter residence time limits mass transfer to active sites, causing conversion efficiency to dip.
* **Mathematical Constraint:** Penalizing positive gradients with respect to exhaust flow rate via automatic differentiation ensures that high-flow transients produce realistic conversion drop-offs rather than unphysical efficiency gains.

---

#### 8. Catalyst Brick Energy Balance & Cold-Start Initialization

Because internal substrate temperature drives light-off, we track how the catalyst brick heats up and cools down over time using an energy balance equation. The brick temperature changes based on three competing thermal effects: heat transferred from hot incoming exhaust gas, exothermic heat generated when **CO** and **HC** oxidize, and external heat lost to surrounding air scaled by vehicle speed:

$$
C_{\mathrm{th}} \frac{dT_{s}}{dt} = \dot{m}_{\mathrm{exh}} c_{p,\mathrm{exh}} (T_{\mathrm{gas,in}} - T_{s}) + \sum_{r} (-\Delta H_{r}) R_{r} - h_{\mathrm{amb}}(v_{\mathrm{veh}}) A_{\mathrm{ext}} (T_{s} - T_{\mathrm{amb}})
$$

* **Exhaust gas heating:** Hot engine-out gas transfers thermal energy into the colder monolith during warm-up.
* **Exothermic reaction heat:** Active oxidation of CO and HC releases additional heat inside the washcoat, accelerating light-off.
* **Vehicle-speed ambient cooling:** Higher vehicle speeds increase underbody airflow, carrying more heat away from the catalyst shell.
* **Mathematical Constraint:** Anchoring the thermal equation at the cold-start soak temperature and penalizing the energy-balance residual across time steps lets the PINN infer the internal brick temperature accurately without needing a direct mid-catalyst thermocouple input:

$$
T_{s}(0) = T_{\mathrm{soak}}
$$


### Practical Implementation: What I Actually Used in My PINN Model

While the full list of physical constraints above is comprehensive, implementing every equation at once can be complex and difficult to tune in practice. I always recommend starting with the **core governing physics** and adding constraints incrementally.

For my implementation, I focused on four foundational elements:

* **Learnable Arrhenius Reaction Kinetics:** Embedded the Arrhenius rate law for each catalytic reaction while making the pre-exponential factor and activation energy trainable network parameters.
* **Species Mass Balance:** Enforced conservation of mass across the catalyst so that inlet and outlet species remain physically balanced.
* **Catalyst Light-Off Behavior:** Incorporated the light-off temperature threshold to capture the sharp cold-start transition from inactive to active catalysis.
* **Thermal Dynamics via Mid-Catalyst Temperature:** Leveraged measured mid-catalyst brick temperature data so the network directly learned the thermal response of the substrate.

> **Results & Engineering Value:** With just these four core components, the PINN achieved **87% prediction accuracy**—a strong benchmark for transient automotive emission modeling. Beyond accuracy, the predictions remained physically consistent and directly **interpretable**, allowing me to validate the learned pre-exponential factors and activation energies against reference kinetic data.


<p style="color:blue;">
<strong>Key Takeaway:</strong> With just these four core components, the PINN achieved <strong>87% prediction accuracy</strong>—a strong benchmark for transient automotive emission modeling. Beyond accuracy, the predictions remained physically consistent and directly <strong>interpretable</strong>, allowing me to validate the learned pre-exponential factors and activation energies against reference kinetic data.
</p>



---
layout: post
title: "Engineering Application of PINN - Three-Way Catalyst (TWC) Modelling for Accelerated Product Development & Test: Part-2"
description: "Automotive Emission Modelling Using PINN"
date: 2026-08-04
image: /assets/images/Emissions/Emis_PINN_01.png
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

> **Note:** Check out Part-1 for the detailed background and context of the problem.

> **Note:** Check out [Part-1: Engineering Application of PINN – Three-Way Catalyst (TWC) Modelling for Accelerated Product Development](https://praveen-autoai.github.io/pinn%20for%20catalyst%20characterization/2026/08/04/Emissions_PINN_Part1.html) for the detailed background and context of the problem.

---

## 1. Background & Objective

**Three-way catalysts (TWCs)** are essential in gasoline aftertreatment systems for simultaneously converting carbon monoxide (**CO**), unburned hydrocarbons (**HC**), and nitrogen oxides (**NOx**) into less harmful emissions. Because TWC performance is governed by the coupled effects of exhaust gas transport, heat transfer, oxygen storage/release, and surface reaction kinetics, dynamic models must accurately capture conversion efficiency across transient events like cold starts, load steps, and rich-lean transitions.

<div style="text-align: center;">
  <img src="/assets/images/Emissions/Catalyst.jpg" alt="Automotive Catalytic Converter" width="550" style="display: block; margin: 16px auto;">
</div>

In automotive OEM workflows, TWC models are critical for ECU control strategy development, model-based calibration, on-board diagnostics (OBD), and virtual vehicle simulations. However, traditional 1D distributed-parameter and reaction-kinetics models typically require **6–8 weeks** of specialized engineering effort to calibrate.

<div class="callout-blue">
  <strong>Objective:</strong> Develop a <strong>Physics-Informed Neural Network (PINN)</strong> TWC model that combines domain physics with experimental data to capture transient catalyst dynamics—accelerating upstream aftertreatment development and reducing physical testing effort while maintaining engineering-grade accuracy.
</div>

---

## 2. Input and Target Features

The signals available and relevant for downstream pollutant prediction are grouped by their modeling role below:

| Role | Feature Category | Specific Signals |
| :--- | :--- | :--- |
| **Input Features** | Operating & Flow Conditions | • Vehicle speed<br>• Exhaust flow rate<br>• Upstream gas temperature |
| **Input Features** | Upstream Exhaust Composition Flow Rate | • Hydrocarbons (HC)<br>• Carbon monoxide (CO)<br>• Nitrogen oxides (NOx)<br>• Oxygen (O₂)<br>• Carbon dioxide (CO₂) |
| **Target Features** | Downstream Pollutant Composition Flow Rate | • Hydrocarbons (HC)<br>• Carbon monoxide (CO)<br>• Nitrogen oxides (NOx) |
| **Additional Modelling Inputs** | Internal & Outlet Thermal States | • Mid-catalyst temperature<br>• Downstream gas temperature |

<div style="text-align: center;">
  <img src="/assets/images/Emissions/Emis_PINN_01.png" alt="Data-Driven Neural Network Method" width="600" style="display: block; margin: 16px auto;">
</div>

---

## 3. Governing Physics & Mathematical Constraints in the Catalyst System

To ensure the neural network respects physical laws across cold starts and aggressive drive-cycle transients, each governing mechanism is formulated as an explicit mathematical constraint in the PINN architecture and loss function.

### 1. Reaction Kinetics (Arrhenius Law)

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

### 2. Light-Off Temperature Threshold

A three-way catalyst shows virtually no chemical activity below its light-off temperature (typically around **550 K**, where conversion efficiency reaches **50%**). Once the catalyst brick warms past this threshold, pollutant conversion efficiency rises sharply and steadily until reaching mass-transfer limits:

$$
\eta_{i}(T_{s}) \approx 0 \quad \text{for } T_{s} < 550\ \mathrm{K}, \qquad \frac{\partial \eta_{i}}{\partial T_{s}} \ge 0
$$

* **Below light-off (< 550 K):** Exhaust pollutants pass through the catalyst largely unconverted during engine cold start.
* **Above light-off (> 550 K):** Conversion efficiency climbs monotonically as substrate temperature rises.
* **Mathematical Constraint:** Penalizing conversion below 550 K and enforcing a non-negative temperature slope via automatic differentiation prevents the PINN from predicting premature pollutant conversion during cold starts.

### 3. Species Mass Balance & Conversion Bounds

Mass conservation dictates that downstream tailpipe pollutant flow rates for **CO**, **HC**, and **NOx** cannot be negative and cannot exceed the incoming engine-out feedgas flow rates under normal catalytic operation:

$$
0 \le \dot{m}_{i,\mathrm{out}}(t) \le \dot{m}_{i,\mathrm{in}}(t) \quad \Longleftrightarrow \quad 0 \le \eta_{i}(t) \le 1
$$

* **Mathematical Constraint:** Bounding the predicted conversion efficiency between 0 and 1 via a sigmoid output layer guarantees physically valid, non-negative tailpipe emissions at every time step:

$$
0 \le \eta_{i} \le 1, \qquad \dot{m}_{i,\mathrm{out}} = \dot{m}_{i,\mathrm{in}}(1 - \eta_{i})
$$

### 4. Carbon Balance (CO₂ Conservation)

Because upstream hydrocarbons (**HC**) and carbon monoxide (**CO**) are oxidized directly into carbon dioxide (**CO₂**), total molar carbon flow across the catalyst monolith must remain conserved between inlet and outlet:

$$
\dot{n}_{\mathrm{CO,in}} + \alpha \dot{n}_{\mathrm{HC,in}} + \dot{n}_{\mathrm{CO_2,in}} = \dot{n}_{\mathrm{CO,out}} + \alpha \dot{n}_{\mathrm{HC,out}} + \dot{n}_{\mathrm{CO_2,out}}
$$

* **Mathematical Constraint:** Linking molar flow rates through the effective fuel carbon number ties **CO** and **HC** oxidation directly to stoichiometric **O₂** consumption and downstream **CO₂** generation.

### 5. Oxygen Stoichiometry & Redox Selectivity

How a catalyst converts pollutants depends on whether the incoming exhaust gas is **oxygen-rich (lean)** or **fuel-rich (rich)**. We track this by comparing the total oxidizing species (**O₂** and **NOx**) against the total reducing species (**CO** and **HC**) entering the catalyst:

$$
\Delta \dot{n}_{\mathrm{O_2,net}} = \dot{n}_{\mathrm{O_2,in}} + \frac{1}{2}\dot{n}_{\mathrm{NO_x,in}} - \left(\frac{1}{2}\dot{n}_{\mathrm{CO,in}} + \beta \dot{n}_{\mathrm{HC,in}}\right)
$$

* **Lean conditions (excess O₂):** Oxidation dominates—**CO** and **HC** are converted efficiently, while **NOx** reduction drops because excess oxygen blocks active sites.
* **Rich conditions (O₂ deficit):** **NOx** is reduced using **CO** and **HC**, while any remaining unoxidized **CO** and **HC** break through to the tailpipe.
* **Mathematical Constraint:** Conditioning the predicted conversion efficiencies on this net oxygen balance ensures the PINN captures realistic rich-to-lean pollutant breakthroughs during air-fuel ratio transitions.

### 6. Oxygen Storage Capacity (OSC) Dynamics

Ceria (**CeO₂**) inside the catalyst washcoat acts like an internal oxygen sponge—soaking up excess oxygen during lean driving and releasing it to oxidize **CO** and **HC** during rich acceleration spikes. We track this hidden buffer using a fractional oxygen storage level bounded between empty (**0**) and completely full (**1**):

$$
0 \le \theta_{\mathrm{OSC}}(t) \le 1, \qquad \Psi_{\mathrm{OSC}} \frac{d\theta_{\mathrm{OSC}}}{dt} = R_{\mathrm{ox}}(1 - \theta_{\mathrm{OSC}}) - R_{\mathrm{red}}\theta_{\mathrm{OSC}}
$$

* **Lean phases (oxygen adsorption):** When excess oxygen is present, the buffer fills up toward 1, dampening downstream **NOx** spikes.
* **Rich phases (oxygen release):** When oxygen drops, stored oxygen is released to continue oxidizing **CO** and **HC** until the buffer empties toward 0.
* **Mathematical Constraint:** Keeping the storage state strictly between 0 and 1 and tying its rate of change to lean/rich stoichiometry gives the PINN physical memory—allowing it to predict delayed **CO** or **NOx** breakthroughs once the oxygen buffer saturates or depletes.

### 7. Space Velocity & Residence-Time Effect

When the engine runs at higher loads or speeds, the total exhaust flow rate increases and gas rushes through the catalyst channels much faster. Because the exhaust spends less time inside the monolith (shorter residence time), pollutants have less opportunity to diffuse onto the washcoat surface and react:

$$
\frac{\partial \eta_{i}}{\partial \dot{m}_{\mathrm{exh}}} \le 0
$$

* **Low exhaust flow (idle / light cruise):** Longer residence time gives catalytic reactions more time to complete, yielding higher conversion efficiency.
* **High exhaust flow (hard acceleration / highway load):** Shorter residence time limits mass transfer to active sites, causing conversion efficiency to dip.
* **Mathematical Constraint:** Penalizing positive gradients with respect to exhaust flow rate via automatic differentiation ensures that high-flow transients produce realistic conversion drop-offs rather than unphysical efficiency gains.

### 8. Catalyst Brick Energy Balance & Cold-Start Initialization

Because internal substrate temperature drives light-off, we track how the catalyst brick heats up and cools down over time using an energy balance equation. The brick temperature changes based on three competing thermal effects: heat transferred from hot incoming exhaust gas, exothermic heat generated when **CO** and **HC** oxidize, and external heat lost to surrounding air scaled by vehicle speed:

$$
C_{\mathrm{th}} \frac{dT_{s}}{dt} = \dot{m}_{\mathrm{exh}} c_{p,\mathrm{exh}} (T_{\mathrm{gas,in}} - T_{s}) + \sum_{r} (-\Delta H_{r}) R_{r} - h_{\mathrm{amb}}(v_{\mathrm{veh}}) A_{\mathrm{ext}} (T_{s} - T_{\mathrm{amb}})
$$

* **Exhaust gas heating:** Hot engine-out gas transfers thermal energy into the colder monolith during warm-up.
* **Exothermic reaction heat:** Active oxidation of **CO** and **HC** releases additional heat inside the washcoat, accelerating light-off.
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

<div class="callout-blue">
  <strong>Key Takeaway:</strong> With just these four core components, the PINN achieved <strong>87% prediction accuracy</strong>—a strong benchmark for transient automotive emission modeling. Beyond accuracy, the predictions remained physically consistent and directly <strong>interpretable</strong>, allowing me to validate the learned pre-exponential factors and activation energies against reference kinetic data.
</div>

---

## 4. Formulating the PINN and Loss Function Design

Catalytic converter reaction networks are complex; for simplicity, let us consider a single key reaction—**hydrocarbon (HC) oxidation**—to illustrate the core idea of the chemical-kinetics PINN and formulate its loss function.

### 1. Chemical Reaction & Stoichiometry

Using propylene (**C₃H₆**) as the standard representative hydrocarbon species in gasoline exhaust, the complete oxidation reaction is:

$$
\mathrm{C_3H_6} + 4.5\,\mathrm{O_2} \longrightarrow 3\,\mathrm{CO_2} + 3\,\mathrm{H_2O}
$$

This balanced reaction sets fixed molar ratios across the catalyst:
* **1 mole** of HC consumed requires **4.5 moles** of O₂.
* **1 mole** of HC oxidized produces **3.0 moles** of CO₂ and **3.0 moles** of H₂O.

### 2. Governing Equations for HC Oxidation

#### A. Arrhenius Reaction Rate & Light-Off Gate
How fast HC oxidizes depends exponentially on the mid-catalyst brick temperature and the available reactant concentrations. In catalyst engineering, the **light-off temperature** is defined as the temperature at which conversion efficiency reaches **50%** (typically around **550 K**). To capture this transition smoothly, we combine the Arrhenius rate constant with a sigmoid light-off gate centered at 550 K:

$$
k_{\mathrm{HC}}(T_{s}) = A_{\mathrm{HC}} \exp\left(-\frac{E_{a,\mathrm{HC}}}{R \, T_{s}}\right)
$$

$$
f_{\mathrm{lightoff}}(T_{s}) = \frac{1}{1 + \exp\left(-\alpha (T_{s} - 550)\right)}
$$

$$
R_{\mathrm{HC}} = k_{\mathrm{HC}}(T_{s}) \, [\mathrm{HC}] \, [\mathrm{O_2}] \, f_{\mathrm{lightoff}}(T_{s})
$$

* **Trainable Physics Parameters:** The pre-exponential factor and activation energy are declared as learnable parameters inside the PINN, allowing the model to discover true reaction kinetics directly from test data.
* **Cold-Start & Light-Off Behavior:** When brick temperature is well below the 550 K light-off point during cold start, the gate stays near zero—suppressing premature HC conversion. At 550 K, the gate reaches **0.5 (50% conversion)**, and above 550 K it approaches **1.0** for full catalytic activity.

#### B. Species Molar & Mass Balance
Tracking molar flow rates entering and leaving the catalyst control volume gives the downstream species balance:

$$
\dot{n}_{\mathrm{HC,out}} = \dot{n}_{\mathrm{HC,in}} - R_{\mathrm{HC}}
$$

$$
\dot{n}_{\mathrm{O_2,out}} = \dot{n}_{\mathrm{O_2,in}} - 4.5\,R_{\mathrm{HC}}
$$

$$
\dot{n}_{\mathrm{CO_2,out}} = \dot{n}_{\mathrm{CO_2,in}} + 3.0\,R_{\mathrm{HC}}
$$

Each molar flow rate is converted back to mass flow rate by multiplying by the species molecular weight.

#### C. Exothermic Brick Energy Balance
Because HC oxidation releases substantial heat, the catalyst brick temperature evolves according to incoming exhaust gas heating, exothermic reaction heat release, and external cooling scaled by vehicle speed:

$$
C_{\mathrm{th}} \frac{dT_{s}}{dt} = \dot{m}_{\mathrm{exh}} c_{p,\mathrm{exh}} (T_{\mathrm{gas,in}} - T_{s}) + (-\Delta H_{\mathrm{HC}} \, R_{\mathrm{HC}}) - h_{\mathrm{amb}}(v_{\mathrm{veh}}) A_{\mathrm{ext}} (T_{s} - T_{\mathrm{amb}})
$$

### 3. Implementing Physics Constraints in the Network

Rather than relying purely on penalty terms, we enforce physical boundaries using **hard architectural constraints**:

* **Strictly Positive Kinetic Parameters (Hard Constraint):** Parameterize the learnable pre-exponential factor and activation energy through a `Softplus` function so neither parameter can ever turn negative during gradient updates:

$$
A_{\mathrm{HC}} > 0, \qquad E_{a,\mathrm{HC}} > 0
$$

* **Reactant-Limited Mass Conservation (Hard Constraint):** The reaction cannot consume more HC or O₂ than what enters the catalyst. By predicting a normalized conversion fraction between 0 and 1 via a `Sigmoid` layer, downstream flow rates are guaranteed to remain non-negative at every time step:

$$
R_{\mathrm{HC}} = \eta_{\mathrm{HC}} \cdot \min\left(\dot{n}_{\mathrm{HC,in}}, \, \frac{\dot{n}_{\mathrm{O_2,in}}}{4.5}\right), \qquad 0 \le \eta_{\mathrm{HC}} \le 1
$$

### 4. Formulating the Composite PINN Loss Function

The PINN is trained end to end by minimizing a weighted sum of experimental measurement errors and physics residuals over a sequence of time steps:

$$
\mathcal{L}_{\mathrm{total}} = w_{\mathrm{data}}\mathcal{L}_{\mathrm{data}} + w_{\mathrm{kin}}\mathcal{L}_{\mathrm{kinetics}} + w_{\mathrm{mass}}\mathcal{L}_{\mathrm{mass}} + w_{\mathrm{energy}}\mathcal{L}_{\mathrm{energy}}
$$

Each component plays a specific physical role:

* **1. Experimental Data Loss:** Fits predicted downstream HC mass flow rate and mid-catalyst brick temperature against chassis-dyno test measurements:

$$
\mathcal{L}_{\mathrm{data}} = \frac{1}{N}\sum_{k=1}^{N}\left(\dot{m}_{\mathrm{HC,out}}^{\mathrm{pred}} - \dot{m}_{\mathrm{HC,out}}^{\mathrm{meas}}\right)^2 + \frac{1}{N}\sum_{k=1}^{N}\left(T_{s}^{\mathrm{pred}} - T_{s}^{\mathrm{meas}}\right)^2
$$

* **2. Kinetics Residual Loss:** Ensures the predicted reaction rate aligns with the learnable Arrhenius law and light-off threshold:

$$
\mathcal{L}_{\mathrm{kinetics}} = \frac{1}{N}\sum_{k=1}^{N}\left(R_{\mathrm{HC}}^{\mathrm{pred}} - k_{\mathrm{HC}}(T_{s}) \, [\mathrm{HC}] \, [\mathrm{O_2}] \, f_{\mathrm{lightoff}}(T_{s})\right)^2
$$

* **3. Stoichiometric Carbon Balance Loss:** Enforces conservation between consumed HC and downstream CO₂ generation:

$$
\mathcal{L}_{\mathrm{mass}} = \frac{1}{N}\sum_{k=1}^{N}\left(\dot{n}_{\mathrm{CO_2,out}}^{\mathrm{pred}} - \left(\dot{n}_{\mathrm{CO_2,in}} + 3.0\,R_{\mathrm{HC}}^{\mathrm{pred}}\right)\right)^2
$$

* **4. Brick Energy Balance Loss:** Penalizes deviations from thermal energy conservation using automatic differentiation for the temperature derivative:

$$
\mathcal{L}_{\mathrm{energy}} = \frac{1}{N}\sum_{k=1}^{N}\left(C_{\mathrm{th}}\frac{dT_{s}}{dt} - \left[\dot{m}_{\mathrm{exh}} c_{p,\mathrm{exh}} (T_{\mathrm{gas,in}} - T_{s}) + (-\Delta H_{\mathrm{HC}} \, R_{\mathrm{HC}}) - h_{\mathrm{amb}}(v_{\mathrm{veh}}) A_{\mathrm{ext}} (T_{s} - T_{\mathrm{amb}})\right]\right)^2
$$

<div style="text-align: center;">
  <img src="/assets/images/Emissions/Emis_PINN_02.png" alt="Catalytic Reaction-Based PINN Formulation" width="800" style="display: block; margin: 16px auto;">
</div>

---

## 5. Why Is This PINN Approach So Powerful?

Combining governing physics with deep learning gives this TWC model distinct engineering advantages over both traditional 1D multi-physics solvers and purely data-driven black-box models:

### 1. True Physical Interpretability (No Longer a Black Box)
* **Auditable Kinetic Parameters:** Instead of burying behavior inside opaque weights, the network explicitly learns physical parameters—such as the pre-exponential factor and activation energy—that engineers can directly inspect and validate against chemical kinetics reference data.
* **Transparent Failure Diagnosis:** Because internal states like brick thermal dynamics and light-off progression are explicitly represented, engineers can trace *why* a tailpipe emission spike happened (e.g., incomplete warm-up vs. high space velocity).

### 2. Safe Extrapolation & Out-of-Distribution (OOD) Guardrails
* **Bounded Predictions:** Hard mass-balance and non-negativity constraints prevent unphysical outputs—such as negative tailpipe emissions or conversion efficiencies exceeding 100%—even during aggressive, unseen driving maneuvers.
* **Physics-Guided Generalization:** When operating outside the exact training drive cycle (e.g., extreme cold starts or high-load highway tip-ins), the Arrhenius rate law and energy balance act as physical guardrails that keep predictions realistic.

### 3. Small-Data Efficiency & Cold-Start Accuracy
* **Learning from Sparse Light-Off Windows:** In standard chassis-dyno cycles, the cold-start transition below **550 K** lasts only a brief window. Embedding the light-off threshold and thermal energy balance allows the model to capture sharp warm-up dynamics without needing massive test datasets across every ambient soak temperature.
* **Noise Regularization:** Governing differential equations prevent the network from overfitting gas-analyzer measurement noise and transport delays.

### 4. Massive Reduction in Calibration Effort
* **Automated Parameter Discovery:** Traditional 1D distributed catalyst models require **6–8 weeks** of manual tuning across 25–40+ kinetic parameters. The PINN discovers these parameters automatically through end-to-end gradient descent.
* **Fast Cross-Carline & Aging Adaptation:** When evaluating a serial-life catalyst on a new engine platform or adapting to an aged catalyst, the physical structure allows rapid fine-tuning with minimal new dynamometer data.

### 5. Real-Time Speed for Virtual Vehicle & HiL Simulation
* **Orders of Magnitude Faster than 1D CFD/Kinetics:** Stiff 1D multi-physics models require small solver time steps that slow down full-vehicle simulations. Once trained, the PINN executes in milliseconds—making it ideal for **ECU control calibration**, **OBD virtual sensing**, and **Hardware-in-the-Loop (HiL)** testing.

| Dimension | Traditional 1D Model | Pure Black-Box ML | TWC PINN Approach |
| :--- | :--- | :--- | :--- |
| **Calibration Time** | 6–8 weeks (manual) | Fast (automated) | Fast (automated) |
| **Data Requirement** | Moderate (for tuning) | Very high | Low to moderate |
| **OOD Extrapolation** | High | Poor / unpredictable | High (physics-bounded) |
| **Interpretability** | High (white-box) | Low (black-box) | High (learnable kinetics) |
| **Simulation Speed** | Slow (stiff ODE/PDEs) | Very fast | Very fast (real-time ready) |

---

## 6. Conclusion: From Calibration Bottlenecks to Physics-Guided Accuracy

Building a Physics-Informed Neural Network for a Three-Way Catalyst was far from straightforward. In the early stages, the biggest challenge was **deciding how much physics to embed**—trying to enforce every coupled reaction, oxygen storage state, and thermal equation at once quickly turned loss balancing and gradient stability into a major hurdle. Capturing the sharp **cold-start light-off transition around 550 K** while handling transient drive-cycle delays and measurement noise required careful iteration on both the network structure and loss weights.

However, stepping back and focusing on the core physical drivers—**Arrhenius kinetics with learnable parameters, species mass balance, light-off behavior, and brick thermal dynamics**—changed everything. Watching the model converge to **87% prediction accuracy** across transient emission cycles, while recovering **pre-exponential factors and activation energies that matched physical reference values**, was one of the most rewarding moments of the project.

<div class="callout-blue">
  <strong>Final Thought:</strong> What makes this journey exciting is not just replacing a 6–8 week manual calibration workflow with a fast surrogate model—it is seeing a neural network respect conservation laws, generalize across transients, and reveal the underlying chemistry in an interpretable way.
</div>

---

## References

* J. Pateras, C. Zhang, S. Majumdar, A. Pal, and P. Ghosh, [Physics-informed machine learning for automatic model reduction in chemical reaction networks](https://www.nature.com/articles/s41598-025-92680-8), *Scientific Reports*, vol. 15, art. no. 7980, Mar. 2025. DOI: [10.1038/s41598-025-92680-8](https://doi.org)

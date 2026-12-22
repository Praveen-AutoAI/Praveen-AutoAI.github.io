---
layout: post
title: "Engineering Application of PINN - Three-Way Catalyst (TWC) Modelling for Accelerated Product Development"
description: "Automotive Emission Modelling Using Physics-Informed Neural Networks (PINNs)"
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
    margin: 18px 0;
    border-radius: 6px;
    color: #1e3a8a;
  }
</style>

## 1. Background

* **Three-Way Catalysts (TWCs)** are a critical component of gasoline engine exhaust aftertreatment systems, enabling the simultaneous conversion of harmful carbon monoxide (CO), unburned hydrocarbons (HC), and nitrogen oxides ($\mathrm{NO}_x$) into less harmful emissions.
* **Coupled Multi-Physics Behavior:** The behavior of a TWC is governed by the coupled effects of exhaust gas transport, heat transfer, oxygen storage and release, and catalytic surface reactions occurring within the catalyst substrate.
* **Transient Dynamic Requirements:** A dynamic catalyst model must capture the interaction between engine-out emissions, catalyst temperature, and oxygen storage state, enabling accurate conversion efficiency predictions under transient operating conditions such as cold starts, load changes, and rich-lean transitions.
* **Automotive OEM Applications:** TWC models are used for ECU control strategy development, model-based calibration, on-board diagnostics (OBD), and virtual vehicle simulations—helping improve calibration efficiency, reduce physical testing effort, and support the design of emission-compliant powertrain systems.

### Automotive Catalytic Converter

<div style="text-align: center;">
  <img src="/assets/images/Emissions/Catalyst.jpg" alt="Automotive Catalytic Converter" width="800">
</div>

---

## 2. Objective

* **High Calibration Effort in Conventional Models:** Conventional TWC modeling relies on detailed reaction kinetics and distributed-parameter formulations, requiring significant calibration effort and domain expertise. Even with commercial simulation tools, calibration typically requires **6–8 weeks** of dedicated engineering work.
* **Accelerating Upstream Development:** A faster, sufficiently accurate TWC modeling approach can accelerate early-stage powertrain and aftertreatment development by enabling rapid assessment of emission performance, reducing dependency on extensive test campaigns, and supporting key design decisions early in the program.
* **Proposed PINN Approach:** The objective of this work is to develop a **Physics-Informed Neural Network (PINN)** TWC model that combines domain physics with experimental data to capture catalyst dynamics efficiently—supporting digital vehicle emission simulations while maintaining engineering-grade accuracy.

---

## 3. Need for Some Chemistry

For a general chemical reaction:

$$
A + B \longrightarrow C
$$

the reaction rate can be expressed as:

$$
R = k \, [A]^m [B]^n
$$

where the rate constant ($k$) follows the Arrhenius equation:

$$
k = A \exp\left(-\frac{E_a}{RT}\right)
$$

To model each reaction, three key kinetic parameters must be identified:

* **Pre-exponential Factor ($A$):** Determines the overall magnitude of the reaction rate.
* **Activation Energy ($E_a$):** Defines the temperature sensitivity of the reaction.
* **Reaction Orders ($m, n$):** Describe the influence of reactant concentrations on the reaction rate.

<div class="callout-blue">
  <strong>Remember This:</strong> For catalyst reaction networks, each reaction introduces multiple kinetic parameters that must be calibrated from experimental data. As the number of reactions increases, the parameter space grows rapidly—turning calibration into a high-dimensional optimization problem requiring significant computational effort and domain expertise.
</div>

### Catalytic Converter Reactions

<div style="text-align: center;">
  <img src="/assets/images/Emissions/Reactions.png" alt="Catalytic Converter Reactions" width="800">
</div>

This diagram shows a simplified reaction set. To achieve sufficient accuracy and degrees of freedom against test data, engineering practice uses a more comprehensive mechanism (**16 reactions** in this work).

While reaction orders are known, the **pre-exponential factor and activation energy must be calibrated for each reaction**—summing to **25+ parameters** just to achieve a target error within **$\pm 20\%$**. Emission system modeling is inherently challenging, and maintaining $\pm 20\%$ accuracy across varying inlet conditions is a strong engineering benchmark.

---

## 4. Traditional TWC Modeling Approach

The conventional approach to TWC modeling uses a **physics-driven 1D distributed-parameter framework** coupled with **reaction kinetics**. The catalyst monolith is represented as a one-dimensional domain along the exhaust flow direction, assuming radial variations in temperature and species concentration across the cross-section are negligible.

The model predicts catalyst behavior by solving:

* **Mass conservation** to track exhaust gas flow through the catalyst.
* **Species conservation** to track the conversion of pollutants ($\mathrm{CO}$, $\mathrm{HC}$, and $\mathrm{NO}_x$).
* **Energy conservation** to capture catalyst temperature dynamics and light-off behavior.
* **Reaction kinetics** to model oxidation, reduction, and oxygen storage reactions using Arrhenius-rate expressions.
* **Oxygen Storage Capacity (OSC) dynamics** to capture the storage and release of oxygen during rich-lean air-fuel ratio transitions.

To represent spatial variation along the catalyst length, the monolith is discretized into multiple axial cells, and reaction rates are solved within each cell to track species concentrations, substrate temperature, and oxygen storage state.

### Complexity of Traditional 1D Multi-Physics Modelling

<div style="text-align: center;">
  <img src="/assets/images/Emissions/Catalyst_Modelling.jpg" alt="Traditional 1D Multi-Physics Catalyst Modelling" width="800">
</div>

### Why Is It Challenging?

While 1D multi-physics models provide a detailed and physically meaningful representation of catalyst behavior, they present several practical bottlenecks:

* **High Parameter Dimensionality:** Large reaction mechanisms introduce **40+ kinetic parameters** that must be calibrated.
* **Heavy Test & Calibration Effort:** Calibration requires extensive experimental datasets and weeks of engineering effort.
* **Computational Cost:** Simulation runtime grows rapidly with axial discretization and kinetic stiffness.
* **Aging & Operating Sensitivity:** Model accuracy is sensitive to catalyst aging and shifts in operating conditions.
* **Specialist Expertise Required:** Achieving a robust, generalizable parameter set requires deep domain expertise.

As a result, although traditional 1D reaction-kinetics models remain the industry standard for high-fidelity simulation, their calibration effort and runtime have motivated reduced-order, data-driven, and **Physics-Informed Neural Network (PINN)** alternatives.

<div class="callout-blue">
  <strong>Remember This:</strong> A three-way catalyst model captures the coupled phenomena of exhaust gas flow, heat transfer, oxygen storage and release, and catalytic reaction kinetics within the substrate—making it a multi-dimensional calibration challenge across chemical kinetics, thermal dynamics, and gas exchange.
</div>

---

## 5. Industrial Use Cases

Once calibrated and characterized, a virtual TWC model unlocks a wide range of engineering applications:

* **System-Level Aftertreatment Integration** across multiple engine platforms.
* **Catalyst Sizing & PGM Loading Optimization** for cost reduction during upstream development.
* **Virtual Calibration & Testing** to optimize ECU aftertreatment control strategies.
* **Thermal Management Optimization** to achieve faster catalyst light-off.
* **Hybrid Powertrain Emission Analysis** under frequent engine start-stop cycles.
* **Virtual Sensor Development** to support On-Board Diagnostics (OBD).

<div class="callout-blue">
  <strong>Classic Use Case:</strong> During upstream studies, engineers frequently evaluate a serial-life catalyst (already developed and in production for an existing engine) for a cross-carline application on a new engine or vehicle. This creates a high-value opportunity for a Data Scientist to leverage existing dynamometer emissions data to predict emission performance on the new powertrain before hardware is built.
</div>

### Meeting Project Development Needs

<div style="text-align: center;">
  <img src="/assets/images/Emissions/Catalyst_Development.png" alt="Catalyst Development Workflow" width="800">
</div>

---

## 6. Data-Driven Method: A Solution with Limitations

Characterizing catalyst behavior requires upstream and downstream pollutant measurements across transient drive cycles. For developed vehicles, this data is readily available from dedicated emissions optimization runs, drive-cycle tests, and chassis dynamometer homologation tests.

### Features Required for Catalyst Modelling

<div style="text-align: center;">
  <img src="/assets/images/Emissions/Catalyst_Data_Required.png" alt="Features Required for Catalyst Modelling" width="800">
</div>

### Key Challenges in Purely Data-Driven Catalyst Modeling

* **Demands High-Quality Training Data:** The predictive quality of a pure ML model is strictly bounded by the coverage and quality of the dynamometer test data.
* **Poor Extrapolation & Out-of-Distribution (OOD) Failures:** When operating outside the training distribution—such as extreme ambient temperatures or rare transient maneuvers—predictions degrade sharply.
* **Time-Series Modeling Complexity:** Catalyst dynamics require sequence-aware architectures (such as RNNs or LSTMs) rather than static regressors (GPR, SVM, XGBoost). Capturing sharp transient dynamics without overfitting measurement noise requires careful tuning of sequence lengths, architectures, and regularization.

<div class="callout-blue">
  <strong>My Experience with ML Modeling for Emissions:</strong> These three data and sequence-modeling hurdles are manageable in practice by combining:
  <ul>
    <li><strong>Dynamic Test Data:</strong> Using highly transient test cycles that expose the model to extreme and diverse operating behavior.</li>
    <li><strong>Modern Time-Series Architectures:</strong> Applying sequence models (such as LSTMs or Transformers) alongside emerging time-series foundation models (see <a href="https://arxiv.org/abs/2504.04011">Kottapalli et al., 2025</a>).</li>
  </ul>
</div>

* **Cold-Start Behavior Characterization:** The real challenge lies in modeling light-off, where TWC conversion efficiency evolves nonlinearly with substrate brick temperature.
* **Lack of Physical Credibility & Interpretability:** Pure black-box neural networks lack intrinsic awareness of conservation laws and reaction kinetics—meaning they can output physically impossible concentrations out-of-bounds without offering physical interpretability.

*(This is where embedding domain physics via a **PINN** bridges the gap—covered in the next part of this series.)*

---

## References

* S. R. K. Kottapalli, K. Hubli, S. Chandrashekhara, G. Jain, S. Hubli, G. Botla, and R. Doddaiah, [Foundation Models for Time Series: A Survey](https://arxiv.org/abs/2504.04011), *arXiv:2504.04011 [cs.LG]*, Apr. 2025.

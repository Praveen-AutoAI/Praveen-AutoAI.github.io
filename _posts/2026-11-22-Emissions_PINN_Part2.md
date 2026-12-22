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



### System Physics and Contraints

  <strong>Why This Works Better Than Pure ML:</strong> Even if a test cycle lacks data in a specific cold-start or high-load region, the thermal ODE residual ($\mathcal{L}_{\mathrm{ODE},T}$) and conversion bounds ($0 \le \eta_i \le 1$) prevent the network from predicting negative tailpipe emissions or instantaneous light-off before the brick warms up.
</div>

### Governing Physics & Constraints for the TWC PINN Model

To guide the neural network with domain physics and prevent unphysical predictions across cold starts and aggressive transients, the following governing equations and physical constraints are embedded into the PINN formulation:

### Governing Physics & Constraints for the TWC PINN Model

To guide the neural network with domain physics and prevent unphysical predictions across cold starts and aggressive transients, the following governing equations and physical constraints are embedded into the PINN formulation:

| Physics / Constraint | Governing Principle & Mathematical Formulation |
| :--- | :--- |
| **1. Reaction Kinetics (Arrhenius Law)** | Models temperature-dependent catalytic reaction rates via $k = A \exp(-E_{a} / R T_{s})$, capturing the sharp nonlinear transition from inactive to active catalysis. |
| **2. Light-Off Temperature Threshold** | Enforces negligible pollutant conversion below the catalyst light-off threshold ($T_{s} < 550\ \mathrm{K}$), with conversion efficiency rising monotonically as the brick warms up ($\partial \eta_{i} / \partial T_{s} \ge 0$). |
| **3. Species Mass Balance & Bounds** | Tracks conservation across upstream and downstream flow rates while enforcing non-negativity and conversion bounds ($0 \le \dot{m}_{i,\mathrm{out}} \le \dot{m}_{i,\mathrm{in}}$) for $\mathrm{CO}$, $\mathrm{HC}$, and $\mathrm{NO}_{x}$. |
| **4. Carbon Balance ($\mathrm{CO}_{2}$ Conservation)** | Links upstream $\mathrm{HC}$, $\mathrm{CO}$, and $\mathrm{CO}_{2}$ flow rates ($\dot{n}_{\mathrm{CO,in}} + \alpha \dot{n}_{\mathrm{HC,in}} + \dot{n}_{\mathrm{CO_2,in}} = \dot{n}_{\mathrm{CO,out}} + \alpha \dot{n}_{\mathrm{HC,out}} + \dot{n}_{\mathrm{CO_2,out}}$) so oxidized $\mathrm{HC}$ and $\mathrm{CO}$ account for downstream $\mathrm{CO}_{2}$ generation. |
| **5. Oxygen Stoichiometry & Redox Selectivity** | Balances oxidants ($\mathrm{O}_{2}$, $\mathrm{NO}_{x}$) against reductants ($\mathrm{CO}$, $\mathrm{HC}$) to govern rich/lean selectivity—suppressing $\mathrm{NO}_{x}$ reduction under lean excess $\mathrm{O}_{2}$ and driving $\mathrm{CO}$/$\mathrm{HC}$ breakthrough under rich conditions. |
| **6. Oxygen Storage Capacity (OSC) Dynamics** | Tracks the bounded fractional oxygen buffer ($0 \le \theta_{\mathrm{OSC}} \le 1$) in the ceria washcoat, capturing oxygen adsorption during lean phases and release during rich excursions. |
| **7. Space Velocity & Residence-Time Effect** | Accounts for exhaust flow rate ($\dot{m}_{\mathrm{exh}}$) reducing gas residence time inside the monolith, enforcing lower conversion efficiency at higher space velocities ($\partial \eta_{i} / \partial \dot{m}_{\mathrm{exh}} \le 0$). |
| **8. Catalyst Brick Energy Balance** | Estimates latent brick temperature ($T_{s}$) from upstream gas temperature, exothermic oxidation heat release, and vehicle-speed-dependent external convective cooling ($h_{\mathrm{amb}}(v_{\mathrm{veh}})$), anchored at cold-start initial soak conditions ($t = 0$). |
{: .wide-first-col }



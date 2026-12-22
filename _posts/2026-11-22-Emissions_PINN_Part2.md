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
The inputs available and relevant to the downstream pollutant prediction are listed:
Input Features:
a) Vehicle Speed
b) Exhaust flow rate
c) Upstream Exhaust composition flow rate (HC, CO, NOx, O2 , CO2)
d) Gas Temperature 
Target features:
a) Pollutants downstream composition flow rate (HC, CO, NOx)
Additional Inputs for Modelling
a) Mid-Catalyst temperature
b) Downstream gas temperature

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

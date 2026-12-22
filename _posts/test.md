---
layout: post
title: "Engineering Application of PINN - Three-way Catalyst(TWC) Modelling for Accelerated Product Development"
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

## Background

* **Three-way catalysts (TWCs)** are a critical component of gasoline engine exhaust aftertreatment systems, enabling the simultaneous conversion of harmful carbon monoxide (CO), unburned hydrocarbons (HC), and nitrogen oxides (NOx) into less harmful emissions. The behavior of a **TWC is governed by the coupled effects of exhaust gas transport, heat transfer, oxygen storage and release, and catalytic surface reactions** occurring within the catalyst substrate.
* A dynamic catalyst models should be capable of capturing the interaction between engine-out emissions, catalyst temperature, and oxygen storage state, enabling the prediction of conversion efficiency under transient operating conditions such as cold start, load changes, and rich-lean transitions.
* In Automotive OEMs, we **use TWC models for ECU control strategy development, model-based calibration, onboard diagnostics (OBD), and virtual vehicle simulations, helping improve calibration efficiency, reduce development and testing effort**, and support the design of emission-compliant powertrain systems.

## Automotive Catalytic Converter

<div style="text-align: center;">
  <img src="/assets/images/Emissions/Catalyst.jpg" alt="Catalytic Converter" width="800">
</div>

---

## Objective

* Conventional three-way catalyst (TWC) modeling is typically based on **detailed reaction kinetics and distributed parameter formulations, requiring significant calibration effort and domain expertise**. Although commercial tools provide high-fidelity modeling capabilities, the calibration process is often time-intensive, typically requiring **6-8 weeks of dedicated engineering effort**.
* A faster and sufficiently accurate TWC modeling approach can significantly **accelerate early-stage powertrain and aftertreatment development** by enabling rapid assessment of emission system performance, reducing dependency on extensive test campaigns, and supporting key design decisions during upstream development.
* The objective of this work is to **develop a data-driven Physics-Informed Neural Network (PINN) based TWC model that combines physical knowledge with experimental data to capture catalyst dynamics efficiently**. The proposed approach aims to support digital vehicle emission simulations, improve calibration efficiency, and reduce the overall development and testing effort while maintaining the level of accuracy required for engineering applications.

---

## Need for Some Chemistry!!!

For a general chemical reaction,

$$
A + B \rightarrow C
$$

the reaction rate can be expressed as:

$$
R = k \, [A]^m [B]^n
$$

where the rate constant follows the Arrhenius equation:

$$
k = A \exp\left(-\frac{E_a}{RT}\right)
$$

To model the reaction, the key parameters that typically need to be identified are:

* **Pre-exponential Factor ($A$):** Determines the overall magnitude of the reaction rate.
* **Activation Energy ($E_a$):** Defines the temperature sensitivity of the reaction.
* **Reaction Orders ($m$, $n$):** Describe the influence of reactant concentrations on the reaction rate.

<div class="callout-blue">
  <strong>Remember This:</strong> For catalyst reaction networks, each reaction introduces multiple kinetic parameters that must be calibrated from experimental data. As the number of reactions increases, the parameter space grows rapidly, making calibration a high-dimensional optimization problem that requires significant computational effort and domain expertise.
</div>

<div style="text-align: center;">
  <img src="/assets/images/Emissions/Reactions.png" alt="Catalytic Converter_Reactions" width="800">
</div>

By the way, this is a simplified reaction set. For sufficient accuracy in modelling and to have enough degree of freedom to calibrate against the test data, It is a **practice to use a more comprehensive set of reactions(I have used 16 reactions)**.

We know Reaction Orders, but the **Pre-exponential Factor and Activation Energy need be calibrated for each reaction**, summing upto **25+ parameters to calibrate in order to achieve accurate enough model** with target error less than +/-20%. Yeah, Emission system modelling is highly challenging and achieving +/-20% for different inlet conditions is actually amazing.

---

## Traditional TWC Modeling Approach

The conventional approach to Three-Way Catalyst (TWC) modeling is based on a **physics-driven 1D distributed parameter framework** combined with **reaction kinetics**. The catalyst monolith is represented as a one-dimensional domain along the exhaust flow direction, assuming that temperature and species concentration variations across(radial direction) the catalyst cross-section are negligible.

The model predicts catalyst behavior by solving:

* **Mass conservation** to track exhaust gas flow through the catalyst.
* **Species conservation** to track the conversion of pollutants such as CO, HC, and NOx.
* **Energy conservation** to capture catalyst temperature dynamics and light-off behavior.
* **Reaction kinetics** to model oxidation, reduction, and oxygen storage reactions using Arrhenius-rate expressions.
* **Oxygen Storage Capacity (OSC) dynamics** to capture the storage and release of oxygen during rich-lean air-fuel ratio transitions.

To represent the spatial variation in catalyst performance, the monolith is divided into multiple axial cells, and reaction rates are calculated within each cell. This enables the model to predict the evolution of species concentrations, catalyst temperature, and oxygen storage state along the catalyst length.

### Complexity of the Catalyst: Traditional 1D Multi-Physics Modelling

<div style="text-align: center;">
  <img src="/assets/images/Emissions/Catalyst_Modelling.jpg" alt="Catalytic Converter" width="800">
</div>

### Why is it Challenging?

While this approach provides a detailed and physically meaningful representation of catalyst behavior, it comes with several challenges:

* Large numbers of reactions introduce **many kinetic parameters(40+) that must be calibrated**.
* Calibration requires **extensive experimental data and significant engineering effort**.
* **Computational complexity** increases with model fidelity and catalyst discretization.
* Model accuracy is **sensitive to catalyst aging and operating condition variations**.
* Achieving a robust parameter set often **requires substantial domain expertise**.

As a result, although traditional 1D reaction-kinetics-based models remain the industry standard for high-fidelity catalyst simulation, their calibration effort and computational cost have motivated the development of reduced-order, data-driven, and Physics-Informed Neural Network (PINN) based alternatives.

<div class="callout-blue">
  <strong>Remember This:</strong> A three-way catalyst model typically represents the complex and coupled phenomena of exhaust gas flow, heat transfer, oxygen storage and release, and catalytic reaction kinetics occurring within the catalyst substrate. It is a multi-dimensional calibration challenge across chemical kinetics, thermal and gas-exchange.
</div>

---

## Use Cases

The virtual model once calibrated and characterized, becomes a potential tool due to the wide range of use-cases as mentioned below:

* **System-Level Aftertreatment Integration** with various engines
* **catalyst sizing & PGM Loading optimization for cost** (critical during upstream development)
* **Virtual calibration and testing** to optimize the control strategies
* **Thermal management optimization** to achieve quicker light-off
* **Hybrid Powertrain Emission Analysis**
* **Virtual Sensor Development** to support OBD
* and ...

<div class="callout-blue">
  <strong>Classic Use-Case:</strong> During upstream studies, it is a common practice to check the catalyst for cross-car line application to evaluate the effectiveness of the serial life catalyst (i.e. already developed for some engine/vehicle application and it is in production) for a new engine/vehicle application. This is a challenge and opportunity for a Data Scientist to make use of the existing emissions data and evaluate the emission performance for the new vehicle.
</div>

### Meeting the Project Needs:

<div style="text-align: center;">
  <img src="/assets/images/Emissions/Catalyst_Development.png" alt="Catalytic Converter" width="800">
</div>

---

## Data-driven Method: The Solution with a Shortage

To characterize the catalyst behaviour you need to know the catalyst upstream and downstream pollutant composition for drive cycles. Such kind of data is always available for a developed vehicle, where the experimental data actually comes from dedicated emissions optimization test, drive cycle test and homologation test. Data is collected during emission drive cycle test to measure the tail-pipe emissions in a chassis dynamometer facility.

Typical features required to develop the data-driven catalyst model are shown in the below image.

### Features required for Catalyst Modelling:

<div style="text-align: center;">
  <img src="/assets/images/Emissions/Catalyst_Data_Required.png" alt="Catalytic Converter" width="800">
</div>

---

## Data-driven modeling faces several fundamental engineering and algorithmic challenges, particularly when applied to complex physical systems like catalytic converters

* **Demands High Quality Training Data :** Quality of the data determines the quality of the model
* **Poor Extrapolation & Out-of-Distribution (OOD) Failures :** When operating outside their training distribution—such as under extreme ambient temperatures, rare transient driving maneuvers, the prediction degrades.
* **Model development complexities :** The catalyst modelling demands a model that is capable of working with time-series data. Models like RNN, LSTM are best suitable than models like, GPR, SVM , XGBoost etc. Time-series modelling is challenging because capturing fine transient dynamics without memorizing measurement noise requires careful tuning of sequence lengths, network architectures, and regularization methods.

<div class="callout-blue">
  <strong>My Experience with Machine Learning modelling for Emissions:</strong> I do not consider these as major challenge, since these can be solved with
  <ul>
    <li><strong>#1</strong> Right data from a highly dynamic test cycle that can help the model learn the extreme and diverse behaviour</li>
    <li><strong>#2</strong> Some modelling experience and trying out powerful time-series models (LSTM, Phrophet(by Facebook) , Transformers). Also there are Timeseries foundational models like TimesFM are available. (Reference: <a href="https://arxiv.org">https://arxiv.org</a>)</li>
  </ul>
</div>

* **Real challenge is the cold-start behaviour characterization:** The working of TWC is very interesting because the performance of the catalyst evolves with temperature of the brick. Check the image to understand how the catalyst convertion efficiency increases with brick temperature.
* **Lack of Physics credibility and interpretability:** Pure data-driven lack intrinsic awareness of domain physics. neural networks can output physically impossible predictions when the input data distribution is out-of-bounds. And there is no way to infer and explain the predictions.

<div class="callout-blue">
  <strong>Check out my blog article here:</strong> I do not consider these as major challenge, since these can be solved with
  <ul>
    <li><strong>#1</strong> Right data from a highly dynamic test cycle that can help the model learn the extreme and diverse behaviour</li>
    <li><strong>#2</strong> Some modelling experience and trying out powerful time-series models (LSTM, Phrophet(by Facebook) , Transformers). Also there are Timeseries foundational models like TimesFM are available. (Reference: <a href="https://arxiv.org">https://arxiv.org</a>)</li>
  </ul>
</div>

---
layout: post
title: "Thermal Neural Network - A Handshake between State-Space Thermal Model and Neural Networks: Part-2"
description: "Matching Made in Heaven: Pratical Loss Function Design for Engineering Problems "
date: 2026-10-11
categories: [Machine Learning, Engineering, Scientific Machine Learning, PINN]
tags: [Data Science, Deep Learning, AI,PINN]
math: true
---


### 0. Introduction: Can a Neural Network Learn How Heat Flows?

Consider an electric motor operating under dynamic, varying load conditions. As the motor produces torque, electrical losses generate heat inside its stator windings. From there, heat propagates outward—flowing toward the stator core, into the motor housing, and eventually out to the cooling system.

Monitoring this internal thermal behavior is critical for protecting motor insulation and maximizing performance, yet direct physical sensors inside the windings are often expensive or impractical in production hardware.

> **Our Objective:** Estimate the stator winding temperature accurately using only readily available motor operating signals (such as current, speed, and coolant temperature).

Historically, engineers have approached this problem in one of two ways:

* **Physics-Based Modeling (LPTN):** A conventional Lumped-Parameter Thermal Network captures heat transfer using an equivalent thermal circuit. While physically interpretable, building an accurate LPTN requires detailed geometric knowledge and extensive manual calibration of thermal resistances, capacitances, and heat-generation losses.
* **Data-Driven Modeling (Black-Box ML):** A standard neural network can be trained to map operating signals directly to winding temperatures. While flexible, purely data-driven models ignore conservation of energy, require large datasets, and can struggle to generalize outside their training regimes.

**But what if we could combine the strengths of both approaches?**

Instead of asking a neural network to predict temperature blindly, we can embed neural networks directly inside the governing equations of heat transfer—teaching them to learn the unknown thermal parameters from data while preserving the underlying physical structure.

This hybrid, physics-guided architecture is the core idea behind a **Thermal Neural Network (TNN)**.


### 1. Transformation of Hard-Coded Lumped-Parameter Thermal Network (LPTN) to Self-Learning Thermal Neural Network (TNN)

A **Thermal Neural Network (TNN)** combines the physical interpretability of a Lumped-Parameter Thermal Network (LPTN) with the adaptability of machine learning. It is useful for electric motors, batteries, and power electronics, where temperatures must be predicted rapidly under varying operating conditions.

---

#### 1.1 Starting from an LPTN

An **LPTN** divides a thermal system into nodes representing components such as motor windings, stator iron, rotor, housing, and coolant. Each node has a temperature, thermal capacitance, and heat source. Thermal resistances connect the nodes and govern heat transfer.

For node $i$, the energy balance is:

$$
C_i \frac{dT_i}{dt} = P_i + \sum_j \frac{T_j - T_i}{R_{ij}}
$$

Here:
- $C_i$: Thermal capacitance of node $i$, determining how quickly the node temperature changes.
- $P_i$: Heat generation in node $i$.
- $R_{ij}$: Thermal resistance between nodes $i$ and $j$, controlling heat transfer.

For the complete thermal network:

$$
\mathbf{C}\dot{\mathbf{T}} = \mathbf{P} - \mathbf{G}\mathbf{T} + \mathbf{B}\mathbf{T}_b
$$

where:
- $\mathbf{C}$: Thermal-capacitance matrix.
- $\mathbf{G}$: Thermal-conductance matrix.
- $\mathbf{T}_b$: Boundary temperatures such as coolant temperature.

Rearranging gives the state equation:

$$
\dot{\mathbf{T}} = -\mathbf{C}^{-1}\mathbf{G}\mathbf{T} + \mathbf{C}^{-1}\mathbf{P} + \mathbf{C}^{-1}\mathbf{B}\mathbf{T}_b
$$

---

#### 1.2 Challenges in LPTN Modeling

While the LPTN model is computationally efficient and physically meaningful, it has limitations:

1. **Parameter Dependency**: Thermal resistances, capacitances, and heat generation rates depend on various factors, including:
   - Temperature
   - Speed
   - Coolant flow
   - Material interfaces
   - Operating conditions

2. **Parameter Estimation**: Accurately determining these parameters is challenging and often requires extensive experimental calibration or high-fidelity simulations.

---

By combining the physical foundation of LPTNs with the adaptability of neural networks, **Thermal Neural Networks (TNNs)** address these challenges, enabling more accurate and robust thermal predictions under varying operating conditions.

### 2. Transition to a Thermal Neural Network for Winding-Temperature Estimation

Consider the dominant heat-transfer path in an electric motor:

$$
\boxed{ \text{Winding} \rightarrow \text{Stator} \rightarrow \text{Housing} \rightarrow \text{Coolant} }
$$

### Three Node LPTN Model: Simplified Motor 
<div style="text-align: center;">
  <img src="/assets/images/TNN_/TNN_03.png" alt="PINN Difference" width="800">
</div>

The winding generates heat primarily through copper losses. This heat passes through the stator and housing before being removed by the coolant. Although housing and coolant temperatures are relatively easy to measure, direct winding-temperature measurement is often difficult. A **Thermal Neural Network (TNN)** can estimate the inaccessible winding temperature while preserving the physical energy balance of a Lumped-Parameter Thermal Network.

---

#### 2.1 Thermal State-Space Model

Define the thermal state vector as:

$$
\mathbf{T}_k = 
\begin{bmatrix} 
T_{w,k} \\ 
T_{s,k} \\ 
T_{h,k} 
\end{bmatrix},
$$

- where $ T_w $, $ T_s $, and $ T_h $ represent the **winding**, **stator**, and **housing** temperatures, respectively. The coolant temperature $ T_c $ is treated as a measured boundary condition

---

#### 2.2 Continuous Thermal Model

The continuous thermal model is given by:

$$
\boxed{ \mathbf{C}_{\theta}\dot{\mathbf{T}} = \mathbf{P} - \mathbf{G}_{\theta}\mathbf{T} + \mathbf{B}_{\theta}T_c }
$$

where:

- The **thermal-capacitance matrix** is:

$$
\mathbf{C}_{\theta} = 
\begin{bmatrix} 
C_w & 0 & 0 \\ 
0 & C_s & 0 \\ 
0 & 0 & C_h 
\end{bmatrix},
$$

  - with $C_w$, $C_s$, and $C_h$ representing the thermal capacitances of the winding, stator, and housing, respectively.

- The **thermal-conductance matrix** is:

$$
\mathbf{G}_{\theta} = 
\begin{bmatrix} 
g_{ws} & -g_{ws} & 0 \\ 
-g_{ws} & g_{ws} + g_{sh} & -g_{sh} \\ 
0 & -g_{sh} & g_{sh} + g_{hc} 
\end{bmatrix},
$$

  - where:
    - $g_{ws}$: Conductance between winding and stator.
    - $g_{sh}$: Conductance between stator and housing.
    - $g_{hc}$: Conductance between housing and coolant.

- The **coolant boundary-input matrix** is:

$$
\mathbf{B}_{\theta} = 
\begin{bmatrix} 
0 \\ 
0 \\ 
g_{hc} 
\end{bmatrix},
$$

  - where $g_{hc}$ represents the conductance between the housing and the coolant.

- The **heat-generation vector** is:

$$
\mathbf{P}_k = 
\begin{bmatrix} 
P_{w,k} \\ 
P_{s,k} \\ 
P_{h,k} 
\end{bmatrix},
$$

  - where:
    - $P_{w,k}$: Winding copper loss.
    - $P_{s,k}$: Stator iron loss.
    - $P_{h,k}$: Housing heat generation (if any).

---

#### 2.3 Discretized Thermal Model

Using forward-Euler discretization, the temperature update equation becomes:

$$
\mathbf{T}_{k+1} = \mathbf{T}_k + \Delta t\, \mathbf{C}_{\theta,k}^{-1} \left( \mathbf{P}_k - \mathbf{G}_{\theta,k}\mathbf{T}_k + \mathbf{B}_{\theta,k} T_{c,k} \right)
$$

Here:
- $\Delta t$: Time step for discretization.
- $\mathbf{C}_{\theta,k}^{-1}$: Inverse of the thermal-capacitance matrix at time step $k$.
- $\mathbf{P}_k$: Heat-generation vector at time step $k$.
- $\mathbf{G}_{\theta,k}$: Thermal-conductance matrix at time step $k$.
- $\mathbf{B}_{\theta,k}$: Coolant boundary-input matrix at time step $k$.
- $T_{c,k}$: Coolant temperature at time step $k$.


This equation is important because it tells us how to calculate the winding temperature at the next time step.

We need only:

* Current winding temperature
* Current stator core temperature
* Heat generation
* Thermal resistance
* Thermal capacitance

Notice that we already have a recurrent model: the temperature predicted at one time step becomes the initial temperature for the next.

This observation provides the foundation for a Thermal Neural Network.

This discretized model forms the foundation for integrating a **Thermal Neural Network (TNN)**, which can estimate inaccessible temperatures (e.g., winding temperature) while preserving the physical energy balance of the Lumped-Parameter Thermal Network.

### 3. Introducing the Neural Network

Now comes the interesting part. Instead of manually determining the thermal parameters, what if a neural network could learn them from measured motor operating data?

We introduce three quantities:
- **Thermal capacitance:** $C_w$
- **Thermal conductance:** $g_{ws}$
- **Heat generation:** $P_w$

The temperature update remains:

$$
T_{w,k+1} = T_{w,k} + \Delta t\,C_w^{-1} \left[ P_{w,k} + g_{ws,k}(T_{s,k} - T_{w,k}) \right]
$$

Instead of using fixed or manually calibrated parameters, we allow a neural network to estimate the unknown quantities.

For example:

$$
g_{ws,k} = f_{\boldsymbol{\theta}_g}(I_k, n_k, T_{w,k}, T_{s,k})
$$

where:
- $I_k$: Motor current
- $n_k$: Motor speed
- $T_{w,k}, T_{s,k}$: Thermal states
- $\boldsymbol{\theta}_g$: Trainable neural network weights

The neural network learns how thermal conductance changes with operating conditions.

Similarly, another neural network can estimate heat generation:

$$
P_{w,k} = f_{\boldsymbol{\theta}_P}(I_k, n_k, T_{w,k})
$$

The resulting model is:

$$
\begin{aligned}
T_{w,k+1} = T_{w,k} + \Delta t\,C_w^{-1} \Big[ &f_{\boldsymbol{\theta}_P}(\cdot) \\
&+ (T_{s,k} - T_{w,k}) f_{\boldsymbol{\theta}_g}(\cdot) \Big]
\end{aligned}
$$


We have now transformed an LPTN into a neural-network-based thermal state estimator.

Importantly, the neural network does not replace the heat balance equation.

It learns the unknown relationships inside that equation.

This distinction is the key idea of a TNN.

### Technical Note:
This is a simplified, physically dimensioned illustration. The referenced publication uses normalized temperatures and learned quantities, including inverse capacitance, conductance, and loss terms. Its architecture does not require each learned quantity to equal a separately measured physical parameter.

#### 3. What Does the Neural Network Actually Learn?

Consider two approaches:

---

### **Approach A: Conventional Neural Network**

A conventional neural network directly predicts the winding temperature:

$$
\hat{T}_{w,k} = f_{\boldsymbol{\theta}}(I_k, n_k, T_{c,k})
$$

Here:
- $\hat{T}_{w,k}$: Predicted winding temperature at time step $k$.
- $I_k$: Motor current at time step $k$.
- $n_k$: Motor speed at time step $k$.
- $T_{c,k}$: Coolant temperature at time step $k$.
- $\boldsymbol{\theta}$: Trainable neural network weights.

In this approach, the network must learn the relationship between operating conditions and temperature directly from data.

However, temperature depends on the motor's **thermal history**. Two identical operating points may produce different winding temperatures depending on whether the motor was previously cold or hot. A simple feedforward network does not explicitly represent this thermal memory.

---

### **Approach B: Thermal Neural Network**

A **Thermal Neural Network (TNN)** takes a different approach. Instead of directly predicting the temperature, the neural network estimates the quantities controlling heat transfer. The thermal equation then updates the temperature:

$$
\hat{T}_{w,k+1} = \hat{T}_{w,k} + \Delta T_{w,k}
$$

Here:
- $\hat{T}_{w,k+1}$: Predicted winding temperature at the next time step.
- $\hat{T}_{w,k}$: Predicted winding temperature at the current time step.
- $\Delta T_{w,k}$: Temperature increment at time step $k$.

The temperature increment $\Delta T_{w,k}$ is calculated using the learned heat generation and thermal conductance.

This approach has an important advantage: **Thermal memory** is explicitly represented by the temperature state itself.

---

#### **Key Features of a TNN**

A TNN combines:
1. The **physical structure** of a thermal model.
2. The **nonlinear learning capability** of neural networks.
3. The **recurrent behavior** of a dynamic state-space model.


#### 3.3 Going Back to the Discretized Thermal Model

Using forward-Euler discretization, the temperature update equation becomes:

$$
\mathbf{T}_{k+1} = \mathbf{T}_k + \Delta t\, \mathbf{C}_{\theta,k}^{-1} \left( \mathbf{P}_k - \mathbf{G}_{\theta,k}\mathbf{T}_k + \mathbf{B}_{\theta,k} T_{c,k} \right)
$$

Here:
- $\Delta t$: Time step for discretization.
- $\mathbf{C}_{\theta,k}^{-1}$: Inverse of the thermal-capacitance matrix at time step $k$.
- $\mathbf{P}_k$: Heat-generation vector at time step $k$.
- $\mathbf{G}_{\theta,k}$: Thermal-conductance matrix at time step $k$.
- $\mathbf{B}_{\theta,k}$: Coolant boundary-input matrix at time step $k$.
- $T_{c,k}$: Coolant temperature at time step $k$.

In a Thermal Neural Network (TNN), the unknown relationships are represented by neural networks.

For example, the heat-generation vector can be learned as:

$$
\mathbf{P}_k = f_{\boldsymbol{\theta}_P}(\mathbf{u}_k, \mathbf{T}_k)
$$

Similarly, the thermal conductances can be learned as:

$$
\mathbf{g}_k = f_{\boldsymbol{\theta}_g}(\mathbf{u}_k, \mathbf{T}_k)
$$

where:

$$
\mathbf{g}_k = \begin{bmatrix} g_{ws,k} \\ g_{sh,k} \\ g_{hc,k} \end{bmatrix}
$$

and $\mathbf{u}_k$ represents the available motor operating signals.

The learned conductances are assembled into matrices:

$$
\mathbf{G}_{\theta,k} \quad \text{and} \quad \mathbf{B}_{\theta,k}
$$

using the same thermal-network structure.

While the underlying mathematical structure is identical to that of the discretized LPTN, the fundamental difference lies in how the thermal parameters are obtained:

- **Conventional LPTN:** Parameters are derived through analytical modeling or manual experimental calibration.
- **Thermal Neural Network (TNN):** Neural networks learn how these parameters vary with operating conditions directly from measured data.

The capacitance matrix may be represented using trainable positive parameters or learned operating-point-dependent quantities.

### 4. Thermal Neural Network Training

Suppose we have experimental motor test data containing:

* **Inputs:**
  * Motor current ($I_k$)
  * Motor speed ($n_k$)
  * Coolant temperature ($T_{c,k}$)
  * Other available operating signals ($\mathbf{u}_k$)
* **Target:**
  * Measured stator winding temperature ($T_{w,k}^{\mathrm{measured}}$)

#### End-to-End Training Workflow

* **Initialize** the thermal states ($k = 0$).
* **Feed** the operating signals and current thermal states into the neural networks.
* **Estimate** the instantaneous thermal conductances ($\mathbf{g}_k$) and heat generation ($\mathbf{P}_k$).
* **Update** the next temperature states using the discretized LPTN equations.
* **Compare** the predicted winding temperature ($T_{w,k}^{\mathrm{pred}}$) against the measured temperature ($T_{w,k}^{\mathrm{measured}}$).
* **Update** the neural network weights via backpropagation through time (BPTT).



#### Loss Function

The training objective is typically formulated as the Mean Squared Error (MSE) over a sequence of $N$ time steps:

$$
\mathcal{L}_{\mathrm{MSE}} = \frac{1}{N} \sum_{k=1}^{N} \left( T_{w,k}^{\mathrm{measured}} - \hat{T}_{w,k} \right)^2
$$

Because the forward-Euler thermal update equations are fully differentiable, gradients flow backward through the physics calculations across multiple time steps. This allows the optimizer to train the entire hybrid dynamic model end to end.

### Training of TNN
<div style="text-align: center;">
  <img src="/assets/images/TNN_/TNN_06.png" alt="PINN Difference" width="800">
</div>

> **Practical Takeaway:** The TNN must be trained on continuous, time-series heating and cooling cycles rather than isolated steady-state operating points. Without transient trajectories, the network may fit steady-state temperatures well while failing to capture dynamic thermal inertia.

### 5. Why Is This Better Than a Conventional Black-Box Neural Network?

| Characteristic | Conventional LPTN | Black-Box Neural Network | Thermal Neural Network (TNN) |
| :--- | :--- | :--- | :--- |
| **Heat balance equations** | Explicit | Not necessarily | Explicit |
| **Thermal conductances** | Manually modeled or identified | Not represented explicitly | Learned conductance relationships |
| **Thermal capacitances** | Manually modeled or identified | Not represented explicitly | Can be learned |
| **Thermal memory** | Explicit states | Depends on architecture | Explicit temperature states |
| **Nonlinear behavior** | Requires parameter models | Learned from data | Learned within thermal equations |
| **Physical interpretability** | High | Generally limited | Higher at the state and equation level |
| **Initial temperature** | Directly initialized | Architecture-dependent | Directly initialized |
| **Training data** | Useful for calibration | Essential | Essential |

> **Key Insight:** The main advantage of a TNN is not simply that it uses a neural network—it is that it uses machine learning *only where needed*, while preserving the governing physics of heat transfer.


### 6. Conclusion: From Physics-Based Modeling to Physics-Guided Learning

The transition from a conventional Lumped-Parameter Thermal Network (LPTN) to a Thermal Neural Network (TNN) follows three clear steps:

* **Start with physical conservation laws:** Begin with a conventional thermal network governed by energy balance equations.
* **Discretize for recursive updates:** Express the governing differential equations in discrete time so temperatures can be updated step by step.
* **Replace manual calibration with learning:** Introduce trainable neural network components instead of manually identifying every thermal conductance, capacitance, and heat-generation relationship.

The result is a hybrid architecture that combines the **physical interpretability** of thermal state-space equations with the **flexibility** of data-driven nonlinear learning. For stator winding temperature estimation, this approach is particularly effective because it captures varying operating conditions and thermal history without requiring a detailed geometric thermal model.

#### Practical Considerations

While effective, reliable deployment still depends on a few key engineering factors:

* **Representative training data:** Datasets must span both heating and cooling transients.
* **Appropriate state selection:** Choosing thermal nodes that adequately represent the dominant heat-transfer paths.
* **Numerical stability:** Selecting suitable discretization time steps and bounded parameterizations.
* **Physical consistency:** Ensuring learned conductances and heat losses remain physically sensible across operating regimes.

> **Core Takeaway:** A conventional neural network learns to *predict temperature*. A Thermal Neural Network learns *how temperature evolves* by embedding neural networks directly inside the equations of heat transfer. That is the fundamental transition from LPTN to TNN.


### References

- W. Kirchgässner, O. Wallscheid, and J. Böcker, *"Thermal Neural Networks: Lumped-Parameter Thermal Modeling With State-Space Machine Learning,"* 2021.
- * T. Moroder, [Thermal Neural Network for Temperature Modeling in E-Motors](https://www.mathworks.com/content/dam/mathworks/mathworks-dot-com/company/events/conferences/matlab-expo-online/2025/ww-expo-2025-schaeffler-temperature-modeling.pdf), Schaeffler / MATLAB EXPO Online, 2025.
- * N. Wiese, K. Etzold, R. Reinhardt, and M. Henke, *"Thermal Neural Networks for High-Resolution Temperature Modeling of Electric Traction Machines With Oil Spray Cooling,"* *IEEE Transactions on Transportation Electrification*, vol. 11, no. 1, pp. 870–879, Feb. 2025. DOI: [10.1109/TTE.2024.3397720](https://ieeexplore.ieee.org/document/10521628/)


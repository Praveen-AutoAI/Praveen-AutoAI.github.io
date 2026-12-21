---
layout: post
title: "Thermal Neural Network - A Handshake between State-Space Thermal Model and Neural Networks: Part-2"
description: "Matching Made in Heaven: Pratical Loss Function Design for Engineering Problems "
date: 2026-10-11
categories: [Machine Learning, Engineering, Scientific Machine Learning, PINN]
tags: [Data Science, Deep Learning, AI,PINN]
math: true
---


## <span style="color:blue;">Thermal Neural Network - A Handshake between State-Space Thermal Model and Neural Networks: Part-1</span>


### Conception of Lumped-Parameter Thermal Network (LPTN) Model 

#### Key Questions Driving the Need for Fast/Efficient/Accurate enough Thermal Modeling

1. How can we estimate critical internal temperatures (e.g., winding, magnet, rotor) that cannot be directly measured during operation?

2. How can we achieve accurate thermal predictions without the computational cost of high-fidelity simulations like CFD or FEA?

3. How can we design real-time thermal management systems for complex systems like EV motors, battery packs, and power electronics?

4. How can we predict transient thermal behavior during overloads or rapid changes in operating conditions?

5. How can we optimize the thermal design of a system without extensive physical prototyping?


## Introduction
A **Lumped-Parameter Thermal Network (LPTN)** is a fast, reduced-order thermal model that simplifies complex physical systems into a small network of discrete regions. Rather than solving full 3D temperature distributions via CFD or FEA, each region is treated as a single node with an average temperature, connected by thermal resistances, capacitances, heat sources, and boundary conditions. 

Because of its low computational cost, LPTN modeling is ideal for real-time thermal estimation and vehicle-level transient simulations in EV traction motors, battery packs, power electronics, inverters, and cooling systems.


### Idea of Discretization to Thermal Networking

<div style="text-align: center;">
  <img src="/assets/images/TNN_/TNN_05.png" alt="PINN Difference" width="800">
  <div style="font-style: italic; font-size: 16px; margin-top: 5px;"> (a) Discretized element and (b) its Thermal network.
  </div>
</div>


## 1. Electrical and Thermal Circuit Analogy

The fundamental principle of an LPTN is that heat flow can be modeled analogously to electrical current flow.

In an electrical circuit, a voltage difference drives current through an electrical resistance:

### <span style="color:blue;">Thermal Neural Network - A Handshake between State-Space Thermal Model and Neural Networks: Part-2</span>

## 1. Transformation of Hard-Coded Lumped-Parameter Thermal Network (LPTN) to Self-Learning Thermal Neural Network (TNN)

A **Thermal Neural Network (TNN)** combines the physical interpretability of a Lumped-Parameter Thermal Network (LPTN) with the adaptability of machine learning. It is useful for electric motors, batteries, and power electronics, where temperatures must be predicted rapidly under varying operating conditions.

---

### 1.1 Starting from an LPTN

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

### 1.2 Challenges in LPTN Modeling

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

## 2. Transition to a Thermal Neural Network for Winding-Temperature Estimation

Consider the dominant heat-transfer path in an electric motor:

$$
\boxed{ \text{Winding} \rightarrow \text{Stator} \rightarrow \text{Housing} \rightarrow \text{Coolant} }
$$

The winding generates heat primarily through copper losses. This heat passes through the stator and housing before being removed by the coolant. Although housing and coolant temperatures are relatively easy to measure, direct winding-temperature measurement is often difficult. A **Thermal Neural Network (TNN)** can estimate the inaccessible winding temperature while preserving the physical energy balance of a Lumped-Parameter Thermal Network.

---

### 2.1 Thermal State-Space Model

Define the thermal state vector as:

$$
\mathbf{T}_k = 
\begin{bmatrix} 
T_{w,k} \\ 
T_{s,k} \\ 
T_{h,k} 
\end{bmatrix},
$$

where \( T_w \), \( T_s \), and \( T_h \) represent the **winding**, **stator**, and **housing** temperatures, respectively. The coolant temperature \( T_c \) is treated as a measured boundary condition.

---

### 2.2 Continuous Thermal Model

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

  with \( C_w \), \( C_s \), and \( C_h \) representing the thermal capacitances of the winding, stator, and housing, respectively.

- The **thermal-conductance matrix** is:

  $$
  \mathbf{G}_{\theta} = 
  \begin{bmatrix} 
  g_{ws} & -g_{ws} & 0 \\ 
  -g_{ws} & g_{ws} + g_{sh} & -g_{sh} \\ 
  0 & -g_{sh} & g_{sh} + g_{hc} 
  \end{bmatrix},
  $$

  where:
  - \( g_{ws} \): Conductance between winding and stator.
  - \( g_{sh} \): Conductance between stator and housing.
  - \( g_{hc} \): Conductance between housing and coolant.

- The **coolant boundary-input matrix** is:

  $$
  \mathbf{B}_{\theta} = 
  \begin{bmatrix} 
  0 \\ 
  0 \\ 
  g_{hc} 
  \end{bmatrix},
  $$

  where \( g_{hc} \) represents the conductance between the housing and the coolant.

- The **heat-generation vector** is:

  $$
  \mathbf{P}_k = 
  \begin{bmatrix} 
  P_{w,k} \\ 
  P_{s,k} \\ 
  P_{h,k} 
  \end{bmatrix},
  $$

  where:
  - \( P_{w,k} \): Winding copper loss.
  - \( P_{s,k} \): Stator iron loss.
  - \( P_{h,k} \): Housing heat generation (if any).

---

### 2.3 Discretized Thermal Model

Using forward-Euler discretization, the temperature update equation becomes:

$$
\boxed{ 
\mathbf{T}_{k+1} = \mathbf{T}_k + \Delta t\,\mathbf{C}_{\theta,k}^{-1} 
\left[ \mathbf{P}_k - \mathbf{G}_{\theta,k}\mathbf{T}_k + \mathbf{B}_{\theta,k}T_{c,k} \right] 
}
$$

Here:
- \( \Delta t \): Time step for discretization.
- \( \mathbf{C}_{\theta,k}^{-1} \): Inverse of the thermal-capacitance matrix at time step \( k \).
- \( \mathbf{P}_k \): Heat-generation vector at time step \( k \).
- \( \mathbf{G}_{\theta,k} \): Thermal-conductance matrix at time step \( k \).
- \( \mathbf{B}_{\theta,k} \): Coolant boundary-input matrix at time step \( k \).
- \( T_{c,k} \): Coolant temperature at time step \( k \).

---

This discretized model forms the foundation for integrating a **Thermal Neural Network (TNN)**, which can estimate inaccessible temperatures (e.g., winding temperature) while preserving the physical energy balance of the Lumped-Parameter Thermal Network.


---
layout: post
title: "Thermal Neural Network - A Handshake between State-Space Thermal Model and Neural Networks: Part-1"
description: "Matching Made in Heaven: Pratical Loss Function Design for Engineering Problems "
date: 2026-09-07
categories: [Machine Learning, Engineering, Scientific Machine Learning, PINN]
tags: [Data Science, Deep Learning, AI,PINN]
math: true
---

# Lumped-Parameter Thermal Network (LPTN) Model

## Introduction
A **Lumped-Parameter Thermal Network (LPTN)** is a fast, reduced-order thermal model that simplifies complex physical systems into a small network of discrete regions. Rather than solving full 3D temperature distributions via CFD or FEA, each region is treated as a single node with an average temperature, connected by thermal resistances, capacitances, heat sources, and boundary conditions. 

Because of its low computational cost, LPTN modeling is ideal for real-time thermal estimation and vehicle-level transient simulations in EV traction motors, battery packs, power electronics, inverters, and cooling systems.

## 1. Electrical and Thermal Circuit Analogy

The fundamental principle of an LPTN is that heat flow can be modeled analogously to electrical current flow.

In an electrical circuit, a voltage difference drives current through an electrical resistance:

$$I = \frac{V_1 - V_2}{R}$$

Similarly, in a thermal network, a temperature difference drives heat flow through a thermal resistance:

$$\dot{Q} = \frac{T_1 - T_2}{R_{\mathrm{th}}}$$

| Electrical Quantity | Thermal Equivalent |
| :--- | :--- |
| Voltage, $V$ | Temperature, $T$ |
| Current, $I$ | Heat-flow rate, $\dot{Q}$ |
| Electrical resistance, $R$ | Thermal resistance, $R_{\mathrm{th}}$ |
| Electrical capacitance, $C$ | Thermal capacitance, $C_{\mathrm{th}}$ |
| Current source | Heat-generation source |
| Ground or reference voltage | Coolant or ambient temperature |


## 2. Fundamental Building Blocks

### Summary of Core Elements

| Element | Physical Meaning | Key Formula | SI Unit | EV Traction Motor Example |
| :--- | :--- | :---: | :---: | :--- |
| **Thermal Node** | Region or component assumed to have a single uniform temperature | $T_i$ | $\mathrm{K}$ or $^\circ\mathrm{C}$ | Stator winding ($T_w$), Stator iron ($T_s$), Rotor ($T_r$), Permanent magnets ($T_{pm}$), Housing ($T_h$), Coolant ($T_c$) |
| **Thermal Resistance** | Opposition to heat flow between two nodes | $R_{\mathrm{th}} = \dfrac{\Delta T}{\dot{Q}}$ | $\mathrm{K/W}$ | Winding-to-stator slot insulation, Housing-to-coolant interface |
| **Thermal Capacitance** | Ability of a component to store thermal energy (thermal inertia) | $C_{\mathrm{th}} = m c_p$ | $\mathrm{J/K}$ | High thermal mass in motor housing (slow response); low thermal mass in winding hotspot (fast response) |

---

### Node Discretization Guidelines

| Condition | Modeling Approach | EV Motor Winding Example |
| :--- | :--- | :--- |
| **Small internal temperature gradient** | Represent the component as a **single lumped node** | Treating the entire stator core as one node ($T_s$) |
| **Large internal temperature gradient** | Subdivide the component into **multiple nodes** to capture local peaks | Splitting the winding into **slot winding**, **end winding**, and **winding hotspot** |

---

### Thermal Resistance Mechanisms

| Mechanism | Formula | Governing Parameters | Key Influencing Factors (EV Motor) |
| :--- | :---: | :--- | :--- |
| **Conduction** | $R_{\mathrm{cond}} = \dfrac{L}{kA}$ | • $L$: Path length $[\mathrm{m}]$<br>• $k$: Thermal conductivity $[\mathrm{W/(m\cdot K)}]$<br>• $A$: Heat-transfer area $[\mathrm{m^2}]$ | • Slot insulation thickness & conductivity<br>• Resin impregnation quality<br>• Contact area & interface resistance |
| **Convection** | $R_{\mathrm{conv}} = \dfrac{1}{hA}$ | • $h$: Convective heat-transfer coefficient $[\mathrm{W/(m^2\cdot K)}]$<br>• $A$: Wetted surface area $[\mathrm{m^2}]$ | • Coolant flow rate & fluid properties<br>• Cooling-channel geometry & flow regime<br>• Wetted area & local $h$ value |

## 3. Dynamic Behavior of a Single Thermal Node

### Governing Energy Balance
For a node with temperature **T**, thermal capacitance **C_th**, thermal resistance **R_th**, heat generation **P**, and ambient temperature **T_amb**, the energy balance is:

$$\dot{Q}_{stored} = \dot{Q}_{gen} - \dot{Q}_{out}$$

The heat stored in the node is:

$$\dot{Q}_{stored} = C_{th}\frac{dT}{dt}$$

The heat rejected to the ambient boundary is:

$$\dot{Q}_{out} = \frac{T - T_{amb}}{R_{th}}$$

Combining these gives the governing differential equation:

$$C_{th}\frac{dT}{dt} = P - \frac{T - T_{amb}}{R_{th}}$$

---

### Steady State & Time Constant

At steady state, temperature stops changing over time (**dT/dt = 0**), which gives the steady-state temperature:

$$T_{ss} = T_{amb} + P R_{th}$$

The thermal time constant of the node is:

$$\tau = R_{th} C_{th}$$

---

### Physical Interpretation

| Thermal Regime | Condition | Physical Meaning |
| :--- | :--- | :--- |
| **Heating** | Heat generation > Heat rejection | Node temperature rises (**dT/dt > 0**) |
| **Cooling** | Heat generation < Heat rejection | Node temperature drops (**dT/dt < 0**) |
| **Steady State** | Heat generation = Heat rejection | Node temperature stabilizes (**dT/dt = 0**) |
| **Time Constant** | Larger **R_th** or **C_th** | Slower heating and cooling response |

## 4. Multi-Node Thermal Network for an Electric Motor

### Why a Single-Node Model Is Not Enough

| Physical Factor | Impact on Motor Thermal Behavior |
| :--- | :--- |
| **Different Losses** | Heat is generated unevenly across components (e.g., copper losses in windings vs. iron losses in the core). |
| **Different Thermal Properties** | Materials vary widely in thermal conductivity and heat capacity (e.g., copper vs. lamination steel vs. insulation). |
| **Different Heat Paths** | Heat flows through distinct routes—across slot insulation, across the air gap, or directly into the cooling jacket. |
| **Different Response Rates** | Low-mass components (like winding hotspots) heat up quickly, while heavy components (like the housing) respond slowly. |

---

### Liquid-Cooled PMSM Thermal Nodes & Loss Inputs

| Thermal Node | Primary Loss Input | Key Thermal Role & Heat Transfer Path |
| :--- | :--- | :--- |
| **Winding Node** | Copper losses | Generates high heat; conducts through slot insulation into the stator iron. |
| **Stator Iron Node** | Stator iron losses | Receives heat from windings and core losses; conducts outward to the motor housing. |
| **Rotor Node** | Rotor losses & mechanical losses | Transfers heat across the air gap to the stator and axially through bearings/shaft. |
| **Permanent-Magnet Node** | Magnet eddy-current losses | Embedded in the rotor; critical to track because high temperatures risk demagnetization. |
| **Housing Node** | Mechanical losses (bearings/seals) | Acts as a large thermal mass; transfers accumulated heat into the cooling jacket. |
| **Coolant Node** | *(None — heat sink)* | Absorbs heat via convection from the housing and carries it out of the motor. |

## Lumped Parameter Thermal Network of PMSM 
<div style="text-align: center;">
  <img src="/assets/images/TNN_/TNN_01.png" alt="PINN Difference" width="800">
</div>

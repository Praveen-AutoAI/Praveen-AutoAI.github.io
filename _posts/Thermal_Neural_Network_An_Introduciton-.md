---
layout: post
title: "Thermal Neural Network - A Handshake between State-Space Thermal Model and Neural Networks "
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

An LPTN consists of three principal elements:
* **Thermal nodes**
* **Thermal resistances**
* **Thermal capacitances**

---

### 2.1 Thermal Nodes

A thermal node represents a physical component or region assumed to have a uniform temperature.

For an EV traction motor, typical thermal nodes may include:
* Stator winding
* Stator iron
* Rotor
* Permanent magnets
* Shaft
* Motor housing
* Coolant

Each node has a representative temperature state, such as:

$$T_w, \quad T_s, \quad T_r, \quad T_{pm}, \quad T_h, \quad T_c$$

The lumped-temperature assumption is valid when the internal temperature variation within a node is sufficiently small or when only its representative average temperature is required.

If a large temperature gradient exists inside a component, that component should be divided into multiple nodes. For example, the winding may be separated into:
* Slot winding
* End winding
* Winding hotspot

This improves the prediction of local temperatures.

---

### 2.2 Thermal Resistance

Thermal resistance represents the opposition to heat transfer between two nodes.

It is defined as:

$$R_{\mathrm{th}} = \frac{\Delta T}{\dot{Q}}$$

Its unit is:

$$\boxed{R_{\mathrm{th}}\;[\mathrm{K/W}]}$$

A high thermal resistance restricts heat flow, while a low thermal resistance allows heat to flow more easily.

#### Conduction Resistance
For one-dimensional conduction through a uniform material:

$$R_{\mathrm{cond}} = \frac{L}{kA}$$

where:
* $L$ = heat-transfer path length $[\mathrm{m}]$
* $k$ = thermal conductivity $[\mathrm{W/(m\cdot K)}]$
* $A$ = heat-transfer area $[\mathrm{m^2}]$

For example, the winding-to-stator thermal resistance depends on:
* Slot insulation thickness
* Insulation thermal conductivity
* Impregnation quality
* Contact area
* Interface resistance

#### Convection Resistance
For convection between a solid surface and a fluid:

$$R_{\mathrm{conv}} = \frac{1}{hA}$$

where:
* $h$ = convective heat-transfer coefficient $[\mathrm{W/(m^2\cdot K)}]$
* $A$ = heat-transfer area $[\mathrm{m^2}]$

In a liquid-cooled traction motor, the housing-to-coolant resistance depends on:
* Coolant flow rate
* Coolant properties
* Cooling-channel geometry
* Wetted surface area
* Flow regime
* Convective heat-transfer coefficient

---

### 2.3 Thermal Capacitance

Thermal capacitance represents the ability of a component to store thermal energy.

It is calculated as:

$$C_{\mathrm{th}} = mc_p$$

where:
* $m$ = component mass $[\mathrm{kg}]$
* $c_p$ = specific heat capacity $[\mathrm{J/(kg\cdot K)}]$

Its unit is:

$$\boxed{C_{\mathrm{th}}\;[\mathrm{J/K}]}$$

A component with a large thermal capacitance requires more energy to produce a given temperature rise. It therefore heats up and cools down more slowly.

For example, a motor housing generally has relatively high thermal mass, whereas a winding hotspot may respond more rapidly to changing losses.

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

---
layout: post
title: "Thermal Neural Network - A Handshake between State-Space Thermal Model and Neural Networks: Part-1"
description: "Matching Made in Heaven: Pratical Loss Function Design for Engineering Problems "
date: 2026-10-09
categories: [Machine Learning, Engineering, Scientific Machine Learning, PINN]
tags: [Data Science, Deep Learning, AI,PINN]
math: true
---

### Conception of Lumped-Parameter Thermal Network (LPTN) Model 

#### Key Questions Driving the Need for Fast/Efficient/Accurate enough Thermal Modeling

1. How can we estimate critical internal temperatures (e.g., winding, magnet, rotor) that cannot be directly measured during operation?

2. How can we achieve accurate thermal predictions without the computational cost of high-fidelity simulations like CFD or FEA?

3. How can we design real-time thermal management systems for complex systems like EV motors, battery packs, and power electronics?

4. How can we predict transient thermal behavior during overloads or rapid changes in operating conditions?

5. How can we optimize the thermal design of a system without extensive physical prototyping?


### 0. Introduction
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


### 4.1 Winding-Node Energy Balance

Suppose the winding generates copper losses and exchanges heat with the stator iron and housing:

$$C_w\frac{dT_w}{dt} = P_{cu} - \frac{T_w - T_s}{R_{ws}} - \frac{T_w - T_h}{R_{wh}}$$

| Symbol | Description |
| :--- | :--- |
| **T_w** | Winding temperature |
| **T_s** | Stator iron temperature |
| **T_h** | Housing temperature |
| **C_w** | Winding thermal capacitance |
| **R_ws** | Winding-to-stator thermal resistance |
| **R_wh** | Winding-to-housing thermal resistance |
| **P_cu** | Copper losses |

The winding temperature rises due to copper losses and decreases as heat flows toward the stator and housing.

---

### 4.2 Stator-Iron Energy Balance

The stator iron receives heat from its own iron losses and from the winding, while transferring heat to the housing and rotor:

$$C_s\frac{dT_s}{dt} = P_{fe} + \frac{T_w - T_s}{R_{ws}} - \frac{T_s - T_h}{R_{sh}} - \frac{T_s - T_r}{R_{sr}}$$

| Symbol | Description |
| :--- | :--- |
| **C_s** | Stator iron thermal capacitance |
| **T_r** | Rotor temperature |
| **P_fe** | Stator iron losses |
| **R_sh** | Stator-to-housing thermal resistance |
| **R_sr** | Stator-to-rotor thermal resistance |

---

### 4.3 Housing-Node Energy Balance

The housing receives heat from the winding and stator and rejects it to the coolant:

$$C_h\frac{dT_h}{dt} = \frac{T_w - T_h}{R_{wh}} + \frac{T_s - T_h}{R_{sh}} - \frac{T_h - T_c}{R_{hc}}$$

| Symbol | Description |
| :--- | :--- |
| **C_h** | Housing thermal capacitance |
| **T_c** | Coolant temperature |
| **R_hc** | Housing-to-coolant thermal resistance |

The complete motor model is formed by writing one energy-balance equation for every thermal node.

---

## 5. Coolant-Flow Modelling

Coolant-flow modelling is particularly important for liquid-cooled traction motors. As coolant travels through the cooling jacket, it absorbs heat and its temperature increases:

$$\dot{Q}_{coolant} = \dot{m}c_p (T_{out} - T_{in})$$

Rearranging gives the coolant outlet temperature:

$$T_{out} = T_{in} + \frac{\dot{Q}_{coolant}}{\dot{m}c_p}$$

| Symbol | Description | SI Unit |
| :--- | :--- | :---: |
| **m_dot** | Coolant mass-flow rate | kg/s |
| **c_p** | Coolant specific heat | J/(kg·K) |
| **T_in** | Coolant inlet temperature | K or °C |
| **T_out** | Coolant outlet temperature | K or °C |

### 5.1 Constant Coolant-Temperature Model

The coolant temperature can be treated as a prescribed boundary condition:

$$T_c = T_{in}$$

**When to use this method:**
* Coolant temperature rise across the jacket is small
* A simplified model is sufficient
* Coolant conditions are already provided by another system-level model
* The primary goal is predicting solid-component temperatures

---

### 5.2 Dynamic Coolant Model

The coolant can alternatively be modeled as one or more dynamic thermal nodes:

$$C_c\frac{dT_c}{dt} = \frac{T_h - T_c}{R_{hc}} - \dot{m}c_p (T_c - T_{in})$$

**Key effects captured by this formulation:**
* Heat transferred from the motor housing (**T_h**) to the coolant
* Thermal energy storage within the coolant mass (**C_c**)
* Heat carried away by coolant mass flow (**m_dot · c_p**)
* Transient variations in coolant inlet temperature (**T_in**) and flow rate (**m_dot**)

Multiple coolant nodes can be connected in series to capture the progressive temperature rise along the cooling jacket.

## Coolant Flow Modelling In LPTN
<div style="text-align: center;">
  <img src="/assets/images/TNN_/TNN_02.png" alt="PINN Difference" width="800">
</div>

## 6. General Mathematical Formulation

For an arbitrary thermal node **i**, the energy-balance equation is:

$$C_i\frac{dT_i}{dt} = P_i + \sum_{j} \frac{T_j - T_i}{R_{ij}}$$

| Symbol | Description |
| :--- | :--- |
| **C_i** | Thermal capacitance of node **i** |
| **T_i** | Temperature of node **i** |
| **P_i** | Heat generated at node **i** |
| **T_j** | Temperature of a connected node **j** |
| **R_ij** | Thermal resistance between nodes **i** and **j** |

*(Note: The summation includes all heat-transfer paths connected to node **i**.)*

---

### Matrix Form

For the complete thermal network, the system of equations is written in matrix form as:

$$\mathbf{C}\dot{\mathbf{T}} = \mathbf{P} - \mathbf{G}\mathbf{T} + \mathbf{B}\mathbf{T}_{b}$$

| Matrix / Vector | Description |
| :--- | :--- |
| **C** | Thermal-capacitance matrix |
| **G** | Thermal-conductance matrix |
| **T** | State-temperature vector |
| **P** | Heat-generation vector |
| **T_b** | Boundary-temperature vector |
| **B** | Boundary-input matrix |

---

### State-Space Representation

Solving for the temperature time-derivative gives the standard state-space equation:

$$\dot{\mathbf{T}} = -\mathbf{C}^{-1}\mathbf{G}\mathbf{T} + \mathbf{C}^{-1}\mathbf{P} + \mathbf{C}^{-1}\mathbf{B}\mathbf{T}_{b}$$

If the outputs are selected component temperatures, the output equation is:

$$\mathbf{y} = \mathbf{C}_{out}\mathbf{T}$$

**Key Applications:**
* MATLAB and Simulink implementation
* Parameter estimation
* Model-order reduction
* Observer design
* Real-time temperature estimation
* Thermal control development

## 8. LPTN Compared with CFD and FEA

| Feature | LPTN | CFD / FEA |
| :--- | :--- | :--- |
| **Computational cost** | Very low | Moderate to very high |
| **Model complexity** | Low to moderate | High |
| **Temperature resolution** | Component-level or reduced hotspot representation | Detailed spatial distribution |
| **Transient simulation** | Fast and efficient | Possible but computationally expensive |
| **Real-time implementation** | Well suited | Generally difficult |
| **Parameter calibration** | Relatively straightforward | More complex |
| **Drive-cycle simulation** | Highly suitable | Often impractical for long cycles |
| **Early concept studies** | Highly suitable | Requires more geometry and setup detail |
| **Local hotspot prediction** | Limited by node definition | More detailed |
| **Control-system integration** | Straightforward | Usually unsuitable directly |


## 9. Key Engineering Intuition

An LPTN can be understood as a simplified thermal map:

* **Losses** act as heat sources.
* **Thermal resistances** determine where and how easily heat flows.
* **Thermal capacitances** determine how rapidly temperatures change.
* **Boundary temperatures** define the surrounding thermal conditions.
* **Coolant flow** transports heat away from the system.
* **Coupled differential equations** calculate the temperature evolution of every node.

---

### EV Traction-Motor Cause-and-Effect Chain

**Torque and speed** → **Motor losses** → **Heat transfer** → **Component temperatures**

---

### Key Predictions Enabled by LPTN

* Winding temperature
* Magnet temperature
* Rotor temperature
* Housing temperature
* Coolant outlet temperature
* Thermal derating requirements
* Maximum continuous operating capability
* Transient overload duration

## 10. General Limitations of Lumped-Parameter Thermal Network (LPTN) Models

Lumped-Parameter Thermal Network (LPTN) models are widely used for their simplicity and computational efficiency. However, they come with several limitations, which can be grouped into the following categories:

---

### 1. Assumptions and Simplifications
- **Uniform Temperature Assumption**: Each node is assumed to have a single uniform temperature, which cannot capture internal temperature gradients or localized hotspots (e.g., in windings, magnets, or stator teeth).
- **Simplified 1D Heat Flow**: LPTNs approximate complex 3D heat transfer using 1D thermal resistances, often neglecting spatial effects and detailed heat flow patterns.
- **Simplified Cooling-System Representation**: Coolant flow distribution and local convection variations are often oversimplified, making it difficult to capture detailed fluid phenomena like recirculation zones or uneven flow.

---

### 2. Sensitivity to Model Design
- **Node Selection**: The accuracy of the model depends heavily on how the system is discretized. Too few nodes oversimplify the system, while too many nodes increase complexity and calibration effort.
- **Thermal-Path Definition**: Accurate representation of conduction, convection, and radiation paths is critical. Missing or poorly defined paths can lead to significant errors.
- **User-Defined Topology**: The thermal network structure is not unique and depends on the engineer’s experience, which can lead to inconsistencies between models of the same system.

---

### 3. Parameter and Boundary Condition Dependence
- **Uncertain Parameters**: Thermal resistances and capacitances are often uncertain and depend on material properties, contact resistances, and manufacturing tolerances. Extensive calibration is usually required.
- **Boundary Conditions**: The accuracy of LPTNs is highly sensitive to prescribed boundary conditions, such as coolant temperature, flow rate, and ambient conditions. Errors in these inputs can significantly affect predictions.
- **Parameter Variation**: Many LPTNs assume constant parameters, but thermal conductivity, convection coefficients, and losses vary with temperature and operating conditions, reducing accuracy across a wide range of scenarios.

---

### 4. Limited Accuracy in Complex Scenarios
- **Local Hotspots**: LPTNs struggle to capture peak temperatures in small, localized regions, such as winding hotspots or end-winding temperatures.
- **Transient Local Effects**: Rapid, localized thermal events and thermal lag between neighboring regions may not be accurately represented.
- **Reduced Spatial Resolution**: LPTNs cannot match the spatial detail of high-fidelity methods like Finite Element Analysis (FEA) or Computational Fluid Dynamics (CFD).

---

### 5. Calibration and Predictive Limitations
- **Calibration Requirements**: LPTNs often require experimental or simulation-based tuning to achieve accurate results. Without proper calibration, their predictive capability is limited.
- **Extrapolation Challenges**: Model accuracy can degrade significantly when operating outside the calibrated dataset.

---

## Summary

A **Lumped-Parameter Thermal Network (LPTN)** reduces a complex thermal system to a network of heat sources, resistances, capacitances, and temperature nodes. Its core governing equation is:

$$C_i\frac{dT_i}{dt} = P_i + \sum_j \frac{T_j - T_i}{R_{ij}}$$

The model offers an effective balance between physical interpretability, prediction accuracy, and computational efficiency. For traction-motor thermal modelling, it is particularly valuable for predicting winding, rotor, magnet, housing, and coolant temperatures over transient vehicle operating cycles.

While LPTNs are computationally efficient and useful for real-time and system-level thermal analysis, their accuracy is limited by simplifications, parameter uncertainties, and the need for careful calibration. For applications requiring high spatial resolution or detailed transient analysis, high-fidelity methods like FEA or CFD are more appropriate.

### Automotive Use Cases of LPTN Models

#### 1. Component-Level Thermal Estimation & Protection (Virtual Sensing)
* **EV Traction Motors:** Estimates rotating rotor magnet temperatures (preventing demagnetization) and stator winding hotspots (protecting insulation) without physical sensors.
* **Traction Inverters & Power Electronics:** Tracks IGBT and SiC MOSFET junction temperatures during rapid torque transients to prevent thermal runaway or solder fatigue.
* **High-Voltage Battery Packs:** Predicts internal cell core temperatures from surface sensors and current load to prevent lithium plating during fast charging.
* **On-Board Chargers (OBC) & DC-DC Converters:** Monitors transformer windings and switching devices to manage thermal limits during stationary charging.

#### 2. Real-Time Control & Thermal Management
* **Predictive Power Derating:** Safely maximizes peak motor torque or DC fast-charging power right up to component thermal limits instead of relying on conservative safety margins.
* **Active Cooling System Control:** Dynamically adjusts electric water pumps, cooling fans, radiator shutters, and chiller valves based on predicted heat loads.
* **Battery Preconditioning:** Calculates the exact heating or cooling power needed to bring the battery pack into its optimal temperature window before fast charging.

#### 3. Vehicle-Level System Simulation (1D CAE)
* **Drive-Cycle Energy & Range Analysis:** Simulates multi-hour drive cycles (e.g., WLTP, EPA, hill climbs) to evaluate how powertrain and HVAC thermal loads affect total EV range.
* **Integrated Thermal Management:** Models coupled coolant loops, refrigerant circuits, cabin climate control, and heat-pump/waste-heat recovery strategies together.
* **Hardware-in-the-Loop (HiL) Testing:** Runs real-time thermal plant models on HiL benches to validate BMS and MCU fault-handling software before physical prototypes are built.

#### 4. Early Design Optimization & Sizing
* **Rapid Parameter Sweeps:** Quickly tests how changes in cooling jacket geometry, winding fill factor, or thermal interface materials (TIMs) impact peak temperatures.
* **Electro-Thermal Co-Simulation:** Couples thermal networks with electromagnetic or electrical models to capture temperature-dependent losses (such as rising copper resistance with heat).


### Example: Three-Node Motor Thermal Model

Consider a simplified motor with three thermal nodes:
* **Winding temperature:** **T_w**
* **Stator temperature:** **T_s**
* **Housing temperature:** **T_h**
* **Coolant boundary temperature:** **T_c**

The winding generates copper loss **P_cu**, while the stator generates iron loss **P_fe**.

### Three Node LPTN Model: Simplified Motor 
<div style="text-align: center;">
  <img src="/assets/images/TNN_/TNN_03.png" alt="PINN Difference" width="800">
</div>


#### Node Energy-Balance Equations

$$C_w\dot{T}_w = P_{cu} - \frac{T_w - T_s}{R_{ws}}$$

$$C_s\dot{T}_s = P_{fe} + \frac{T_w - T_s}{R_{ws}} - \frac{T_s - T_h}{R_{sh}}$$

$$C_h\dot{T}_h = \frac{T_s - T_h}{R_{sh}} - \frac{T_h - T_c}{R_{hc}}$$

| Symbol | Description |
| :--- | :--- |
| **R_ws** | Winding-to-stator thermal resistance |
| **R_sh** | Stator-to-housing thermal resistance |
| **R_hc** | Housing-to-coolant thermal resistance |

### Simplified Motor LPTN Model: State-Space Representation
<div style="text-align: center;">
  <img src="/assets/images/TNN_/TNN_04.jpg" alt="PINN Difference" width="800">
</div>

Winding and stator temperatures are the required outputs Tw and Ts.


### References

* W. Kirchgässner, O. Wallscheid, and J. Böcker, *"Thermal Neural Networks: Lumped-Parameter Thermal Modeling With State-Space Machine Learning,"* 2021.
* C. Adăscăliței, C. S. Marțiș, and S. I. Cosman, *"Validation of LPTN-Based Thermal Modelling for PMSM Using Experimental Data,"* 2025 International Conference on Artificial Intelligence, Computer, Data Sciences and Applications (ACDSA), Antalya, Turkiye, 2025, pp. 1–6. DOI: [10.1109/ACDSA65407.2025.11166005](https://doi.org)
* MathWorks Documentation, [PMSM with Thermal Model (Simscape Electrical)](https://in.mathworks.com/help/simscape-electrical/ug/pmsm-with-thermal-model.html)
* M. Zhao, [Understanding the Lumped-Parameter Thermal Network (LPTN) Method (1/2)](https://shondynamics.de/blog/lumped-parameter-thermal-network-1/), shonDynamics Blog, 2025.






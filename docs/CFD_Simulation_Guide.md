# CFD Simulation Setup Guide: STAR-CCM+

This guide details the procedure for running the steady RANS aerodynamic simulations for the Go-Kart using Siemens STAR-CCM+. The domain size and setup closely follow the standard Ahmed Body aerodynamic benchmark.

## 1. Domain Dimensions & Positioning
The reference length of the Go-Kart is **$L = 1762.25$ mm**.

The computational domain (wind tunnel) is sized based on the Ahmed body standard:
- **Length:** $8L$
- **Width:** $2L$
- **Height:** $2L$
- **Nose Position:** $2L$ downstream from the inlet.

**Coordinate System (STAR-CCM+):**
- $+X$: Streamwise flow direction (Inlet to Outlet)
- $+Y$: Vertical direction (Upwards)
- $+Z$: Lateral direction (Left-Right)

### 1.1 Block Definition (Min-Max Coordinates)
To satisfy the condition of placing the nose $2L$ from the inlet, position the Go-Kart as follows:
- **Nose:** $x = 0$ mm
- **Centerline:** $z = 0$ mm
- **Ground (Contact patch):** $y = 0$ mm

**Domain Boundaries:**
- $X_{min}$ (Inlet): $-3524.5$ mm ($-2L$)
- $X_{max}$ (Outlet): $+10573.5$ mm ($+6L$)
- $Y_{min}$ (Ground): $0$ mm
- $Y_{max}$ (Top): $+3524.5$ mm ($+2L$)
- $Z_{min}$ (Left): $-1762.25$ mm ($-L$)
- $Z_{max}$ (Right): $+1762.25$ mm ($+L$)

*(Note: The simulations are run using the full width domain, i.e., no symmetry plane is applied, to capture asymmetric wake structures if they emerge).*

## 2. Physics Continuum Setup
Select the following models for the **Steady RANS** external aerodynamics baseline:
- Three-Dimensional
- Steady
- Segregated Flow
- Constant Density (Incompressible Air)
- Turbulent $\rightarrow$ Reynolds-Averaged Navier-Stokes (RANS)
- $k-\omega$ SST (Shear Stress Transport)
- Wall Treatment: All $y+$ Wall Treatment

**Fluid Properties (Air):**
- Density ($\rho$): $\approx 1.2$ kg/m³
- Dynamic Viscosity ($\mu$): $\approx 1.81 \times 10^{-5}$ Pa·s

## 3. Boundary Conditions
- **Inlet:** Velocity Inlet. 
  - Velocity: Set according to the DOE sample (e.g., 40 to 90 km/h).
  - Turbulence Intensity: 1%
  - Turbulent Viscosity Ratio: 10
- **Outlet:** Pressure Outlet. 
  - Gauge Pressure: $0$ Pa.
- **Ground:** Wall. 
  - *Moving Wall:* Tangential velocity equal to the Inlet velocity in the $+X$ direction.
- **Top, Side_Left, Side_Right:** Wall. 
  - Slip Wall (Shear-free).
- **Gokart_Wall:** Wall. 
  - No-slip wall (Stationary).

## 4. Meshing Strategy
Use the **Automated Mesh** operation with:
- Surface Remesher
- Polyhedral Mesher
- Prism Layer Mesher

### 4.1 Wake Refinement (Volumetric Control)
Create a block behind the Go-Kart to capture the wake accurately.
- **X-axis:** From tail ($x = 1762.25$) to $x = 7049.0$ ($Tail + 3L$).
- **Y-axis:** $0$ to $1762.25$ ($1L$).
- **Z-axis:** $-1321.7$ to $+1321.7$ ($\pm 0.75L$).
- **Target cell size in wake:** $\approx 60$ mm.

### 4.2 Near-Body Refinement (Volumetric Control)
Create a tighter bounding box around the Go-Kart body.
- **X-axis:** From $-881.1$ ($-0.5L$) to $2643.4$ ($Tail + 0.5L$).
- **Y-axis:** $0$ to $1762.25$ ($1L$).
- **Z-axis:** $-1321.7$ to $+1321.7$ ($\pm 0.75L$).
- **Target cell size:** $\approx 35$ mm.

## 5. Post-Processing & Coefficient Reporting
Define the reference values consistently for all runs to ensure comparability.
- $A_{ref}$: Use a Projected Area Report on the `Gokart_Wall` pointing in the $+X$ direction.
- $\rho_{ref}$: 1.2 kg/m³
- $V_{ref}$: Match the inlet velocity of the specific DOE sample.

Create **Force Coefficient Reports**:
- **Drag Coefficient ($C_d$):** Direction $[1, 0, 0]$.
- **Lift Coefficient ($C_l$):** Direction $[0, 1, 0]$.
- **Pitching Moment ($C_{m,pitch}$):** Moment about the center of gravity (or a standardized moment center point) along the Z-axis $[0, 0, 1]$.

Run the simulation until the residuals drop to $10^{-4}$ and the monitored coefficients ($C_d, C_l, C_{m,pitch}$) show an asymptotic, flat convergence history.

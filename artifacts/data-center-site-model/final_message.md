I have successfully designed and modeled the phased data-center campus (`p6_002`) on the wetland-divided greenfield parcel in accordance with all Development Standards, spatial constraints, network routing rules, and IFC4 BIM conventions.

### Deliverables
- **`submission/model.ifc`**: Complete IFC4 BIM model containing the project, site, all 7 program buildings (`DH_P1`, `DH_P2`, `SUB`, `GEN`, `CTP`, `BRM`, `RET`) with extruded solid geometry, storeys, identity property sets (`DCD_Layout`), and embedded road/medium-voltage network routing and graph payloads (`DCD_Networks`).

### Key Results & Design Compliance
1. **Setbacks & Boundaries**: All campus structures satisfy the minimum 18 m property-line setback requirement.
2. **Wetland Exclusions & Buffers**: All buildings and access roads respect the required wetland exclusions and maintain a minimum 8 m buffer from both delineated wetlands (`WET1` and `WET2` buffers all $\ge 8.0\text{ m}$).
3. **Phase Independence & Access**: Two-phase layout where Phase 1 and Phase 2 each stand alone with complete power, access, and services via a continuous road network from the approved frontage entrance.
4. **Generator Separation**: The generator yard (`GEN`) maintains a minimum separation of $\ge 28.0\text{ m}$ from all other critical structures ($\text{GEN to DH\_P1} = 50.0\text{ m}$, $\text{GEN to SUB} = 38.3\text{ m}$).
5. **Stormwater Retention**: On-site stormwater retention basin (`RET`) provides an area of $1,860\text{ m}^2$, exceeding the 11.8% requirement of total impervious area ($1,809.6\text{ m}^2$).
6. **Cost & Utility Optimization**: Medium-voltage cable lengths and road network layouts are minimized while satisfying all access, utility, and cost caps (Phase 1 DTC $\le 314$, Total DTC $\le 473$).
7. **Verification**: Successfully passed deterministic specification checks (`/tmp/verify_spec.py`) and spatial layout validation.
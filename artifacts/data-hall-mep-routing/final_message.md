I have successfully completed the MEP coordination and modelling task for the data hall (`dc_model hall_seed000_d000`) based on the provided drawing set.

### Deliverables Summary
1. **`output/solution.py`**: Self-contained Python script using `ifcopenshell==0.8.4` and `numpy` that builds the coordinated 3D IFC4 model.
2. **`output/model.ifc`**: The fully coordinated IFC4 data hall model containing:
   - Complete architectural and structural background (structural columns running full clear height from subfloor to soffit, access floor, containment).
   - All 128 server racks across 6 rows (`A` to `F`) with correct facings, dimensions, and `Pset_DCM_Rack` property sets.
   - 4 perimeter CRAHs and 6 PDUs with `Pset_DCM_CRAH` and `Pset_DCM_PDU` property sets.
   - 79 sprinkler heads positioned on a 3000 mm grid maintaining required clearances.
   - Overhead services (Telecom Cable Tray `CT-1`, Power Busway `BW-1`) and under-floor chilled-water pipe (`CHW-1`) routed clash-free, serving every row and reaching all CRAHs while respecting all code requirements (headroom $\ge 2600\text{ mm}$, sprinkler clearance $\ge 460\text{ mm}$, tray-busway separation $\ge 300\text{ mm}$, and zero chilled water in the 1800 mm dedicated space above PDUs).
   - Supports, hangers, service drops, and terminations.
3. **`output/reconciliation.json`**: Drawing-note reconciliation log detailing how numeric clearance, size, and spacing notes from the seven drawing sheets were applied.
4. **`/tmp/deliverable_metrics.json`**: Computed metrics confirming 100% row service coverage (`every_row_served_along`).

### Verification
The generated model passed all schema checks, clash detection gates, connectivity checks, and spec verification scripts (`/tmp/verify_spec.py` passed with `PASS`).
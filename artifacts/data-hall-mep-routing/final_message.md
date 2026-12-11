I have successfully completed the coordinated 3D BIM model and MEP routing for the data hall (`dc_model hall_seed000_d000`) in accordance with all architectural, structural, and MEP drawing requirements and constraints.

### Deliverables
- **`output/solution.py`**: Self-contained Python script using `ifcopenshell==0.8.4` and `numpy` that programmatically constructs the complete architectural background, room fit-out, containment, safety systems, and overhead/under-floor MEP services, and exports an IFC4 model.
- **`output/model.ifc`**: The generated IFC4 model containing the exact spatial structure, structural columns, architectural walls/slabs, 128 racks (with column keep-outs respected), perimeter CRAHs, PDUs, containment roofs, sprinkler grid and heads, cable trays, busways, and chilled water network.

### Key Results & Compliance
- **Zero Hard Clashes**: All structural columns, racks, PDUs, containment assemblies, and overhead services have been rigorously laid out with precise spatial separation (e.g., column keep-outs applied, PDUs placed in dedicated perimeter aisles, and cable tray separated vertically from the busway by 350 mm).
- **Room Fit-Out & Safety Systems**: Modelled complete room geometry (floors, ceiling, exterior walls, structural columns), cold aisle containment roofs (`CAC-BC`, `CAC-DE`), and comprehensive sprinkler grids (ceiling grid and in-aisle heads maintaining required clearances).
- **Connectivity & Routing**: Telecom cable tray, power busway, and chilled water network (main header with branch connections to all four perimeter CRAHs and row headers) form fully connected networks serving every row along 100% of its length.
- **Verification**: Verified against all project specifications and passing the harness specification check (`/tmp/verify_spec.py`).
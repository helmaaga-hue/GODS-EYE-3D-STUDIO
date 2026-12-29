# GOD'S EYE Product Architecture & Non-Negotiable Principles

## Product family

GOD'S EYE is one integrated desktop platform with four specialist workspaces sharing a common project format, geometry core, engine contracts, and asset pipeline.

### 1. GOD'S EYE AI
Offline-first image understanding and relief assistance:
- Monocular depth estimation from photographs.
- Foreground/object segmentation.
- Object and ornament understanding (flowers, leaves, faces, decorative elements).
- Height-field refinement and detail enhancement.
- Model weights are downloaded/imported once and then run locally.
- Runtime must clearly indicate whether a model is local, unavailable, or requires an initial download.
- No image or project data is uploaded for inference.

### 2. GOD'S EYE SCULPT
Digital relief sculpting:
- Professional brush families (draw, clay, crease, smooth, flatten, inflate, and additional tools).
- Local masks, selections, independent layers, and non-destructive operations where practical.
- Bounded in-memory undo plus serializable project history.
- Brush behavior must respect protected masks and layer visibility/locks.

### 3. GOD'S EYE 3D
Geometry and presentation workspace:
- Mesh generation, topology inspection, subdivision/remesh and LOD.
- Material presets for marble, granite, and engineered stone.
- Adjustable lighting, shadows, and physically useful 3D preview.
- Measurements, transforms, and geometry diagnostics.
- The display preview must never be confused with manufacturing validation.

### 4. GOD'S EYE CNC
Manufacturing preparation workspace:
- Variable workpiece/table dimensions.
- Machine travel envelope configured separately from workpiece dimensions.
- Tool library, tool constraints, depth limits, and safe clearances.
- Toolpath simulation and collision/overcut warnings where supported.
- STL preparation and validation for downstream CAM.
- G-code generation is not considered supported until a specific postprocessor/controller is selected and tested.

## Three non-negotiable engineering principles

### A. Geometry quality
A model must not merely look convincing in a viewport. Manufacturing-bound geometry needs:
- Explicit units (millimetres).
- Closed/watertight solid checks where a solid is required.
- Consistent face orientation and normals.
- Self-intersection and degenerate-face checks.
- Controlled minimum thickness and flat-back validation.
- Bounds and scale checks against the workpiece and machine envelope.
- CAM verification and a documented pre-machining checklist.

A watertight mesh alone does not guarantee safe machining. Tool access, cutter radius, material, workholding, machine kinematics, and CAM simulation remain separate checks.

### B. Real offline operation
- AI models and all required runtime assets are stored locally after initial acquisition.
- Inference must work with network disconnected.
- No telemetry or remote inference is required for core workflows.
- Model manifests record version, source, checksum, license, and storage location.
- Missing model files produce a clear local setup message; the app must not silently fall back to a cloud service.
- Hardware capability checks select supported CPU/GPU execution paths without promising unsupported acceleration.

### C. Detail preservation
- Resizing must preserve aspect ratio by default.
- Repeating motifs must tile/repeat along the requested axis rather than stretch.
- Tiling must expose seam/overlap controls and preview the join.
- Resolution must be selected from physical dimensions and target detail, with memory estimates and warnings.
- Downsampling, smoothing, remesh, and export must warn when they may erase fine ornament detail.
- Keep a high-resolution source representation and generate lower-detail preview/LOD copies separately.

## Technical architecture

- UI/application orchestration: Python + PySide6.
- Shared engine contracts and project metadata: Python initially.
- Geometry-heavy algorithms: isolated behind stable interfaces so selected hot paths can move to a compiled C++ library (for example, pybind11 bindings) without changing UI or project format.
- Geometry and file interchange: use established libraries where appropriate; add independent validators and regression tests.
- 3D viewport: a real interactive 3D renderer, not a shaded 2D height-map presented as 3D.
- AI: pluggable local inference providers; model selection depends on licensing, memory, CPU/GPU support, and target quality.
- Project storage: versioned project container with source assets, height data, masks, layers, settings, operation history, and model provenance.
- Engine communication: typed requests/results, explicit units, versioned data contracts, and clear ownership of mutable data.

## Data ownership boundaries

- AI proposes depth, masks, and labels; it does not silently overwrite the user's sculpt.
- Sculpt owns editable layers, masks, and sculpt commands.
- Geometry owns mesh creation, topology operations, and geometry validation.
- Material/render owns presentation state, not manufacturing geometry.
- Project owns persistence, recovery, version migration, and asset references.
- CNC owns machine/tool configuration and manufacturing analysis.
- Preview reads project/geometry snapshots and provides inspection tools.
- Export serializes validated snapshots and records export settings.

## Delivery gates

No capability is marked complete until it has automated tests and a reproducible acceptance check.

1. Core/project contracts and versioned project persistence.
2. Geometry validation and exact dimension/flat-back tests.
3. Sculpt command model, masks, layers, and undo/redo persistence.
4. Interactive 3D viewport and measurement tools.
5. Local AI model manager and offline inference test with network disabled.
6. CNC envelope/tool validation and simulation tests.
7. Export format round-trip checks and CAM handoff checklist.

## Current implementation status

The repository's V3 script is an early 2.5D height-map prototype. It is not a full AI system, not a true 3D sculpting suite, not a rotatable 3D viewport, and not a CAM or G-code solution. The engine-core files are initial contracts/registry scaffolding only. The product architecture described here is the target design, not a claim that all features already exist.

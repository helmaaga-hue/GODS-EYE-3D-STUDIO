# GOD'S EYE — Geometry Engine

## Scope

The first Geometry Engine release converts a 2D normalized height field into a closed **2.5D height-field mesh**. It is not AI depth estimation and does not reconstruct undercuts or arbitrary full-3D shapes.

## Implemented

- Physical dimensions in millimetres.
- Configurable length, width, relief height, base thickness and resolution.
- Closed top, bottom and side walls with a flat underside at Z=0.
- Contain fitting preserves the source aspect ratio and pads unused area.
- Tile fitting repeats a motif in a regular grid rather than stretching one motif to fill the workpiece.
- Structural checks: watertightness, winding, finite coordinates, degenerate faces, bounds, positive volume and flat back.
- STL export is blocked when these checks fail.

## Explicit limitations

- Self-intersection is not certified.
- CNC tool accessibility, cutter collision, minimum cutter radius and machine travel are not checked yet.
- A structurally valid STL is not automatically production-approved.
- Height-field geometry cannot represent undercuts or multiple Z surfaces at the same XY coordinate.
- Image-to-height conversion is not AI depth estimation.

## Local test

After updating the local clone and installing requirements:

```powershell
python -m unittest discover -s tests -v
```

Maximum grid resolution is limited to 512 to reduce memory use on older systems.

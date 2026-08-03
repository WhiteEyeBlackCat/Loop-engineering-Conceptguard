# 3D Shapes — Raw Dataset Card

Source: Google DeepMind 3D Shapes (public).
Downloaded from: `https://storage.googleapis.com/3d-shapes/3dshapes.h5`
Local file: `data/3dshapes.h5`
Size: 267,573,662 bytes (~255 MB), file mtime 2019-02-26.

## Contents (verified)
HDF5 keys: `images`, `labels`

| key    | shape                | dtype   | range        |
|--------|----------------------|---------|--------------|
| images | (480000, 64, 64, 3)  | uint8   | [0, 255]     |
| labels | (480000, 6)          | float64 | raw factor values |

## Generative factors (column order in `labels`)
Values stored as **raw** factor values, not integer indices.

| idx | factor       | #values | raw values                                  |
|-----|--------------|---------|---------------------------------------------|
| 0   | floor_hue    | 10      | 0.0 .. 0.9 (step 0.1)                        |
| 1   | wall_hue     | 10      | 0.0 .. 0.9 (step 0.1)                        |
| 2   | object_hue   | 10      | 0.0 .. 0.9 (step 0.1)                        |
| 3   | scale        | 8       | 0.75 .. 1.25 (8 linspace steps)             |
| 4   | shape        | 4       | 0, 1, 2, 3                                   |
| 5   | orientation  | 15      | -30 .. 30 (15 linspace steps)               |

10 × 10 × 10 × 8 × 4 × 15 = 480,000 = every factor combination exactly once.

## Index ordering (deterministic)
Rows enumerate factors in **nested / odometer** order with `floor_hue` the
slowest-varying and `orientation` the fastest. Therefore the flat index of a
combination `(f0..f5)` with per-factor sizes `[10,10,10,8,4,15]` is:

    index = ((((f0*10 + f1)*10 + f2)*8 + f3)*4 + f4)*15 + f5

This lets us fetch exact counterfactual pairs (same shape/scale/orientation,
only hue changed) by index arithmetic — no search needed.

## Notes for downstream use
- Factor raw values must be mapped to integer class indices for concept heads.
- Task label will be derived as y = f(shape, scale): 4 shapes × 2 size groups
  (scale idx 0-3 = small, 4-7 = large) → 8 classes.
- Nuisance factors for shortcut injection: object_hue, wall_hue, floor_hue, orientation.

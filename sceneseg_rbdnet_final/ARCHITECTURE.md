# SceneSeg-RBDNet

**Region-Boundary Decoupled Network for natural-scene semantic segmentation**

## 1. Region / pixel branch

Input: frozen DeepLabV3 ASPP semantic features.

Structure:

```text
DeepLabV3 ASPP feature
        |
        +-- local 1x1 context
        +-- dilated depthwise context (d=3)
        +-- dilated depthwise context (d=6)
        +-- global context pooling
        |
channel-gated region adapter
        |
zero-initialized region-logit residual
        |
region logits
```

Purpose:

- capture large-range semantic commonality;
- reduce hard interior errors;
- enforce same-class local consistency in regions;
- avoid using shallow textures as the main region classifier.

## 2. Boundary branch

Input: ResNet layer1 (1/4), layer2 (1/8), and a semantic gate.

Structure:

```text
layer1 spatial details ----+
                           +-- shallow detail decoder --> boundary probability
layer2 structural details -+                           --> class residual
               semantic gate --------------------------^
```

Purpose:

- preserve high-resolution edge and location information;
- predict the semantic boundary explicitly;
- correct class logits only near predicted boundaries;
- suppress class-changing residuals in far interiors.

## 3. Controlled fusion

```text
final_logits = region_logits
             + boundary_scale
             * sigmoid(boundary_logits)
             * boundary_class_residual
```

The two branches are deliberately asymmetric. The region branch uses broad
context and region consistency; the boundary branch is shallow and spatial.

## 4. Training objectives

```text
L = L_final_CE
  + 0.35 L_hard_interior
  + 0.05 L_region_consistency
  + 0.30 L_boundary_BCE_Dice
  + 0.40 L_boundary_CE
  + 0.05 L_boundary_leak
  + 0.05 L_interior_residual
```

- `L_hard_interior`: mean interior CE plus top-30% hard interior CE.
- `L_region_consistency`: neighboring same-class interior probabilities agree.
- `L_boundary_BCE_Dice`: explicit boundary-map supervision.
- `L_boundary_CE`: emphasizes semantic classification inside the boundary band.
- `L_boundary_leak`: discourages high boundary probability away from boundaries.
- `L_interior_residual`: prevents the boundary branch from rewriting interiors.

# SceneSeg-RABNet Architecture

## Core hypothesis

A region is formed by reliable semantic seeds connected through high
same-region affinity. A semantic boundary is a directional barrier where the
two sides differ in appearance, structure, and/or semantic distribution.

## Asymmetric branches

### Seed-Affinity Region Propagation

The region branch operates on frozen DeepLabV3 semantic features. A seed head
estimates reliable region cores. An eight-neighbor affinity head estimates
whether adjacent locations belong to the same semantic region. Iterative soft
propagation transfers class probabilities through high-affinity paths. The
predicted directional boundary barriers attenuate those paths. A conservative,
interior-gated log-probability residual refines the frozen baseline.

### Bilateral-Contrast Boundary Refinement

The boundary branch operates at 1/4 resolution. It computes multi-radius,
eight-direction absolute differences from low-level appearance features,
mid-level structural features, and coarse semantic probabilities. It predicts
symmetric directional barriers, a scalar boundary map, and boundary-local
class-logit residuals.

## Fusion

```text
region_logits = baseline_logits + interior_gate * region_residual
final_logits  = region_logits + boundary_probability * boundary_residual
```

The baseline is never replaced. Region correction is blocked near boundaries,
and boundary correction is suppressed in interiors.

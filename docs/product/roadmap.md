# Roadmap

- **Multi-person** (all nodes): multi-person pose and mask are on the roadmap, to be
  implemented and tested later. Today everything is optimised for one person; future
  multi-person changes will take effect in multi-person mode only.
- **SCAIL-2 pose-driven mode: not planned.** The pack runs SCAIL-2's end-to-end
  mode: the raw driving video is the pose input. The pose-driven mode drives the
  model with a rendered 3D skeleton (NLF 3D pose) instead.
  [zai-org/SCAIL-Pose](https://github.com/zai-org/SCAIL-Pose/tree/519c7f54cb972e7f92684213b7ef6c3e05a8f3b2)
  marks end-to-end "(Recommended)", "More accurate and easier than pose-driven
  for most cases", and keeps pose-driven for extremely challenging inputs. It
  would be added only if a need for it appears; it would then follow the layers:
  the NLF model as its own `models/` package, the render in `pipelines/`, new
  preprocess nodes, and no change to the SCAIL-2 sampler (it takes any pose video
  and colored mask).

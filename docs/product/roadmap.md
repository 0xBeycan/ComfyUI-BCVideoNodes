# Roadmap

Open items only: a finished item is removed in the commit that finishes it
(git log keeps it). An item that has a spec links to it.

## Later

- The V3 node API, once ComfyUI ships `comfy_api.v0_0_3` (notes: `docs/product/v3.md`).
- **An Apache-2.0 person detector beside YOLOv10x** (the pose, WanAnimate and SCAIL-2
  preprocess; YOLOv10x's AGPL weights need no change today): DEIM-D-FINE-L trained on COCO only
  (ShihuaHuang95/DEIM, Apache-2.0; 54.7 COCO AP against YOLOv10x's 54.4, 91 against 160 GFLOPs).
  Checkpoints pretrained on Objects365 (D-FINE `obj2coco`, RT-DETR `coco_o365`, RF-DETR) are out:
  Objects365 is for academic use only. It needs a native D-FINE module that returns YOLOv10x's
  `[N, 300, 6]` rows, a baseline-vs-candidate measurement of the person boxes, and the same
  change in ComfyUI-BCNodes, which runs the same detector file.

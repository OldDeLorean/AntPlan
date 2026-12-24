# AntPlan · ICLR 2027

**505 architectural floor plans · 64,333 bounding boxes** for structure, rooms and furniture.

| Platform | What you can do | Start here |
| --- | --- | --- |
| **[FiftyOne](#explore-in-fiftyone)** | Search layouts and toggle annotation layers | [Quickstart](#explore-in-fiftyone) · [Interactive notebook](AntPlan.ipynb) · [Remote Dataset Zoo](#load-one-split) |
| **[Roboflow Universe](#roboflow-examples)** | Inspect boxes and download YOLOv8 or COCO | [Structure](https://universe.roboflow.com/olddelorean/antplan-architectural-structure-detection-iclr-2027/dataset/1) · [Rooms](https://universe.roboflow.com/olddelorean/antplan-room-detection-iclr-2027/dataset/1) · [Furniture](https://universe.roboflow.com/olddelorean/antplan-furniture-detection-iclr-2027/dataset/1) |
| **[Hugging Face](https://huggingface.co/datasets/OldDelorean/AntPlan)** | Browse drawings and overlays or get the source files | [Viewer](https://huggingface.co/datasets/OldDelorean/AntPlan/viewer/default/train) · [PNGs](https://huggingface.co/datasets/OldDelorean/AntPlan/tree/main/images) · [SVGs](https://huggingface.co/datasets/OldDelorean/AntPlan/tree/main/svg) · [Labels](https://huggingface.co/datasets/OldDelorean/AntPlan/tree/main/labels) |

**Architect-Ant** · [ICLR 2027 paper](https://arxiv.org/abs/2606.10953) · [Project page](https://olddelorean.github.io/Architect-Ant/) · [RT-DETR detector](https://github.com/OldDeLorean/rtdetr-floorplan-detector) · [Citation](#rights-and-citation)

[![Plan 74: the clean drawing and its structure, room and furniture boxes rendered independently](examples/plan-74.png)](AntPlan.ipynb)

**Which apartments have at least three bedrooms, a balcony and a kitchen island?** The [notebook](AntPlan.ipynb) finds 16 plans and highlights the matching objects. It tests whether labels occur in the same drawing, not whether one box contains another.

## Roboflow examples

**Plan 201, three detection tasks.** Click a preview to inspect the boxes and class names on Roboflow Universe. The previews are cropped from the v1 COCO exports. The downloads retain the full drawing dimensions.

| [Structure · v1](https://universe.roboflow.com/olddelorean/antplan-architectural-structure-detection-iclr-2027/dataset/1) | [Rooms · v1](https://universe.roboflow.com/olddelorean/antplan-room-detection-iclr-2027/dataset/1) | [Furniture · v1](https://universe.roboflow.com/olddelorean/antplan-furniture-detection-iclr-2027/dataset/1) |
| :---: | :---: | :---: |
| [![Plan 201: 26 structural boxes](examples/roboflow-201-structure.png)](https://universe.roboflow.com/olddelorean/antplan-architectural-structure-detection-iclr-2027/images/4DaFcGWGTK7cziRlIPYi) | [![Plan 201: 7 room boxes](examples/roboflow-201-rooms.png)](https://universe.roboflow.com/olddelorean/antplan-room-detection-iclr-2027/images/4DaFcGWGTK7cziRlIPYi) | [![Plan 201: 31 furniture boxes](examples/roboflow-201-furniture.png)](https://universe.roboflow.com/olddelorean/antplan-furniture-detection-iclr-2027/images/4DaFcGWGTK7cziRlIPYi) |
| 26 boxes | 7 boxes | 31 boxes |
| [YOLOv8](https://universe.roboflow.com/olddelorean/antplan-architectural-structure-detection-iclr-2027/dataset/1/download/yolov8) · [COCO](https://universe.roboflow.com/olddelorean/antplan-architectural-structure-detection-iclr-2027/dataset/1/download/coco) | [YOLOv8](https://universe.roboflow.com/olddelorean/antplan-room-detection-iclr-2027/dataset/1/download/yolov8) · [COCO](https://universe.roboflow.com/olddelorean/antplan-room-detection-iclr-2027/dataset/1/download/coco) | [YOLOv8](https://universe.roboflow.com/olddelorean/antplan-furniture-detection-iclr-2027/dataset/1/download/yolov8) · [COCO](https://universe.roboflow.com/olddelorean/antplan-furniture-detection-iclr-2027/dataset/1/download/coco) |

**Download a full layer.** Sign in to Roboflow and choose a format above, or run one of these commands in a fresh directory:

```bash
pip install roboflow==1.7.5
roboflow auth login

roboflow version download olddelorean/antplan-architectural-structure-detection-iclr-2027/1 \
  --format yolov8 --location structure-yolov8
roboflow version download olddelorean/antplan-room-detection-iclr-2027/1 \
  --format coco --location rooms-coco
roboflow version download olddelorean/antplan-furniture-detection-iclr-2027/1 \
  --format yolov8 --location furniture-yolov8
```

Each export uses the same 100 validation plans. Structure and rooms have 405 training plans; furniture has 404 because plan 218 is unannotated. Use the class names in each export's `data.yaml` or `_annotations.coco.json` rather than assuming class IDs match the [source labels](https://huggingface.co/datasets/OldDelorean/AntPlan/tree/main/labels). Roboflow exports JPEGs and lists BY-NC-SA 4.0 for these projects. For lossless PNGs and the original annotation terms, see [Hugging Face](https://huggingface.co/datasets/OldDelorean/AntPlan#license).

## Explore in FiftyOne

For all 505 drawings, install the dependencies in a Python 3.11 environment:

```bash
pip install "fiftyone==1.22.1" "huggingface_hub>=1.1.3,<3"
```

In Python or Jupyter:

```python
import fiftyone as fo
from fiftyone.utils.huggingface import load_from_hub

dataset = load_from_hub("OldDelorean/AntPlan")
session = fo.launch_app(dataset)
```

Rooms are visible by default. Toggle `structure` and `furniture` in the sidebar, or open a drawing to zoom in. Under **Saved views**, select **Bedrooms, balcony and island** for the query above, **Detector holdout** for the benchmark, **Pink drawings** for the recolored plans, or **Furniture unannotated** for the missing layer. In a standalone script, add `session.wait()` to keep the App open.

### Load one split

The [remote Dataset Zoo](https://docs.voxel51.com/dataset_zoo/remote.html) can fetch just the clean drawings and YOLO files for the 100-plan holdout. It runs the loader in this repository and uses a [pinned dataset revision](https://huggingface.co/datasets/OldDelorean/AntPlan/tree/125a669818c8d78788c71b77197ce5a784075a41).

```python
import fiftyone.zoo as foz

holdout = foz.load_zoo_dataset(
    "https://github.com/OldDeLorean/AntPlan",
    split="validation",
    dataset_name="AntPlan-holdout",
)
print(len(holdout))  # 100
```

Use `split="train"` for 405 plans, or omit `split` for all 505. Choose a different `dataset_name` for each collection. You can also pass `source="/path/to/AntPlan"` on first download to read a local release instead of downloading the files.

### Run the notebook

```bash
git clone https://github.com/OldDeLorean/AntPlan.git
cd AntPlan
pip install -r requirements.txt
jupyter lab AntPlan.ipynb
```

Choose **Run All**. The notebook renders boxes from the original labels, checks the split and verifies that a native FiftyOne export preserves every label and box. No GPU or model weights are needed. For offline use, set `ANTPLAN_DIR` to a local copy of the dataset before starting Jupyter.

## Annotations

| Layer | Classes | Labeled plans | Boxes | Examples |
| --- | ---: | ---: | ---: | --- |
| [Structure](https://universe.roboflow.com/olddelorean/antplan-architectural-structure-detection-iclr-2027) | 5 | 505 | 33,125 | Walls, doors, windows, railings and junctions |
| [Rooms](https://universe.roboflow.com/olddelorean/antplan-room-detection-iclr-2027) | 10 | 505 | 4,495 | Bedrooms, kitchens, bathrooms and balconies |
| [Furniture](https://universe.roboflow.com/olddelorean/antplan-furniture-detection-iclr-2027) | 92 | 504 | 26,713 | Furniture, fixtures and appliances |

- **Inputs:** use `images/floorplan_<id>.png`, not `overlays/`, which already shows labels. Plans 74, 201 and 500 are pink versions of the original linework, not additional samples. [Plan 211: drawing](https://huggingface.co/datasets/OldDelorean/AntPlan/blob/main/images/floorplan_211.png) · [overlay](https://huggingface.co/datasets/OldDelorean/AntPlan/blob/main/overlays/floorplan_211.png) · [schematic SVG](https://huggingface.co/datasets/OldDelorean/AntPlan/blob/main/svg/floorplan_211.svg).
- **Geometry:** the [dataset card](https://huggingface.co/datasets/OldDelorean/AntPlan#dataset-structure) documents YOLO coordinates and per-layer class maps. Room labels are boxes, not segmentation masks. The FiftyOne conversion clips 31 boxes to the image boundary without changing the source files.
- **Missing labels:** plan 218 has no furniture annotations. Exclude it from furniture evaluation rather than treating it as empty.
- **Splits:** `detector_split` and the `train` and `validation` tags use the [RT-DETR benchmark](https://github.com/OldDeLorean/rtdetr-floorplan-detector/tree/main/Results/transfer), not the paper's furnishing split. The Hugging Face viewer groups all 505 plans under `train` for browsing.

## Rights and citation

The AntPlan annotations and standalone schematics are available under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The original rights holders retain copyright in the underlying drawings. This license does not grant rights to the drawings, including cleaned, recolored or annotated images. See the [dataset license](https://huggingface.co/datasets/OldDelorean/AntPlan#license).

```bibtex
@inproceedings{rodionov2027architectant,
  title     = {Architect-Ant: Editable Automatic Furnishing of Architectural Floor Plans},
  author    = {Rodionov, Fedor and Cveji{\'c}, Aleksandar and Birsak, Michael and
               Femiani, John and Wonka, Peter},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

# AntPlan · ICLR 2027

**505 professional floor plans with 64,333 labeled boxes.** Each drawing has separate layers for architectural structure, rooms and furniture. AntPlan accompanies [*Architect-Ant: Editable Automatic Furnishing of Architectural Floor Plans*](https://arxiv.org/abs/2606.10953) by Fedor Rodionov, Aleksandar Cvejić, Michael Birsak, John Femiani and Peter Wonka.

[Browse the drawings](https://huggingface.co/datasets/OldDelorean/AntPlan/viewer/default/train) · [Download annotations](https://huggingface.co/datasets/OldDelorean/AntPlan/tree/main/labels) · [Open the notebook](AntPlan.ipynb) · [Project page](https://olddelorean.github.io/Architect-Ant/) · [RT-DETR detector](https://github.com/OldDeLorean/rtdetr-floorplan-detector)

[![Plan 74: the clean drawing and its structure, room and furniture boxes rendered independently](examples/plan-74.png)](AntPlan.ipynb)

**Which apartments have at least three bedrooms, a balcony and a kitchen island?** The [notebook](AntPlan.ipynb) finds 16 plans and highlights the matching objects. It tests whether labels occur in the same drawing, not whether one box contains another.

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

| Layer | Classes | Labeled plans | Boxes | Roboflow Universe |
| --- | ---: | ---: | ---: | --- |
| Structure | 5 | 505 | 33,125 | [Walls, doors, windows, railings and junctions](https://universe.roboflow.com/olddelorean/antplan-architectural-structure-detection-iclr-2027) |
| Rooms | 10 | 505 | 4,495 | [Room detection](https://universe.roboflow.com/olddelorean/antplan-room-detection-iclr-2027) |
| Furniture | 92 | 504 | 26,713 | [Furniture, fixtures and appliances](https://universe.roboflow.com/olddelorean/antplan-furniture-detection-iclr-2027) |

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

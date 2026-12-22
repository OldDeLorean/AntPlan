"""Import AntPlan into FiftyOne from its pinned Hugging Face release or a local copy."""
from pathlib import Path

import fiftyone as fo
from fiftyone import ViewField as F
from huggingface_hub import snapshot_download
import yaml

REPO = 'OldDelorean/AntPlan'
REVISION = '125a669818c8d78788c71b77197ce5a784075a41'
LAYERS = {'structure': 'data_structure.yaml', 'rooms': 'data_rooms.yaml', 'furniture': 'data.yaml'}
# Roboflow v1 validation IDs = the detector benchmark holdout, not the paper's generation split.
# https://github.com/OldDeLorean/rtdetr-floorplan-detector/blob/2900d91/Results/transfer/metrics.json
HOLDOUT = frozenset({
    3, 5, 7, 8, 12, 22, 27, 35, 38, 42, 46, 51, 54, 60, 75, 78, 89, 90, 93, 94,
    95, 96, 101, 107, 110, 121, 128, 130, 140, 142, 144, 145, 146, 152, 154, 155,
    161, 165, 170, 171, 176, 178, 180, 181, 188, 199, 202, 208, 209, 210, 214, 216,
    225, 232, 243, 246, 247, 248, 251, 255, 259, 263, 264, 265, 269, 270, 280, 288,
    299, 316, 317, 320, 321, 325, 344, 353, 360, 373, 376, 382, 383, 384, 393, 400,
    410, 418, 423, 427, 428, 448, 450, 454, 461, 466, 470, 473, 486, 496, 499, 505,
})


def plan_ids(split=None):
    if split not in (None, 'train', 'validation'):
        raise ValueError('Use train or validation for the detector split')
    return [i for i in range(1, 506) if split is None or (i in HOLDOUT) == (split == 'validation')]


def source_dir(local=None, split=None):
    """Use clean PNGs only. Avoid downloading overlays, examples and SVG renderings."""
    if local is not None:
        return Path(local).expanduser().absolute()
    patterns = list(LAYERS.values())
    if split is None:
        patterns.extend(['images/floorplan_*.png', 'labels/*/floorplan_*.txt'])
    else:
        for i in plan_ids(split):
            patterns.extend([f'images/floorplan_{i}.png', f'labels/*/floorplan_{i}.txt'])
    return Path(snapshot_download(REPO, repo_type='dataset', revision=REVISION, allow_patterns=patterns))


def _read_boxes(path, names):
    boxes = []
    for line in path.read_text(encoding='utf-8').splitlines():
        index, *coords = line.split()
        cx, cy, w, h = map(float, coords)
        # Convert YOLO centers to FiftyOne top-left boxes, intersecting the image.
        x, y = max(0., cx - w / 2), max(0., cy - h / 2)
        right, bottom = min(1., cx + w / 2), min(1., cy + h / 2)
        if not (0 <= int(index) < len(names) and x < right and y < bottom):
            raise ValueError(f'{path}: invalid detection {line!r}')
        boxes.append(fo.Detection(label=names[int(index)], bounding_box=[x, y, right - x, bottom - y]))
    return fo.Detections(detections=boxes)


def _sample(root, i, classes):
    stem = f'floorplan_{i}'
    path = str(root / 'images' / f'{stem}.png')
    split = 'validation' if i in HOLDOUT else 'train'
    sample = fo.Sample(filepath=path, metadata=fo.ImageMetadata.build_for(path),
                       plan_id=i, tags=[split], detector_split=split)
    for layer, names in classes.items():
        if layer == 'furniture' and i == 218:
            continue  # Unannotated, not a verified empty scene
        sample[layer] = _read_boxes(root / 'labels' / layer / f'{stem}.txt', names)
    return sample


def layout_query(dataset, min_bedrooms=3):
    """Co-occurrence within a drawing, not a containment or topology test."""
    bedrooms = F('rooms.detections').filter(F('label') == 'bedroom').length()
    return dataset.exists('furniture').match(
        (bedrooms >= min_bedrooms)
        & F('rooms.detections.label').contains('balcony')
        & F('furniture.detections.label').contains('island')
    )


def add_plans(dataset, root, split=None):
    """Populate an empty dataset or append the other detector split."""
    ids = plan_ids(split)
    classes = {layer: yaml.safe_load((root / file).read_text(encoding='utf-8'))['names']
               for layer, file in LAYERS.items()}
    first_batch = not len(dataset)
    dataset.add_samples((_sample(root, i, classes) for i in ids), num_samples=len(ids), progress=False)
    if not first_batch:
        return
    dataset.classes = classes
    dataset.info = {'source': REPO, 'revision': REVISION, 'split': 'Roboflow v1 detector split',
                    'rights': 'CC BY-NC 4.0 annotations; underlying drawings retain their original rights.'}
    dataset.description = 'AntPlan · Architect-Ant (ICLR 2027). Switch structure, rooms and furniture independently. Plan 218 has no furniture labels.'
    dataset.app_config.active_fields = fo.ActiveFields(paths=['rooms'], exclude=False)
    dataset.app_config.color_scheme = fo.ColorScheme(
        color_by='value', opacity=0.35,
        fields=[{'path': key, 'colorByAttribute': 'label', 'valueColors': [
            {'value': label, 'color': color} for label, color in zip(classes[key], colors, strict=True)
        ]} for key, colors in PALETTE.items()],
    )
    dataset.save()
    dataset.save_view('Bedrooms, balcony and island', layout_query(dataset))
    dataset.save_view('Detector holdout', dataset.match_tags('validation'))
    dataset.save_view('Pink drawings', dataset.match(F('plan_id').is_in([74, 201, 500])))
    dataset.save_view('Furniture unannotated', dataset.exists('furniture', False))


def export_native(dataset, directory):
    """Stage only native metadata, referencing images/ under the original Hub root."""
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(f'Choose a new export directory: {directory}')
    root = Path(dataset.first().filepath).parent.parent
    dataset.export(export_dir=str(directory), dataset_type=fo.types.FiftyOneDataset,
                   export_media=False, rel_dir=str(root), progress=False)
    config = {'name': 'AntPlan', 'format': 'FiftyOneDataset',
              'tags': ['fiftyone', 'image', 'object-detection', 'floor-plans']}
    (directory / 'fiftyone.yml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')


# Source SVG palette, ordered by the released YAMLs. Use the stronger strokes for furniture.
PALETTE = {
    'structure': '#282828 #00b446 #236edc #8c8c8c #c800c8'.split(),
    'rooms': '#add8e6 #afeeee #ffdab9 #90ee90 #ffffb4 #ffe4c4 #dda0dd #c8e6c8 #c8e6c8 #d3d3d3'.split(),
    'furniture': '''
        #828296 #828296 #aabecd #96cd96 #aaaaaa #aaaaaa #cdc882 #aaaaaa #aaaaaa #8caabe
        #cdb292 #a0cda0 #b4b4c8 #aaaaaa #aaaaaa #aaaaaa #beaa96 #aa96cd #aa96cd #aaaaaa
        #aaaaaa #aaaaaa #aaaaaa #96cd96 #afa096 #a096cd #cdcd82 #beb9aa #cdaab4 #a0b9cd
        #aaaaaa #cdb482 #a5becd #aaaaaa #aaaaaa #cdbe96 #aaaaaa #96b996 #aaaaaa #aaaaaa
        #b4b4b4 #aaaaaa #aaaaaa #cdc882 #aaaaaa #cdc396 #aaaaaa #b9becd #8282a0 #aaaaaa
        #cdcd96 #aaaaaa #cda0a0 #aaaaaa #aaaaaa #cdbebe #a5a5a5 #82be82 #a0a0a0 #96cd96
        #aaaaaa #b4aac8 #b4b4c3 #aaaaaa #aaaaaa #cdb9a0 #969696 #b4b4b4 #aaa0c8 #a096cd
        #aaaaaa #8caabe #cdcd96 #7dbcbc #aaaaaa #cd9682 #9696aa #aaaaaa #cd9696 #aaaaaa
        #cdcd82 #aaaaaa #b4b4c8 #aaaaaa #aaaabe #aaaaaa #aaaaaa #9696cd #a0becd #aaaaaa
        #aaaaaa #aaaaaa
    '''.split(),
}

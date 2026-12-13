"""Build deterministic, image-disjoint COCO keypoint splits without downloads."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SET_NAME = 'coco_keypoints_2k_v1'


def digest(path):
    """Return the SHA-256 of a file."""
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    """Write a JSON artifact; refuse to replace different existing content."""
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if path.exists():
        if path.read_text() != data:
            raise ValueError(f'Refusing to overwrite different artifact: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data)


def build():
    """Select train/val from train2017, retain all val2017 as test."""
    sources = {}
    for split in ('train2017', 'val2017'):
        path = ROOT / 'datasets/coco/annotations' / f'person_keypoints_{split}.json'
        sources[split] = (path, json.loads(path.read_text()))
    train_source = sources['train2017'][1]
    eligible = {a['image_id'] for a in train_source['annotations']
                if a['num_keypoints'] > 0 and not a['iscrowd']}
    ordered = sorted(eligible, key=lambda i: hashlib.sha256(
        f'keypoints:42:{i}'.encode()).hexdigest())
    ids = {'val': sorted(ordered[:500]), 'train': sorted(ordered[500:2500]),
           'test': sorted(i['id'] for i in sources['val2017'][1]['images'])}
    if set(ids['train']) & set(ids['val']) or (set(ids['train']) | set(ids['val'])) & set(ids['test']):
        raise ValueError('Split image IDs overlap')
    manifest = {'name': SET_NAME, 'selection': 'sha256(keypoints:42:{image_id}) ascending; first 500 val, next 2000 train',
                'test_role': 'all official val2017 images; local final evaluation, not official test',
                'sources': {k: {'path': str(p.relative_to(ROOT)), 'sha256': digest(p)}
                            for k, (p, _) in sources.items()}, 'splits': {}}
    for split, selected in ids.items():
        src_split = 'val2017' if split == 'test' else 'train2017'
        data = sources[src_split][1]
        selected_set = set(selected)
        images = [dict(i, file_name=f'coco/{src_split}/{i["file_name"]}')
                  for i in data['images'] if i['id'] in selected_set]
        images.sort(key=lambda i: i['id'])
        annotations = sorted([a for a in data['annotations'] if a['image_id'] in selected_set], key=lambda a: a['id'])
        if len(images) != len(selected):
            raise ValueError('Missing image metadata')
        missing = [i['file_name'] for i in images if not (ROOT / 'datasets' / i['file_name']).is_file()]
        if missing:
            raise ValueError(f'Missing images: {missing[:3]}')
        output = {k: data[k] for k in ('info', 'licenses', 'categories') if k in data}
        output.update(images=images, annotations=annotations)
        out_path = ROOT / 'datasets/sets/keypoint_detection' / f'{SET_NAME}_{split}.json'
        id_path = HERE / 'split_sets' / SET_NAME / f'{split}_image_ids.json'
        write_json(out_path, output)
        write_json(id_path, selected)
        persons = [a for a in annotations if a['num_keypoints'] > 0 and not a['iscrowd']]
        manifest['splits'][split] = {'images': len(images), 'annotations': len(annotations),
            'labeled_persons': len(persons), 'labeled_images': len({a['image_id'] for a in persons}),
            'missing_image_files': 0, 'json': str(out_path.relative_to(ROOT)), 'sha256': digest(out_path),
            'ids': str(id_path.relative_to(HERE)), 'ids_sha256': digest(id_path)}
    write_json(HERE / 'split_sets' / SET_NAME / 'manifest.json', manifest)
    print(json.dumps(manifest['splits'], indent=2))


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    build()

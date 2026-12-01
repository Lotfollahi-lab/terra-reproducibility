"""
This script downloads the per-sample 10x Visium objects of the human thymus atlas (Yayon et al., Nature 2024;
CELLxGENE collection fc19ae6c-d7c1-4dce-b703-62c5d52061b4) to the bronze tier, for the samples in CAMEO-Thymus.

CAMEO-Thymus (theislab/CAMEO-Thymus) stores the Visium spot counts of 2000 genes without gene names. The original
objects (all spots, all genes, gene names) are needed to recover them, in the way process_cameo_lung.py does for
CAMEO-Lung and CAMEO-Breast.

The sample names are read from the CAMEO-Thymus Arrow shards; each is matched to the collection's dataset titled
'thymus visium sample <name>' (a missing sample is an error). The files are downloaded from the versioned CELLxGENE
URLs, checked against the file size the collection records, and the collection version, dataset (version) ids, URLs,
sizes and SHA-256 sums are written to `download_manifest.json`. Files already present with the right size are kept.

Usage:
```bash
bsub < download_thymus_yayon.lsf
```
"""

import argparse
import glob
import hashlib
import json
import urllib.request
from pathlib import Path

import pyarrow as pa

API = 'https://api.cellxgene.cziscience.com/curation/v1/collections/'
TITLE_PREFIX = 'thymus visium sample '


def cameo_samples(cameo_path):
    """Sample names of CAMEO-Thymus."""
    names = set()
    for shard in sorted(glob.glob(f'{cameo_path}/data-*.arrow')):
        for batch in pa.ipc.open_stream(shard):
            names |= set(batch.column('name').to_pylist())
    return sorted(names)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as file:
        for block in iter(lambda: file.read(1 << 24), b''):
            digest.update(block)
    return digest.hexdigest()


def download(url, path, size):
    """Download url to path (via a .part file) and check its size."""
    if path.exists() and path.stat().st_size == size:
        print(f'{path.name}: present', flush=True)
        return
    part = path.with_suffix('.part')
    with urllib.request.urlopen(url, timeout=600) as response, open(part, 'wb') as file:
        while block := response.read(1 << 24):
            file.write(block)
    if part.stat().st_size != size:
        raise ValueError(f'{url}: {part.stat().st_size} bytes, expected {size}.')
    part.rename(path)
    print(f'{path.name}: downloaded ({size / 1e6:.0f} MB)', flush=True)


def main(args):
    output_path = Path(args.output_directory_path)
    output_path.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(API + args.collection_id, timeout=120) as response:
        collection = json.load(response)
    datasets = {d['title'][len(TITLE_PREFIX):]: d for d in collection['datasets']
                if d['title'].startswith(TITLE_PREFIX)}
    samples = cameo_samples(args.cameo_path)
    missing = [s for s in samples if s not in datasets]
    if missing:
        raise ValueError(f'CAMEO samples without a Visium dataset in the collection: {missing}.')
    print(f'{len(samples)} CAMEO-Thymus samples, all in collection version {collection["collection_version_id"]}.',
          flush=True)

    manifest = {'collection_id': args.collection_id, 'collection_version_id': collection['collection_version_id'],
                'collection_name': collection['name'], 'doi': collection.get('doi'),
                'revised_at': collection.get('revised_at'), 'samples': {}}
    for sample in samples:
        dataset = datasets[sample]
        asset = next(a for a in dataset['assets'] if a['filetype'] == 'H5AD')
        path = output_path / f'{sample}.h5ad'
        download(asset['url'], path, asset['filesize'])
        manifest['samples'][sample] = {
            'file': path.name, 'dataset_id': dataset['dataset_id'],
            'dataset_version_id': dataset['dataset_version_id'], 'url': asset['url'], 'bytes': asset['filesize'],
            'sha256': sha256(path), 'n_spots': dataset.get('cell_count'),
            'raw_data_location': dataset.get('raw_data_location')}
    with open(output_path / 'download_manifest.json', 'w') as file:
        json.dump(manifest, file, indent=2)
    print(f'Done: {sum(m["bytes"] for m in manifest["samples"].values()) / 1e9:.2f} GB in {output_path}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0].strip())
    parser.add_argument('--collection_id', type=str, default='fc19ae6c-d7c1-4dce-b703-62c5d52061b4')
    parser.add_argument('--cameo_path', type=str, default='/nfs/team361/sb75/DATASETS/bronze/cameo/CAMEO-Thymus')
    parser.add_argument('--output_directory_path', type=str,
                        default='/lustre/scratch126/cellgen/lotfollahi/me13/DATASETS/bronze/thymus_yayon')
    main(parser.parse_args())

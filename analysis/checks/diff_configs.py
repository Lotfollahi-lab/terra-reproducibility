#!/usr/bin/env python
"""
Leaf-by-leaf comparison of a TERRA model config with reference configs
(e.g. the released TERRA-96M model_config.yaml and an earlier run's
params.yaml). ${TERRA_*} placeholders are expanded from the environment.
Prints one line per key whose value differs or that is missing on one side.

usage: diff_configs.py NEW.yaml REF1.yaml [REF2.yaml ...]
"""
import os
import re
import sys

import yaml


def load(path):
    text = open(path).read()
    text = re.sub(r"\$\{(TERRA_[A-Z_]+)\}",
                  lambda m: os.environ.get(m.group(1), m.group(0)), text)
    return yaml.safe_load(text)


def leaves(d, prefix=''):
    out = {}
    for k, v in (d or {}).items():
        key = f'{prefix}{k}'
        if isinstance(v, dict):
            out.update(leaves(v, key + '.'))
        else:
            out[key] = v
    return out


def main(argv):
    new = leaves(load(argv[0]))
    for ref_path in argv[1:]:
        ref = leaves(load(ref_path))
        print(f'== {argv[0]}\n   vs {ref_path}')
        n = 0
        for k in sorted(set(new) | set(ref)):
            a, b = new.get(k, '<absent>'), ref.get(k, '<absent>')
            if a != b:
                n += 1
                print(f'  {k}: new={a!r} | ref={b!r}')
        print(f'  ({n} keys differ)')


if __name__ == '__main__':
    main(sys.argv[1:])

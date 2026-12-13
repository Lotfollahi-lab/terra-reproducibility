#!/usr/bin/env python
"""
Section tables of the metatoken integration test (analysis/inference/metatoken_testbeds/), derived from the
repository's own sources so that every row can be audited:
- config/bronze_to_silver/<dataset>.yaml: sample name -> batch (sample_batch_map), condition (sample_condition_map),
  label keys (key_mappings), silver data directory;
- analysis/data_preparation/heldout_batch_ids.py: TEST_BATCH_IDS / VAL_BATCH_IDS (held-out sections; everything else
  of a corpus dataset is a training section).

Writes into --output_folder_path:
  xhs1022_sections.tsv   (a) H1: every xhs1022 batch with donor, block, state, technical group, xhs1011 sibling
  h2_sections.tsv        (b) H2: held-out xhs1000 (Prime 5K) and xhs1009 (256-gene) sections, donors parsed from names
  town_sections.tsv      (c) T-own: labelled training sections (own / swap), the 4 donor-and-state matched pairs and a
                             fixed SWAP derangement
  ref_candidates.tsv     (d) REF / MATCH token candidates (trained skin rows outside the testbeds) with exclusions
  dataset_label_keys.tsv (d) label keys per dataset (silver obs columns and their bronze sources)

Every section table also carries the consumer columns that metatoken_cellsets.py and the metric job read (section 4
of the spec): role (primary, secondary, pair, reference, descriptive, target, excluded), embed_cap (cells per
(section, quota label, eligibility group) to embed; 0 = not embedded; CAP_SCORED for scored sections, CAP_OTHER for
reference / descriptive / mechanism-only ones), in_contrasts (comma-separated contrast ids of registry.yaml), plus
tech_batch and panel (xhs1022). The registered roles and caps are R0 values; R1 rewrites match_token_section aliases
and the embed_cap of unlabelled sections (rules R1-b, R1-f of registry.yaml). cervilla_sections.tsv is static (the
Cervilla data side) and not written here.

Nothing here reads data; farm facts (labels, slides, trained rows, index cells) are left to metatoken_farm_checks.py,
which reads these tables back and checks them.

usage: python build_section_tables.py --repo_root <terra-reproducibility checkout> --output_folder_path <folder>
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import yaml

DATASETS = {1000: 'xhs1000-39b_1p', 1009: 'xhs1009-17b_1p', 1010: 'xhs1010-26b_1p', 1011: 'xhs1011-22b_1p',
            1022: 'xhs1022-55b_1p'}
PANEL = {1000: 'xenium_prime5k', 1009: 'xenium_skin256', 1010: 'xenium_prime5k', 1011: 'xenium_prime5k',
         1022: 'xenium_prime5k'}
# H2 (verdict, Phase 1 testbeds): donor-matched held-out sections; the other 7 held-out xhs1000 sections are descriptive
H2_PRIMARY_1000 = (0, 2, 3, 6, 15, 16)
H2_DONORS = ('BK18', 'BK20', 'BK21', 'BK27')
# T-own pairs (verdict): xhs1000 non-lesional baseline vs xhs1009 healthy FO-2 section of the same donor
TOWN_PAIRS = (('1000_batch4', '1009_batch12', 'BK18'), ('1000_batch8', '1009_batch15', 'BK20'),
              ('1000_batch14', '1009_batch2', 'BK21'), ('1000_batch9', '1009_batch16', 'BK27'))
# xhs1000 samples that are not in the published Lloyd object (harmonize_xhs1022-55b_1p.ipynb, cell 35 output, run on
# the farm): their NICHE_NAMES labels are not confirmed (P0 label check)
NOT_IN_PUBLISHED_OBJECT = {
    'BK27_Day 14', 'BK21_Day 3', 'BK20_Day 14', 'BK21_Day 14', 'BK18_Day 3', 'BK27_Day 3', 'BK20_Day 3',
    'BK18_Day 14', 'BK25_Day 3', 'BK25_Day 14', 'BK30_Day 3', 'BK24_Day 14', 'BK39_Day 14', 'BK24_Day 3',
    'BK39_Day 3'}
# xhs1022 technical groups (critique issue 5): TG1/TG2 cross Xenium runs (test groups), TG3/TG4 are the eczema 3D
# serial-section series (no-technical-effect references)
TG = {0: 'TG1', 2: 'TG1', 15: 'TG1', 1: 'TG2', 3: 'TG2', 14: 'TG2'}
TG3 = (22, 25, 28, 31, 33, 36, 37)
TG4 = (23, 24, 26, 27, 29, 30, 32, 34, 35)
# REF preference among the xhs1011 training sections outside every testbed (pre-registered order; the farm check keeps
# the first 3 that pass: trained in all 6 token runs, batch_value_ok, index cells in the T-own range). Alternates
# psoriasis / eczema so that averaging over REF rows spans both diseases.
REF_ORDER = ('1011_batch14', '1011_batch1', '1011_batch15', '1011_batch0', '1011_batch2', '1011_batch3')
# MATCH (H2 only): a 256-panel held-out section of donor d gets the trained xhs1009 row of the next donor in this cycle
# (never its own donor's healthy section); 5K sections get REF_b
MATCH_CYCLE = {'BK18': 'BK20', 'BK20': 'BK21', 'BK21': 'BK27', 'BK27': 'BK18'}
# Registered roles and caps (spec section 4): CAP_SCORED = the metrics' CAP_PER_BATCH (selection nests in it)
CAP_SCORED = 1000
CAP_OTHER = 250
ROLES = ('primary', 'secondary', 'pair', 'reference', 'descriptive', 'target', 'excluded')
H2_CONTRASTS = 'h2_5k_vs_256,h2_5k_vs_256_celltype'
TG_CONTRAST = {'TG1': 'xhs1022_tg1', 'TG2': 'xhs1022_tg2', 'TG3': 'xhs1022_tg3', 'TG4': 'xhs1022_tg4'}
TG_RUN_A = (0, 1, 2, 3)  # the halves of the xhs1011 sibling sections (run_A); 15 / 14 are the _replicate run (run_B)


def consumer(role, cap, contrasts=''):
    """The consumer columns of a section table row."""
    assert role in ROLES, role
    return {'role': role, 'embed_cap': int(cap), 'in_contrasts': contrasts}


def load_heldout(repo_root: Path):
    namespace = {}
    path = repo_root / 'analysis' / 'data_preparation' / 'heldout_batch_ids.py'
    exec(compile(path.read_text(), str(path), 'exec'), namespace)
    return set(namespace['TEST_BATCH_IDS']), set(namespace['VAL_BATCH_IDS'])


def load_yaml(repo_root: Path, dataset_id: int) -> dict:
    path = repo_root / 'config' / 'bronze_to_silver' / f'{DATASETS[dataset_id]}.yaml'
    config = yaml.safe_load(path.read_text())
    h = config['harmonization']
    assert int(h['uns']['dataset_id']) == dataset_id, path
    batches = {int(b): s for s, b in h['batch']['sample_batch_map'].items()}
    assert len(batches) == len(h['batch']['sample_batch_map']), f'{path}: duplicate batch numbers'
    return {'batches': batches, 'condition': h['uns']['sample_condition_map'],
            'batch_key': h['batch']['batch_key'], 'key_mappings': h['key_mappings'] or {},
            'experiment_name': config['experiment']['name'], 'data_directory': config['paths']['data_directory_path'],
            'yaml': str(path.relative_to(repo_root))}


BLOCK_RE = re.compile(r'((?:BK|CE)\d+)-SKI-(\d+)-FO-?(\d+)')


def block_of(name):
    """FFPE block code of a sample name ('BK21-SKI-27-FO1-S11-C1' -> 'BK21-SKI-27-FO-1'), '' without one."""
    m = BLOCK_RE.search(name)
    return f'{m.group(1)}-SKI-{m.group(2)}-FO-{m.group(3)}' if m else ''


def block_index(cfgs):
    """block code -> sorted sections '<dataset>_batch<k>' of the datasets whose sample names carry block codes."""
    index = {}
    for dataset_id, cfg in cfgs.items():
        for b, name in cfg['batches'].items():
            code = block_of(name)
            if code:
                index.setdefault(code, []).append(f'{dataset_id}_batch{b}')
    return {code: sorted(sections, key=lambda s: (int(s.split('_')[0]), int(s.split('batch')[1])))
            for code, sections in index.items()}


def same_block(section, name, blocks):
    return '|'.join(s for s in blocks.get(block_of(name), []) if s != section)


def split_of(section, test, val):
    return 'test' if section in test else 'val' if section in val else 'train'


# ----------------------------------------------------------------------------------------------- sample name parsers
def parse_bk_state(name):
    """'BK27_Week 12' -> ('BK27', 'Week 12')."""
    m = re.fullmatch(r'(BK\d+)_(.+)', name)
    return (m.group(1), m.group(2)) if m else ('', name)


def parse_skin256(name):
    """'BK21-SKI-24-FO-1-S4' -> donor BK21, ski 24, fo 1, slide S4."""
    m = re.fullmatch(r'(BK\d+)-SKI-(\d+)-FO-?(\d+)-(S\d+)', name)
    return {'donor': m.group(1), 'ski': m.group(2), 'fo': m.group(3), 'slide_code': m.group(4)} if m else {}


def parse_psoriasis(name):
    """'Week 8 (resolved)_CE4-SKI-27-FO-3-S22-E2_a' -> status, donor, block, slide position, suffix."""
    m = re.fullmatch(r'(.+?)_((CE\d+)-SKI-\d+-FO-\d+)-S22(?:-([A-E]\d))?(_a|_b|_replicate)?', name)
    if not m:
        return {}
    return {'status': m.group(1), 'block': m.group(2), 'donor': m.group(3), 'position': m.group(4) or '',
            'suffix': (m.group(5) or '').lstrip('_')}


def parse_3d(name):
    """'3D_BK22_Lesional_baseline-A2' -> donor BK22, state, position A2."""
    m = re.fullmatch(r'3D_(BK\d+)_(.+)-([A-E]\d(?:orE1[ab])?)', name)
    return {'donor': m.group(1), 'state': m.group(2), 'position': m.group(3)} if m else {}


def parse_validation(name):
    """'BK30-SKI-28-FO-1-S6-B2' / 'CE4-SKI-27-FO-1-S25-S29-S32' -> donor, block."""
    m = re.match(r'((BK|CE)\d+)-SKI-(\d+)-FO-?(\d+)', name)
    return {'donor': m.group(1), 'block': f'{m.group(1)}-SKI-{m.group(3)}-FO-{m.group(4)}'} if m else {}


# --------------------------------------------------------------------------------------------------------- tables
def xhs1022_table(cfg, cfg1011, test, val, blocks):
    sib_by_block = {}
    for b, s in cfg1011['batches'].items():
        p = parse_psoriasis(s)
        if p:
            sib_by_block.setdefault(p['block'], []).append((b, p['status']))
    rows = []
    for b in sorted(cfg['batches']):
        name = cfg['batches'][b]
        section = f'1022_batch{b}'
        row = {'section': section, **consumer('excluded', 0), 'dataset_id': 1022, 'batch': b, 'sample_name': name,
               'disease': cfg['condition'][name], 'split': split_of(section, test, val), 'donor': '', 'state': '',
               'block': '', 'slide_position': '', 'section_kind': '', 'labels_expected': '', 'h1_role': '',
               'tech_group': '', 'tech_batch': '', 'tech_batch_default': '', 'half_pair': '', 'xhs1011_sibling': '',
               'xhs1011_sibling_split': '', 'sibling_status_match': '', 'same_biopsy_other_dataset': '',
               'same_block_sections': same_block(section, name, blocks), 'panel': PANEL[1022], 'p0': '',
               'note': ''}
        p = parse_psoriasis(name)
        if p:
            row.update(donor=p['donor'], state=p['status'], block=p['block'], slide_position=p['position'],
                       section_kind={'a': 'half', 'b': 'half'}.get(p['suffix'], p['suffix'] or 'section'),
                       labels_expected='niche19 (niche_type), every cell (eval_utils 5 Dec)')
            sibs = sib_by_block.get(p['block'], [])
            if len(sibs) == 1:
                sb, status = sibs[0]
                row['xhs1011_sibling'] = f'1011_batch{sb}'
                row['xhs1011_sibling_split'] = split_of(f'1011_batch{sb}', test, val)
                row['sibling_status_match'] = 'yes' if status == p['status'] else f'no (xhs1011: {status})'
            if b in TG:
                row['tech_group'] = TG[b]
                row['h1_role'] = 'test_group'
                row['tech_batch_default'] = ('run_A (xhs1011 run, half of the sibling section)' if p['suffix'] in
                                             ('a', 'b') else 'run_B (_replicate run)')
                row['tech_batch'] = 'run_A' if b in TG_RUN_A else 'run_B'
                row.update(consumer('secondary', CAP_SCORED, TG_CONTRAST[TG[b]]))
                row['half_pair'] = f"{p['position']} ({'0|2' if TG[b] == 'TG1' else '1|3'})" if p['suffix'] in (
                    'a', 'b') else ''
                row['p0'] = 'P0 slide (run_A vs run_B must differ); P0 duplication (0-3 vs xhs1011 12/13)' if b < 4 \
                    else 'P0 slide'
            else:
                row['h1_role'] = 'descriptive (section contrast mixes donor/state/run)'
                row.update(consumer('descriptive', CAP_OTHER))
                row['p0'] = 'P0 slide'
            if p['suffix'] in ('a', 'b'):
                row['note'] = (f"half {p['suffix']} of {p['status']}_{p['block']}-S22-{p['position']}, the training "
                               f"section {row['xhs1011_sibling']} (the halves are probably its cells: P0 duplication)")
            if b == 11:
                row['note'] = ('block code CE6-SKI-28-FO-4 is also batch 8 (Lesional); status Baseline_resolved fits '
                               'xhs1011 batch4 (CE6-SKI-28-FO-1): sibling ambiguous')
                row['xhs1011_sibling'] = '1011_batch8|1011_batch4 (ambiguous)'
                row['xhs1011_sibling_split'] = '|'.join(split_of(x, test, val) for x in ('1011_batch8', '1011_batch4'))
                row['sibling_status_match'] = 'block: 8 (status no); status: 4 (block no)'
            if b == 16:
                row['note'] = "status 'Lesional_Baseline_resolved' vs sibling 'Lesional' (xhs1011 batch11)"
            if row['xhs1011_sibling_split'] == 'train' and b not in (0, 1, 2, 3):
                row['note'] = (row['note'] + '; ' if row['note'] else '') + (
                    f"block sibling {row['xhs1011_sibling']} is a training section: its token is trained "
                    '(never use it as REF/MATCH for H1)')
        elif name.startswith('3D_'):
            p = parse_3d(name)
            row.update(donor=p['donor'], state=p['state'], block=f"{p['donor']}_3D", slide_position=p['position'],
                       section_kind='3D_serial', labels_expected='niche19 (niche_type), every cell (eval_utils 5 Dec)')
            row['tech_group'] = 'TG3' if b in TG3 else 'TG4'
            row['h1_role'] = 'no_technical_effect_reference'
            row['tech_batch_default'] = 'section (slide if P0 shows several slides)'
            row['tech_batch'] = section
            row.update(consumer('reference', CAP_OTHER, TG_CONTRAST[row['tech_group']]))
            row['p0'] = 'P0 slide (one slide expected)'
            row['same_biopsy_other_dataset'] = ('1010_batch20 (BK22_Lesional Baseline, held out, niche12)'
                                                if p['donor'] == 'BK22' else
                                                '1000_batch29 (BK25_Week 12, held out, NICHE_NAMES)')
            if 'orE1' in p['position']:
                row['note'] = "position 'D1orE1': batches 23 and 26 are the a/b parts of one position"
        elif name.startswith('Healthy'):
            row.update(donor=f'unknown ({name})', state='healthy', block=name, section_kind='healthy',
                       labels_expected='unknown (P0 labels: eval_utils records labels for 0-19 and 22-37 only)',
                       h1_role='T-own secondary (training section, own token trained)', p0='P0 labels; P0 rows')
        else:
            p = parse_validation(name)
            row.update(donor=p.get('donor', ''), state='validation', block=p.get('block', ''),
                       section_kind='validation', labels_expected='none (eval_utils: 38-54 have no niche_type)',
                       h1_role='not scored; borrow-slot candidate (held out, unlabelled: row never trained)',
                       p0='P0 trained rows (must be untrained in all 6 token runs)')
            if any(x.startswith('1009_') for x in row['same_block_sections'].split('|')):
                row['note'] = ('5K section of the same FFPE block as a 256-panel xhs1009 section (unlabelled here): a '
                               'same-block cross-panel pair if labels are ever transferred')
        rows.append(row)
    return rows


def h2_table(cfg1000, cfg1009, test, val, blocks):
    rows = []
    for dataset_id, cfg in ((1000, cfg1000), (1009, cfg1009)):
        for b in sorted(cfg['batches']):
            section = f'{dataset_id}_batch{b}'
            if split_of(section, test, val) != 'test':
                continue
            name = cfg['batches'][b]
            row = {'section': section, **consumer('descriptive', 0), 'dataset_id': dataset_id, 'batch': b,
                   'panel': PANEL[dataset_id], 'sample_name': name, 'condition': cfg['condition'][name],
                   'split': 'test', 'donor': '', 'timepoint': '', 'ski_code': '', 'fo_code': '', 'h2_role': '',
                   'unit': '', 'label_key': 'niche_type (from NICHE_NAMES)', 'match_token_section': '',
                   'same_block_sections': same_block(section, name, blocks), 'note': ''}
            if dataset_id == 1000:
                donor, state = parse_bk_state(name)
                row.update(donor=donor, timepoint=state)
                primary = b in H2_PRIMARY_1000
                row['match_token_section'] = 'REF_b' if primary else ''
            else:
                p = parse_skin256(name)
                row.update(donor=p['donor'], timepoint='unknown (FO codes are not time points)', ski_code=p['ski'],
                           fo_code=p['fo'])
                primary = True
                partner = MATCH_CYCLE[p['donor']]
                match = [pb for pa, pb, d in TOWN_PAIRS if d == partner][0]
                row['match_token_section'] = match
                if row['same_block_sections']:
                    row['note'] = ('same FFPE block as the 5K xhs1022 validation section(s) listed (held out, '
                                   'unlabelled)')
            row['h2_role'] = 'primary (donor-matched)' if primary else 'descriptive (donor not on the 256 panel)'
            row['unit'] = row['donor'] if primary else ''
            if primary:
                assert row['donor'] in H2_DONORS, row
                row.update(consumer('primary', CAP_SCORED, H2_CONTRASTS))
            else:
                row['note'] = 'not embedded in Phase 1 (deferred)'
            rows.append(row)
    return rows


def derangement(items, ok, seed_order):
    """First permutation (depth-first in seed_order) mapping every item to another item with ok(a, b); targets are
    used once."""
    targets = list(seed_order)
    used, out = set(), {}

    def place(i):
        if i == len(items):
            return True
        a = items[i]
        for b in targets:
            if b not in used and b != a and ok(a, b):
                used.add(b)
                out[a] = b
                if place(i + 1):
                    return True
                used.discard(b)
                del out[a]
        return False
    if not place(0):
        raise ValueError('no derangement satisfies the constraints')
    return out


def town_table(cfg1000, cfg1009, cfg1010, cfg1011, cfg1022, test, val):
    rows = []
    pair_of = {}
    for a, b, donor in TOWN_PAIRS:
        pair_of[a] = (b, f'NL_{donor}')
        pair_of[b] = (a, f'NL_{donor}')

    def base(section, dataset_id, b, name, cfg):
        return {'section': section, **consumer('excluded', 0), 'dataset_id': dataset_id, 'batch': b,
                'sample_name': name, 'condition': cfg['condition'][name], 'panel': PANEL[dataset_id], 'donor': '',
                'state': '', 'label_key': '', 'town_role': '', 'pair_id': '', 'swap_token_section': '',
                'swap_rule': '', 'in_published_object': '', 'note': ''}
    # xhs1000 and xhs1009 training sections (primary, NICHE_NAMES)
    primary_1000 = []
    for dataset_id, cfg in ((1000, cfg1000), (1009, cfg1009)):
        for b in sorted(cfg['batches']):
            section = f'{dataset_id}_batch{b}'
            if split_of(section, test, val) != 'train':
                continue
            name = cfg['batches'][b]
            row = base(section, dataset_id, b, name, cfg)
            if dataset_id == 1000:
                donor, state = parse_bk_state(name)
                row['in_published_object'] = 'no' if name in NOT_IN_PUBLISHED_OBJECT else 'yes'
            else:
                p = parse_skin256(name)
                donor, state = p['donor'], f"healthy (FO-{p['fo']}, SKI-{p['ski']})"
            row.update(donor=donor, state=state, label_key='niche_type (from NICHE_NAMES)', town_role='primary')
            if section in pair_of:
                partner, pid = pair_of[section]
                row.update(pair_id=pid, swap_token_section=partner, swap_rule='pair: exchange within the pair')
                row.update(consumer('pair', CAP_SCORED, 'town_pairs'))
            elif dataset_id == 1000:
                primary_1000.append(row)
                row.update(consumer('primary', CAP_OTHER))
            if dataset_id == 1000 and row['in_published_object'] == 'no':
                row['note'] = 'not in the published Lloyd object: NICHE_NAMES labels to be confirmed (P0 labels)'
            rows.append(row)
    # Derangement of the xhs1000 training sections outside the pairs: a token of another donor and another state
    state_class = {r['section']: r['state'] for r in primary_1000}
    donor_of = {r['section']: r['donor'] for r in primary_1000}
    items = sorted(state_class, key=lambda s: (state_class[s], donor_of[s], int(s.split('batch')[1])))
    order = items[len(items) // 2:] + items[:len(items) // 2]
    mapping = derangement(items, lambda a, b: donor_of[a] != donor_of[b] and state_class[a] != state_class[b], order)
    for r in primary_1000:
        r['swap_token_section'] = mapping[r['section']]
        r['swap_rule'] = 'derangement: other donor and other state'
    # xhs1010 training sections (secondary T-own, niche12)
    sec_1010 = []
    for b in sorted(cfg1010['batches']):
        section = f'1010_batch{b}'
        if split_of(section, test, val) != 'train':
            continue
        name = cfg1010['batches'][b]
        donor, state = parse_bk_state(name)
        row = base(section, 1010, b, name, cfg1010)
        row.update(donor=donor, state=state, label_key='niche_type (from niche12; another label set)',
                   town_role='secondary_xhs1010 (fallback if xhs1000 training labels are missing)',
                   **consumer('secondary', CAP_OTHER))
        rows.append(row)
        sec_1010.append(row)
    nl = {r['section'] for r in sec_1010 if 'Non-lesional' in r['state']}
    items = [r['section'] for r in sec_1010]
    # 5 relapse sections and 2 non-lesional ones: other donor always (every donor differs), other state where possible
    m1010 = derangement(sorted(items, key=lambda s: s in nl), lambda a, b: (a in nl) != (b in nl) or (
        a not in nl and b not in nl), sorted(items, key=lambda s: s not in nl))
    for r in sec_1010:
        r['swap_token_section'] = m1010[r['section']]
        r['swap_rule'] = ('derangement: other donor (every NL section gets a relapse token and the reverse where '
                          'possible)')
    # xhs1022 20/21 (secondary, niche19 if labelled)
    for b, partner in ((20, 21), (21, 20)):
        name = cfg1022['batches'][b]
        row = base(f'1022_batch{b}', 1022, b, name, cfg1022)
        row.update(donor=f'unknown ({name})', state='healthy',
                   label_key='niche_type (from niche19) if labelled (P0 labels)',
                   town_role='secondary_xhs1022 (only if labelled)', swap_token_section=f'1022_batch{partner}',
                   swap_rule='pair: Healthy1 <-> Healthy2', note='embed_cap 0 at R1 if unlabelled (rule R1-b)',
                   **consumer('secondary', CAP_OTHER))
        rows.append(row)
    # xhs1011 12/13 (bridge, only if P0 shows that xhs1022 0-3 are their cells): labels from xhs1022 0-3 (niche19)
    for b, halves in ((12, '1022_batch0|1022_batch2'), (13, '1022_batch1|1022_batch3')):
        name = cfg1011['batches'][b]
        p = parse_psoriasis(name)
        row = base(f'1011_batch{b}', 1011, b, name, cfg1011)
        row.update(donor=p['donor'], state=p['status'],
                   label_key=f'niche19 of the xhs1022 halves {halves} (xhs1011 itself is unlabelled)',
                   town_role='bridge_conditional (only if P0 duplication confirms the halves)',
                   swap_token_section=f"1011_batch{13 if b == 12 else 12}", swap_rule='pair: E2 <-> E1 block',
                   note=f'own token = spv_1011_batch{b}; then TG1/TG2 lose their run_A sections as held-out data; '
                        'not embedded in Phase 1 (deferred)')
        rows.append(row)
    # every swap target must be a T-own section with a trained (training) row
    town = {r['section'] for r in rows}
    for r in rows:
        assert r['swap_token_section'] in town and r['swap_token_section'] != r['section'], r
    return rows


def ref_table(cfg1009, cfg1010, cfg1011, cfg1022, test, val, xhs1022_rows):
    sibling_of_h1 = {}
    for r in xhs1022_rows:
        if r['split'] == 'test' and r['xhs1011_sibling'] and '|' not in r['xhs1011_sibling']:
            sibling_of_h1.setdefault(r['xhs1011_sibling'], []).append(r['section'])
    rows = []

    def base(section, dataset_id, b, name, cfg):
        # REF / MATCH token targets: their rows are fed to other sections, their cells are not embedded
        return {'section': section, **consumer('target', 0), 'dataset_id': dataset_id, 'batch': b,
                'sample_name': name, 'condition': cfg['condition'][name], 'panel': PANEL[dataset_id],
                'tissue': 'skin', 'split': 'train', 'donor': '', 'state': '', 'ref_eligible_for': '',
                'ref_preference': '', 'match_role': '', 'exclusion_reason': '', 'donor_in_testbeds': '',
                'p0_requirements': '', 'note': ''}
    testbed_donors = {'CE3': 'H1 psoriasis (TG2)', 'CE4': 'H1 psoriasis (TG1)', 'CE5': 'H1 psoriasis',
                      'CE6': 'H1 psoriasis', 'BK22': 'H1 TG3 (3D series), T-own xhs1010 batch24',
                      'BK23': 'T-own xhs1010 batch22', 'BK18': 'H2, T-own', 'BK20': 'H2, T-own', 'BK21': 'H2, T-own',
                      'BK27': 'H2, T-own'}
    requirement = ('trained in all 6 token runs; batch_value_ok; index cells within the T-own range (P0 index cells); '
                   'stored batch_value = dictionary value (P0 rows)')
    for b in sorted(cfg1011['batches']):
        section = f'1011_batch{b}'
        if split_of(section, test, val) != 'train':
            continue
        name = cfg1011['batches'][b]
        p = parse_psoriasis(name)
        donor, state = (p['donor'], p['status']) if p else parse_bk_state(name)
        row = base(section, 1011, b, name, cfg1011)
        row.update(donor=donor, state=state, donor_in_testbeds=testbed_donors.get(donor, ''),
                   p0_requirements=requirement)
        if b in (12, 13):
            row['exclusion_reason'] = (f"block of H1 {'TG1' if b == 12 else 'TG2'} and probable source of xhs1022 "
                                       f"{'0/2' if b == 12 else '1/3'} (T-own bridge if P0 confirms)")
            row['ref_eligible_for'] = 'none'
        elif section in sibling_of_h1:
            row['exclusion_reason'] = f"block sibling of held-out H1 section {', '.join(sibling_of_h1[section])}"
            row['ref_eligible_for'] = 'none (fallback only)'
        else:
            row['ref_eligible_for'] = 'all testbeds (outside H1, H2, T-own, Cervilla)'
            row['ref_preference'] = REF_ORDER.index(section) + 1
        row['note'] = 'unlabelled (xhs1011 has no label keys); REF needs no labels'
        rows.append(row)
    for b in sorted(cfg1010['batches']):
        section = f'1010_batch{b}'
        if split_of(section, test, val) != 'train':
            continue
        name = cfg1010['batches'][b]
        donor, state = parse_bk_state(name)
        row = base(section, 1010, b, name, cfg1010)
        row.update(donor=donor, state=state, donor_in_testbeds=testbed_donors.get(donor, ''),
                   ref_eligible_for='H1, H2, Cervilla only (a T-own section: not REF on T-own)',
                   p0_requirements=requirement)
        rows.append(row)
    for b in (20, 21):
        name = cfg1022['batches'][b]
        row = base(f'1022_batch{b}', 1022, b, name, cfg1022)
        row.update(donor=f'unknown ({name})', state='healthy',
                   ref_eligible_for='H2, Cervilla only (same dataset as H1; a T-own section)',
                   p0_requirements=requirement,
                   note='the verdict named 1022_batch20/21 as REF candidates; kept as a sensitivity REF only')
        rows.append(row)
    for a, b_section, donor in TOWN_PAIRS:
        b = int(b_section.split('batch')[1])
        name = cfg1009['batches'][b]
        p = parse_skin256(name)
        row = base(b_section, 1009, b, name, cfg1009)
        users = [d for d, target in MATCH_CYCLE.items() if target == donor]
        row.update(donor=p['donor'], state=f"healthy (FO-{p['fo']})", ref_eligible_for='MATCH only',
                   match_role=f"MATCH_256 for the H2 256-panel sections of donor {', '.join(users)}",
                   donor_in_testbeds=testbed_donors.get(p['donor'], ''), p0_requirements=requirement,
                   note='the only trained 256-panel rows (all healthy FO-2, all T-own pair members)')
        rows.append(row)
    return rows


def label_key_table(cfgs):
    notes = {1000: 'Prime 5K; H2 (held out), T-own primary (training); benchmark batches 11/19/32 excluded',
             1009: '256-gene skin panel; H2 (held out), T-own pairs (training FO-2 sections)',
             1010: ('5K, 2nd round; label set niche12 differs from NICHE_NAMES; T-own secondary; batch20 = BK22 LB; '
                    'silver folder named xhs1010-27b_1p by the yaml experiment name, xhs1010-26b_1p in the corpus '
                    'list (search both)'),
             1011: '5K, 3rd round; unlabelled; REF candidates; 12/13 = sources of xhs1022 0-3 (P0)',
             1022: '5K validation + psoriasis + 3D; H1; corpus folders xhs1022-1/-2/-3-55b_1p'}
    rows = []
    for dataset_id, cfg in cfgs.items():
        km = cfg['key_mappings']
        rows.append({'dataset_id': dataset_id, 'dataset_name': DATASETS[dataset_id],
                     'silver_folder_from_yaml': f"{cfg['data_directory']}/silver/{cfg['experiment_name']}",
                     'niche_key': 'niche_type' if 'niche_type' in km else '',
                     'niche_source_column': km.get('niche_type', ''),
                     'cell_type_key': 'cell_type' if 'cell_type' in km else '',
                     'cell_type_source_column': km.get('cell_type', ''),
                     'other_mapped_keys': ','.join(f'{k}<-{v} (not applied: harmonize_bronze_to_silver.py maps only '
                                                   f'cell_type and niche_type; {v} stays in obs)' for k, v in km.items()
                                                   if k not in ('niche_type', 'cell_type')),
                     'sample_column': cfg['batch_key'], 'panel': PANEL[dataset_id],
                     'n_batches': len(cfg['batches']), 'yaml': cfg['yaml'], 'note': notes[dataset_id]})
    return rows


def write_tsv(path, rows):
    columns = list(rows[0].keys())
    with open(path, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        for row in rows:
            assert list(row.keys()) == columns, (path, row)
            for value in row.values():
                assert '\t' not in str(value) and '\n' not in str(value), (path, value)
            writer.writerow(row)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--repo_root', required=True,
                        help='terra-reproducibility checkout (config/bronze_to_silver, analysis/data_preparation).')
    parser.add_argument('--output_folder_path', required=True,
                        help='Folder the five tables are written to (metatoken_testbeds).')
    args = parser.parse_args(argv)
    root = Path(args.repo_root)
    out = Path(args.output_folder_path)
    out.mkdir(parents=True, exist_ok=True)
    test, val = load_heldout(root)
    cfgs = {d: load_yaml(root, d) for d in DATASETS}
    blocks = block_index(cfgs)
    x22 = xhs1022_table(cfgs[1022], cfgs[1011], test, val, blocks)
    tables = {
        'xhs1022_sections.tsv': x22,
        'h2_sections.tsv': h2_table(cfgs[1000], cfgs[1009], test, val, blocks),
        'town_sections.tsv': town_table(cfgs[1000], cfgs[1009], cfgs[1010], cfgs[1011], cfgs[1022], test, val),
        'ref_candidates.tsv': ref_table(cfgs[1009], cfgs[1010], cfgs[1011], cfgs[1022], test, val, x22),
        'dataset_label_keys.tsv': label_key_table(cfgs),
    }
    for name, rows in tables.items():
        write_tsv(out / name, rows)
        print(f'{name}: {len(rows)} rows')
    # Consistency checks of the definitions
    h2 = tables['h2_sections.tsv']
    assert sorted(r['batch'] for r in h2 if r['dataset_id'] == 1000) == [0, 2, 3, 6, 15, 16, 22, 27, 28, 29, 30, 36,
                                                                           37]
    assert sorted(r['batch'] for r in h2 if r['dataset_id'] == 1009) == [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14]
    town = tables['town_sections.tsv']
    assert sum(r['dataset_id'] == 1000 for r in town) == 23 and sum(r['dataset_id'] == 1009 for r in town) == 4
    assert sum(r['dataset_id'] == 1010 for r in town) == 7
    for a, b, donor in TOWN_PAIRS:
        ra = [r for r in town if r['section'] == a][0]
        rb = [r for r in town if r['section'] == b][0]
        assert ra['donor'] == rb['donor'] == donor and 'Non-lesional' in ra['state'] and rb['condition'] == 'healthy'
    by_section = {r['section']: r for r in town}
    targets = [r['swap_token_section'] for r in town]
    assert len(set(targets)) == len(targets), 'SWAP is not a permutation'
    for r in town:
        t = by_section[r['swap_token_section']]
        if r['swap_rule'].startswith('derangement: other donor and other state'):
            assert r['donor'] != t['donor'] and r['state'] != t['state'], (r['section'], t['section'])
        elif r['swap_rule'].startswith('derangement'):
            assert r['donor'] != t['donor'], (r['section'], t['section'])
        else:
            assert by_section[t['swap_token_section']]['section'] == r['section'], 'pairs exchange'
    labelled_h1 = [r for r in x22 if r['tech_group'] or r['h1_role'].startswith('descriptive')]
    assert len(labelled_h1) == 36 and all(r['split'] == 'test' for r in labelled_h1)
    # Registered roles, caps and contrasts (spec section 4)
    by = {r['section']: r for r in x22}

    def roles(rows_, **want):
        return sorted((r['section'] for r in rows_ if all(r[k] == v for k, v in want.items())),
                      key=lambda s: (int(s.split('_')[0]), int(s.split('batch')[1])))
    assert roles(x22, role='secondary', embed_cap=CAP_SCORED) == [f'1022_batch{b}' for b in (0, 1, 2, 3, 14, 15)]
    assert all(by[f'1022_batch{b}']['in_contrasts'] == 'xhs1022_tg1' for b in (0, 2, 15))
    assert all(by[f'1022_batch{b}']['in_contrasts'] == 'xhs1022_tg2' for b in (1, 3, 14))
    assert [by[f'1022_batch{b}']['tech_batch'] for b in (0, 2, 15, 1, 3, 14)] == ['run_A'] * 2 + ['run_B'] + [
        'run_A'] * 2 + ['run_B']
    assert roles(x22, role='reference', embed_cap=CAP_OTHER) == [f'1022_batch{b}' for b in range(22, 38)]
    assert all(by[f'1022_batch{b}']['tech_batch'] == f'1022_batch{b}'
               and by[f'1022_batch{b}']['in_contrasts'] == TG_CONTRAST['TG3' if b in TG3 else 'TG4']
               for b in range(22, 38))
    assert roles(x22, role='descriptive', embed_cap=CAP_OTHER) == [f'1022_batch{b}' for b in
                                                                   list(range(4, 14)) + list(range(16, 20))]
    assert roles(x22, role='excluded', embed_cap=0) == [f'1022_batch{b}' for b in [20, 21] + list(range(38, 55))]
    assert roles(h2, role='primary', embed_cap=CAP_SCORED, in_contrasts=H2_CONTRASTS) == sorted(
        [f'1000_batch{b}' for b in H2_PRIMARY_1000] + [f'1009_batch{b}' for b in (0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                                                                                    13, 14)],
        key=lambda s: (int(s.split('_')[0]), int(s.split('batch')[1])))
    assert roles(h2, role='descriptive', embed_cap=0) == [f'1000_batch{b}' for b in (22, 27, 28, 29, 30, 36, 37)]
    pair_sections = sorted([s for a, b, _ in TOWN_PAIRS for s in (a, b)],
                           key=lambda s: (int(s.split('_')[0]), int(s.split('batch')[1])))
    assert roles(town, role='pair', embed_cap=CAP_SCORED, in_contrasts='town_pairs') == pair_sections
    assert len(roles(town, role='primary', embed_cap=CAP_OTHER)) == 19 and all(
        s.startswith('1000_') for s in roles(town, role='primary'))
    assert roles(town, role='secondary', embed_cap=CAP_OTHER) == [f'1010_batch{b}' for b in (2, 3, 6, 11, 18, 22,
                                                                                              24)] + [
        '1022_batch20', '1022_batch21']
    assert roles(town, role='excluded', embed_cap=0) == ['1011_batch12', '1011_batch13']
    assert all(r['role'] == 'target' and r['embed_cap'] == 0 for r in tables['ref_candidates.tsv'])
    print('checks passed')


if __name__ == '__main__':
    sys.exit(main())

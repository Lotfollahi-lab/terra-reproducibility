"""
Offline tests of the inference side of the metatoken integration test (FARM_metatoken.md): metatoken_modes.py (the
special_value_embed hook, the lookups, the trainedness rules), metatoken_cellsets.py (the cell-set builder),
embed_metatoken_modes.py (the embedding job, end to end), metatoken_testbeds/build_section_tables.py (the committed
tables), metatoken_farm_checks.py (on miniature farm trees), submit_metatoken_embeddings.sh and the two .lsf scripts
(with stand-ins for bsub and bjobs), and the one-line commands of FARM_metatoken.md (their form and order; the checks
and readers among them on stand-ins of the farm folders and LSF commands).

TERRA's real infer() runs on CPU on a tiny fixture that metatoken_fixture.py builds with TERRA's own code (the corpus0p1
layout in miniature: 9 run folders trained 3 epochs with TERRA's train(), a corpus with training and held-out sections,
the training subset and its composition table, and a Cervilla-like dataset in borrowed, untrained held-out slots).
Needs TERRA f025864e on PYTHONPATH (the eval code), torch, datasets, anndata, scanpy, pyarrow and pyyaml; no GPU (the
device name is stubbed). Results are fp32 on CPU and are not compared with farm numbers.

Usage: PYTHONPATH=<TERRA f025864e>/src python test_metatoken_inference.py [--scratch DIR]
(a new temporary folder is made inside DIR; nothing is deleted)
"""

import argparse
import ast
import contextlib
import copy
import csv
import hashlib
import io
import json
import logging
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
TESTBEDS = HERE / 'metatoken_testbeds'
sys.path.insert(0, str(HERE))
import metatoken_cellsets as mc  # noqa: E402
import metatoken_modes as mm  # noqa: E402

N_PASS = 0
LOG = None
COMMIT = 'f025864ed030338767e6261f46f663baf6355010'
GPU = 'NVIDIAL40S'
NEW_FILES = ['metatoken_modes.py', 'metatoken_cellsets.py', 'embed_metatoken_modes.py', 'metatoken_farm_checks.py',
             'metatoken_fixture.py', 'test_metatoken_inference.py', 'metatoken_testbeds/build_section_tables.py']
SHELL_FILES = ['build_metatoken_cellsets.lsf', 'embed_metatoken_modes.lsf', 'submit_metatoken_embeddings.sh',
               'metatoken_integration.env', 'read_cervilla_prep.sh']
SUBSET_SPLIT = 'mi_fixture_corpus_precomputed_split_train_sub50pct.pkl'
COMPOSITION = 'mi_fixture_corpus_subsample_train_sub50pct_composition.tsv'
TABLES = ['xhs1022_sections.tsv', 'h2_sections.tsv', 'town_sections.tsv', 'ref_candidates.tsv',
          'dataset_label_keys.tsv']
ENTRY_POINTS = ['metatoken_cellsets.py', 'embed_metatoken_modes.py', 'metatoken_farm_checks.py', 'metatoken_fixture.py',
                'metatoken_testbeds/build_section_tables.py']


def check(condition, message):
    global N_PASS
    if not condition:
        raise AssertionError(f'FAIL {message} (log: {LOG.name if LOG else "-"})')
    N_PASS += 1
    print(f'PASS {message}', flush=True)


def raises(function, exception, text=''):
    try:
        function()
    except exception as error:
        return text in str(error)
    return False


def call(function, *args, **kwargs):
    """Run an in-process main() with its output captured (and appended to the test log): (result, output)."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        try:
            result = function(*args, **kwargs)
        finally:
            logging.basicConfig(level=logging.WARNING, stream=LOG, force=True)
    LOG.write(buffer.getvalue())
    LOG.flush()
    return result, buffer.getvalue()


def snapshot(folder: Path) -> dict:
    """path -> (size, mtime_ns) of every file under `folder` (links not followed)."""
    out = {}
    for path in sorted(Path(folder).rglob('*')):
        if path.is_file() and not path.is_symlink():
            stat = path.stat()
            out[str(path)] = (stat.st_size, stat.st_mtime_ns)
    return out


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def embed_lsf_resources() -> dict:
    """The #BSUB resources of embed_metatoken_modes.lsf, under the names of the EMBED_* values that override them."""
    bsub = dict(re.findall(r'^#BSUB -([qGnMW]) (\S+)', (HERE / 'embed_metatoken_modes.lsf').read_text(), flags=re.M))
    return {'EMBED_QUEUE': bsub['q'], 'EMBED_GROUP': bsub['G'], 'EMBED_CORES': bsub['n'], 'EMBED_MEMORY': bsub['M'],
            'EMBED_RUN_LIMIT': bsub['W']}


def embed_defaults(name: str) -> dict:
    """The EMBED_* defaults of a shell file, from its EMBED_X="${EMBED_X:-default}" assignments."""
    return dict(re.findall(r'(EMBED_[A-Z_]+)="\$\{\1:-([^}"]*)\}"', (HERE / name).read_text()))


def resource_words(memory=None, run_limit=None) -> list:
    """The bsub resource arguments of submit_metatoken_embeddings.sh: the .lsf's, with memory / run limit if given."""
    lsf = embed_lsf_resources()
    memory = memory or lsf['EMBED_MEMORY']
    return ['-q', lsf['EMBED_QUEUE'], '-G', lsf['EMBED_GROUP'], '-n', lsf['EMBED_CORES'], '-M', memory, '-R',
            f'select[mem>{memory}] rusage[mem={memory}] span[hosts=1]', '-W', run_limit or lsf['EMBED_RUN_LIMIT']]


def shell_words(words) -> str:
    """Words as the DRY_RUN line prints them (a word with spaces in double quotes)."""
    return ' '.join(f'"{word}"' if ' ' in word else word for word in words)


def batch_form(is_line: str, name: str) -> str:
    """The batch form of a runbook `bsub -Is` line (FARM_metatoken.md, Batch forms): -Is dropped, the log folder made
    and -J mtk_<name> with its -o / -e logs added; steps 10-12 ran these (calibration 338851, verdicts 532580 and
    573140, figure 573276)."""
    logs = '../../logs/inference/metatoken_integration'
    head, tail = is_line.split('bsub -Is ', 1) if 'bsub -Is ' in is_line else (is_line, '')
    return head + f'mkdir -p {logs} && bsub ' + tail.replace(
        ' bash -c ', f' -J mtk_{name} -o {logs}/{name}_%J.out -e {logs}/{name}_%J.err bash -c ', 1)


def dry_run(line: str) -> str:
    """A gated metric line as its dry run: DRY_RUN=1 in front of the submit script, the code check still first."""
    return line.replace(' && bash submit_metatoken_metrics.sh ', ' && DRY_RUN=1 bash submit_metatoken_metrics.sh ', 1)


# ------------------------------------------------------------------------------------------------- unit checks

def test_scripts():
    for name in NEW_FILES:
        ast.parse((HERE / name).read_text(), feature_version=(3, 10))
    check(True, 'Python 3.10 grammar of the new Python files')
    for name in SHELL_FILES:
        result = subprocess.run(['bash', '-n', str(HERE / name)], capture_output=True, text=True)
        check(result.returncode == 0, f'bash -n {name}')
    import yaml
    registry = yaml.safe_load((TESTBEDS / 'registry.yaml').read_text())
    check(registry['format'] == 'terra_metatoken_registry_v1' and registry['status'] == 'calibrated'
          and registry['r1'] and registry['r1']['ref_list']
          and registry['r2']['calibration_sha256'] == R2_CALIBRATION_SHA256 and registry['r2']['gate'] == R2_GATE
          and registry['r2']['seeds_decision'] == R2_SEEDS_DECISION and registry['r2']['gate_override'] is None
          and list(registry['r2']) == R2_KEYS,
          'the committed registry is the R2 registration (status calibrated, r1 filled, r2 with the calibration sha256 '
          'of farm22 job 338851, its printed gate and seeds decision, no gate override, and exactly the keys '
          f'{R2_KEYS}: no post_reading_registration)')
    # R2 changes only status and r2: the registry rules that the calibration pinned (registry_rules_sha256 of
    # summarize_metatoken_integration.py on the registry as its stages load it; in a subprocess, so that the summary's
    # numba / jax settings stay out of this process) are those of R1
    result = subprocess.run([sys.executable, '-B', '-c', 'import sys; import summarize_metatoken_integration as smi; '
                             'print(smi.registry_rules_sha256(smi.load_registry(sys.argv[1])))',
                             str(TESTBEDS / 'registry.yaml')], cwd=HERE, capture_output=True, text=True)
    LOG.write(f'--- registry_rules_sha256 (exit {result.returncode})\n{result.stdout}{result.stderr}')
    check(result.returncode == 0 and result.stdout.strip() == R2_REGISTRY_RULES_SHA256,
          f"registry_rules_sha256 of the committed registry is the calibration's pin {R2_REGISTRY_RULES_SHA256[:8]} "
          '(R2 changed only status and r2)')
    check(registry['runs']['seeds'] == [1000, 2000, 3000] and registry['runs']['base_seeds'] == [1000, 2000, 3000]
          and registry['runs']['arms'] == {'A0': 'no_metatk', 'A1': 'base', 'A2': 'metatoken_dropout'}
          and registry['inference']['terra_commit'] == COMMIT and registry['inference']['batch_size'] == 128
          and registry['inference']['check_rows'] == 2048 and registry['inference']['gpu_model'] == GPU
          and registry['selection'] == {'key_seed': 0, 'key_person': 'terra-mtk-cells', 'cap_scored': 1000,
                                        'cap_other': 250},
          'registry runs, inference and selection constants (inference.gpu_model pinned at R1)')
    check(registry['claims']['X']['primary_contrast'] == 'cervilla_cosmx_vs_mt'
          and registry['claims']['P']['primary_contrast'] == 'h2_5k_vs_256'
          and registry['modes']['1a']['check'] == {'MONCHECK': 'h2'}
          and registry['modes']['1b']['check'] == {'IDCHECK': 'town'},
          'registry claims and the checks of the phases')
    env = (HERE / 'metatoken_integration.env').read_text()
    gpu_lines = re.findall(r'^GPU_MODEL="([^"]*)"', env, flags=re.M)
    check(gpu_lines == [registry['inference']['gpu_model']] == [registry['r1']['gpu_model']] == [GPU]
          and f'EXPECTED_TERRA_COMMIT="{COMMIT}"' in env and 'terra_f025864e/src' in env
          and 'corpus_sub0p1pct.env' in env,
          f'the env file: GPU_MODEL {gpu_lines} = registry inference.gpu_model = r1.gpu_model (R1), the eval TERRA '
          'export and its commit')
    # The embedding jobs' resources are in three places that must agree (the submit line overrides the #BSUB lines)
    lsf = embed_lsf_resources()
    memory = lsf['EMBED_MEMORY']
    check(embed_defaults('metatoken_integration.env') == embed_defaults('submit_metatoken_embeddings.sh') == lsf
          and f'#BSUB -R "select[mem>{memory}] rusage[mem={memory}] span[hosts=1]"'
          in (HERE / 'embed_metatoken_modes.lsf').read_text(),
          f'the EMBED_* defaults of the env file and the submit script are the #BSUB values of the embed .lsf: {lsf}')
    # The runbook's commands are pasted as they are: one line each, single spaces, the shared checkout only fetched
    farm = (HERE / 'FARM_metatoken.md').read_text()
    commands = re.findall(r'```bash\n(.*?)```', farm, flags=re.S)
    prefix = 'cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && '
    check(commands and all(c.count('\n') == 1 and c.startswith(prefix) and '  ' not in c for c in commands)
          and all(subprocess.run(['bash', '-n', '-c', c], capture_output=True).returncode == 0 for c in commands),
          f'FARM_metatoken.md: its {len(commands)} commands are one line each, single spaces, cd + git fetch first, '
          'and parse (bash -n)')
    # metatoken_r2_code.sha1 (R2): the sha1 of the metric and summary code at R1 (R2_CODE_SHA1, with the decision
    # rule and the summary that the calibration pinned: rule_sha1, summary_sha1), which steps 11-12 check the export
    # against (sha1sum -c, from the export root) before the Phase 1a / 1b metric jobs and the verdict
    listed = [re.fullmatch(r'([0-9a-f]{40})  (analysis/\S+)', line)
              for line in (HERE / 'metatoken_r2_code.sha1').read_text().splitlines()]
    code_sha1 = {m.group(2): m.group(1) for m in listed if m}
    check(listed and all(listed) and len(code_sha1) == len(listed) and code_sha1 == R2_CODE_SHA1
          and all((REPO_ROOT / path).is_file() and hashlib.sha1((REPO_ROOT / path).read_bytes()).hexdigest() == sha1
                  for path, sha1 in code_sha1.items())
          and R2_CODE_SHA1['analysis/inference/metatoken_decision.py'] == R2_RULE_SHA1
          and R2_CODE_SHA1['analysis/inference/summarize_metatoken_integration.py'] == R2_SUMMARY_SHA1,
          f'metatoken_r2_code.sha1: its {len(listed)} lines (sha1sum format, paths from the repository root) are the '
          f'{len(R2_CODE_SHA1)} (path, sha1) pairs of the metric and summary code at R1 (the decision rule and the '
          'summary those of the calibration) and match the files of this tree')
    export = 'cd /nfs/team361/sb75/review_exports/metatoken_integration && '
    code_check = 'sha1sum -c --strict --quiet analysis/inference/metatoken_r2_code.sha1 && cd analysis/inference && '
    inference = 'cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/inference && '
    preamble = farm.split('\n## 0. ', 1)[0]
    commands_0 = re.findall(r'```bash\n(.*?)```', preamble, flags=re.S)
    check(len(commands_0) == 1
          and commands_0[0].startswith(f"{prefix}S=$(env | grep -E '^(CONTRASTS|EXTRA_ARGS|DRY_RUN|")
          and 'unset them before submitting' in commands_0[0],
          'FARM_metatoken.md, before step 0: one environment check for every submission (CONTRASTS, EXTRA_ARGS, '
          'DRY_RUN, thread and JIT variables)')
    step_10 = farm.split('\n## 10. ', 1)[1].split('\n## ', 1)[0]
    commands_10 = re.findall(r'```bash\n(.*?)```', step_10, flags=re.S)
    check(len(commands_10) == 4
          and commands_10[0] == f'{prefix}{inference}bash submit_metatoken_metrics.sh metatoken_integration.env a0\n'
          and commands_10[1].startswith(f'{prefix}{inference}bsub -Is ') and " --stage calibrate'" in commands_10[1]
          and commands_10[2] == batch_form(commands_10[1], 'calibrate')
          and commands_10[3].startswith(f'{prefix}N=calibrate && '),
          'FARM_metatoken.md step 10: the A0 metric jobs, the calibration (-Is), its batch form (the same line without '
          '-Is, with the log folder made and -J mtk_calibrate -o/-e logs) and its log reader')
    step_11 = farm.split('\n## 11. ', 1)[1].split('\n## ', 1)[0]
    commands_11 = re.findall(r'```bash\n(.*?)```', step_11, flags=re.S)
    submit_1a = f'{prefix}{export}{code_check}bash submit_metatoken_metrics.sh metatoken_integration.env 1a\n'
    check(len(commands_11) == 12
          and commands_11[0] == f'{prefix}{export}sha1sum -c --strict analysis/inference/metatoken_r2_code.sha1\n'
          and 'print(m.package_versions(), ' in commands_11[1]
          and commands_11[2] == submit_1a
          and commands_11[3].startswith(f'{prefix}D=') and '/metrics_*.out' in commands_11[3]
          and commands_11[4] == dry_run(submit_1a)
          and 'bhist -l' in commands_11[5] and 'badmin showconf mbd' in commands_11[5] and 'bmod' not in commands_11[5]
          and commands_11[6].startswith(f'{prefix}J=558869 && if ! bjobs -noheader -o "stat job_name" $J 2>/dev/null | '
                                        'grep -q -E "^RUN +mtk_metrics_"; then ')
          and 'elif echo "$O" | grep -q -i -E "LSB_MOD_ALL_JOBS *= *Y"; then bmod -W 12:00 $J ' in commands_11[6]
          and 'complete_*.json' in commands_11[7]
          and 'per-file:' in commands_11[8] and 'complete_*.json' not in commands_11[8]
          and commands_11[9].startswith(f'{prefix}{export}{code_check}bsub -Is ')
          and commands_11[9].endswith(" --stage verdict'\n")
          and commands_11[10] == batch_form(commands_11[9], 'verdict')
          and commands_11[11].startswith(f'{prefix}N=verdict && ')
          and commands_10[3] == commands_11[11].replace('N=verdict ', 'N=calibrate ', 1),
          'FARM_metatoken.md step 11: the check of metatoken_r2_code.sha1 (from the export root), the package '
          'versions, the Phase 1a metric jobs, after a stopped job the metric-log reader, the dry run of the gated '
          'line, the slow-job checks and the optional bmod (only for a running mtk_metrics job), then the record check '
          'of the markers, the per-file count, the verdict (-Is), its batch form and its batch-log reader (that of the '
          'calibration in step 10 is the same line with N=calibrate); the metric and verdict lines run only if the '
          'code check passes')
    step_12 = farm.split('\n## 12. ', 1)[1].split('\n## ', 1)[0]
    commands_12 = re.findall(r'```bash\n(.*?)```', step_12, flags=re.S)
    text_12 = ' '.join(step_12.split())
    submit_1b = f'{prefix}{export}{code_check}bash submit_metatoken_metrics.sh metatoken_integration.env 1b\n'
    plots = [i for i, c in enumerate(commands_12) if 'plot_metatoken_integration.py --mi_root' in c]
    gated = [c for c in commands
             if 'submit_metatoken_metrics.sh metatoken_integration.env 1' in c or '--stage verdict' in c]
    check(len(commands_12) == 10
          and commands_12[0]
          == f'{prefix}{inference}DRY_RUN=1 bash submit_metatoken_embeddings.sh metatoken_integration.env 1b\n'
          and 'sha256sum $MANIFEST_FILE_PATHS metatoken_integration_baselines.py metatoken_integration_baselines.lsf '
          'plot_metatoken_integration.py' in commands_12[1]
          and commands_12[2] == submit_1b and commands_12[3] == dry_run(submit_1b)
          and 'metatoken_integration_records/step11_summary_2026-12-23' in commands_12[4] and 'cp -a' in commands_12[4]
          and 'verdict_lock.json' in commands_12[5] and 'new_reading' in commands_12[5]
          and plots == [6, 7] and commands_12[6].startswith(f'{prefix}{inference}bsub -Is ')
          and commands_12[7] == batch_form(commands_12[6], 'figure')
          and commands_12[8] == commands_11[11].replace('N=verdict ', 'N=figure ', 1)
          and commands_12[9].endswith(' < metatoken_integration_baselines.lsf\n')
          and 'the versions line of step 11 again' in text_12 and 'the record check of step 11 again' in text_12
          and 'the verdict line of step 11 again (it checks the code first;' in text_12
          and text_12.index('step11_summary_2026-12-23') < text_12.index('the verdict line of step 11 again')
          < text_12.index(commands_12[5].strip()) < text_12.index(commands_12[6].strip())
          and 'submit_metatoken_metrics.sh metatoken_integration.env 1b`' not in step_12
          and len(gated) == 6 and all(f'{export}{code_check}' in c for c in gated),
          'FARM_metatoken.md step 12: the Phase 1b embeddings, the record of the unpinned inputs, the Phase 1b metric '
          'jobs behind the code check and their dry run, the kept step-11 summary before the verdict line of step 11, '
          'the lock checks after it and the figure after them, the figure (-Is), its batch form and batch-log reader '
          '(the verdict\'s with N=figure), the baselines; the 6 Phase 1a / 1b metric and verdict lines of the runbook '
          '(with the dry runs and the batch verdict) run the code check first')
    step_9 = farm.split('\n## 9. ', 1)[1].split('\n## ', 1)[0]
    check(any(c.endswith(' && EMBED_MEMORY=128G bash submit_metatoken_embeddings.sh metatoken_integration.env 1a\n')
              for c in re.findall(r'```bash\n(.*?)```', step_9, flags=re.S)) and 'TERM_RUNLIMIT' in step_9
          and 'EMBED_RUN_LIMIT=12:00' in step_9,
          'FARM_metatoken.md step 9: the resubmission line after TERM_MEMLIMIT (EMBED_MEMORY=128G; EMBED_RUN_LIMIT)')


def test_help():
    """--help of every entry point: argparse %-formats each help string, so a bare % (the '0.1 %' of
    metatoken_cellsets.py --subset_split_file_path) made --help raise ValueError."""
    found = [name for name in NEW_FILES
             if name != 'test_metatoken_inference.py' and "if __name__ == '__main__':" in (HERE / name).read_text()]
    check(sorted(found) == sorted(ENTRY_POINTS), f'the entry points of the new files are {ENTRY_POINTS}')
    for name in ENTRY_POINTS:
        result = subprocess.run([sys.executable, '-B', str(HERE / name), '--help'], capture_output=True, text=True)
        LOG.write(f'--- {name} --help (exit {result.returncode})\n{result.stdout}{result.stderr}')
        text = ' '.join(result.stdout.split())
        check(result.returncode == 0 and text.startswith(f'usage: {Path(name).name} [-h]')
              and (name != 'metatoken_cellsets.py' or 'The 0.1 % training subset split' in text),
              f'{name} --help exits 0 and prints its usage'
              + (' (with the "0.1 %" of --subset_split_file_path)' if name == 'metatoken_cellsets.py' else ''))


def test_runbook_job_check(root: Path):
    """FARM_metatoken.md step 9: after a submission, bjobs -l of the newest embedding job shows whether LSF took the
    resources of the bsub line (they override the #BSUB lines of embed_metatoken_modes.lsf, as IBM documents; not yet
    seen on tiger). The runbook line runs here against a stand-in bjobs."""
    step_9 = (HERE / 'FARM_metatoken.md').read_text().split('\n## 9. ', 1)[1].split('\n## ', 1)[0]
    prefix = 'cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && '
    lines = [c for c in re.findall(r'```bash\n(.*?)```', step_9, flags=re.S) if 'bjobs -l' in c]
    memory = embed_lsf_resources()['EMBED_MEMORY']
    text = ' '.join(step_9.split())
    check(len(lines) == 1 and lines[0].startswith(prefix)
          and f'`Requested Resources <select[mem>{memory}] rusage[mem={memory}] span[hosts=1]>`' in text
          and '`RUNLIMIT`' in text and '`MEMLIMIT`' in text and '`MEMLIMIT` 128 G' in text,
          f'FARM_metatoken.md step 9: a bjobs -l line checks the resources LSF took (Requested Resources of the .lsf '
          f'values ({memory}), RUNLIMIT, MEMLIMIT; 128 G after the resubmission)')
    folder = (root / 'runbook_bjobs').resolve()
    (folder / 'bin').mkdir(parents=True)
    (folder / 'bin' / 'bjobs').write_text(
        '#!/bin/bash\n'
        '{ printf "%s|" "$@"; echo; } >> "$FAKE_BJOBS_CALLS"\n'
        'if [ "$1" = -l ]; then echo "bjobs -l of job $2"; exit 0; fi\n'
        'if [ -s "$FAKE_BJOBS_IDS" ]; then cat "$FAKE_BJOBS_IDS"; else echo "No unfinished job found" >&2; fi\n')
    (folder / 'bin' / 'bjobs').chmod(0o755)
    (folder / 'mtk_embed_glob_bait').write_text('')  # an unquoted mtk_embed_* would expand to this file's name
    calls, ids = folder / 'calls.txt', folder / 'ids.txt'
    env = {**os.environ, 'PATH': f"{folder / 'bin'}:{os.environ['PATH']}", 'FAKE_BJOBS_CALLS': str(calls),
           'FAKE_BJOBS_IDS': str(ids)}
    outputs = []
    for listing in ('977    \n1203   \n98     \n', ''):  # bjobs -o jobid pads the column
        ids.write_text(listing)
        calls.write_text('')
        result = subprocess.run(['bash', '-c', lines[0][len(prefix):] if lines else 'false'], cwd=folder, env=env,
                                capture_output=True, text=True)
        LOG.write(f'--- step 9 bjobs line on {listing!r}\n{result.stdout}{result.stderr}')
        outputs.append((result.returncode, result.stdout.strip(), calls.read_text().splitlines()))
    check(outputs == [(0, 'bjobs -l of job 1203', ['-o|jobid|-noheader|-J|mtk_embed_*|', '-l|1203|']),
                      (0, 'no unfinished mtk_embed job', ['-o|jobid|-noheader|-J|mtk_embed_*|'])],
          'FARM_metatoken.md step 9: the bjobs line shows bjobs -l of the newest unfinished mtk_embed_* job (the '
          'largest id; the pattern quoted), or says that there is none')


def test_runbook_r2_lines(root: Path):
    """FARM_metatoken.md steps 11-12 (R2): the lines that check the export's code against metatoken_r2_code.sha1, the
    shared venv's package versions and the code and versions records of the metric jobs' completion markers run here,
    on stand-ins of the export, its env file and the venv (this Python)."""
    farm = (HERE / 'FARM_metatoken.md').read_text()
    step_11 = farm.split('\n## 11. ', 1)[1].split('\n## ', 1)[0]
    step_12 = farm.split('\n## 12. ', 1)[1].split('\n## ', 1)[0]
    text_11, text_12 = ' '.join(step_11.split()), ' '.join(step_12.split())
    commands = re.findall(r'```bash\n(.*?)```', step_11, flags=re.S)
    prefix = 'cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && '
    inference = 'cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/inference && '

    def runnable(word):
        found = [c for c in commands if word in c]
        return found[0][len(prefix + inference):] if len(found) == 1 and found[0].startswith(prefix + inference) \
            else 'false'
    folder = (root / 'runbook_r2').resolve()
    (folder / 'venv' / 'bin').mkdir(parents=True)
    (folder / 'venv' / 'bin' / 'python').write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')
    (folder / 'venv' / 'bin' / 'python').chmod(0o755)
    mi = folder / 'mi'
    (folder / 'metatoken_integration.env').write_text(f'ENV_PATH="{folder / "venv"}"\nMI_ROOT="{mi}"\n')
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join([str(HERE)] + [p for p in [os.environ.get('PYTHONPATH')] if p])}
    # The package versions: those that the metric files record (metatoken_integration_metrics.package_versions, in
    # its order) and scanpy, which the metric code imports
    result = subprocess.run(['bash', '-c', runnable('package_versions()')], cwd=folder, env=env, capture_output=True,
                            text=True)
    LOG.write(f'--- step 11 versions line (exit {result.returncode})\n{result.stdout}{result.stderr}')
    printed = re.fullmatch(r'(\{.*\}) scanpy (\S+)\n', result.stdout)
    versions = ast.literal_eval(printed.group(1)) if printed else {}
    check(result.returncode == 0 and printed and list(versions) == list(R2_A0_VERSIONS)
          and f'`{R2_A0_VERSIONS} scanpy {R2_FARM_SCANPY}`' in text_11,
          f'FARM_metatoken.md step 11: the versions line prints the versions of the {len(R2_A0_VERSIONS)} packages '
          f'that the metric files record and of scanpy ({result.stdout.strip()}); its Expected is the versions record '
          f'of the A0 metric files and scanpy {R2_FARM_SCANPY}')
    # The record check: one line per distinct (code without the commit, versions) record of the completion markers
    # MI_ROOT/metrics/<run id>/complete_<stage>.json; exit code 1 unless there is exactly one
    code = {Path(path).name: R2_CODE_SHA1[path] for path in ('analysis/inference/metatoken_integration_metrics.py',
                                                             'analysis/inference/metatoken_metrics_core.py')}
    record = json.dumps([code, R2_A0_VERSIONS], sort_keys=True)
    other_versions = dict(R2_A0_VERSIONS, harmonypy='0.0.11')
    other = json.dumps([code, other_versions], sort_keys=True)

    def marker(run_id, stage, commit, versions):
        path = mi / 'metrics' / run_id / f'complete_{stage}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'format': 'stand-in', 'stage': stage, 'code': {'repro_commit': commit, **code},
                                    'versions': versions, 'files': ['neighborhood.pca50.json']}))
        (path.parent / 'neighborhood.pca50.json').write_text(json.dumps({'code': {}, 'versions': {}}))
    outputs = []
    for case in ('no markers', 'one record', 'two records'):
        if case == 'one record':
            marker('no_metatk_rep1', 'a0', 'a' * 40, R2_A0_VERSIONS)
            marker('base_rep1', '1a', 'b' * 40, R2_A0_VERSIONS)
            marker('base_rep1', '1b', 'c' * 40, R2_A0_VERSIONS)
        if case == 'two records':
            marker('metatoken_dropout_rep1', '1a', 'b' * 40, other_versions)
        result = subprocess.run(['bash', '-c', runnable('complete_*.json')], cwd=folder, env=env, capture_output=True,
                                text=True)
        LOG.write(f'--- step 11 record check, {case} (exit {result.returncode})\n{result.stdout}{result.stderr}')
        outputs.append((result.returncode, result.stdout.splitlines()))
    two = [f'{n} {r}' for r, n in sorted({record: 3, other: 1}.items())]
    check(outputs == [(1, []), (0, [f'3 {record}']), (1, two)]
          and f'`9 {record}`' in text_11 and 'the same line with 15' in text_12,
          'FARM_metatoken.md steps 11-12: the record check prints one line per distinct code (without the commit) and '
          'versions record of the completion markers and exits 1 unless there is exactly one; its Expected is the A0 '
          'record (9 markers after step 11, 15 after step 12)')
    # The code check that the Phase 1a / 1b metric lines and the verdict line run first (from the export root): the
    # listed files pass; a changed or missing file, a malformed line (--strict) or a missing list stop the line
    export = folder / 'export'
    for path in R2_CODE_SHA1:
        (export / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / path, export / path)
    listing = export / 'analysis' / 'inference' / 'metatoken_r2_code.sha1'
    found = [c for c in commands if c.endswith(' && bash submit_metatoken_metrics.sh metatoken_integration.env 1a\n')]
    gate = ''
    if len(found) == 1:
        gate = found[0][len(prefix):].split('bash submit_metatoken_metrics.sh', 1)[0].replace(
            '/nfs/team361/sb75/review_exports/metatoken_integration', str(export), 1)
    outputs = []
    for case in ('as listed', 'changed file', 'missing file', 'malformed line', 'no list'):
        shutil.copyfile(HERE / 'metatoken_r2_code.sha1', listing)
        for path in R2_CODE_SHA1:
            shutil.copyfile(REPO_ROOT / path, export / path)
        if case == 'changed file':
            with open(export / 'analysis' / 'inference' / 'eval_utils.py', 'a') as handle:
                handle.write('# changed\n')
        if case == 'missing file':
            (export / 'analysis' / 'inference' / 'metatoken_metrics_core.py').unlink()
        if case == 'malformed line':
            with open(listing, 'a') as handle:
                handle.write('not a sha1sum line\n')
        if case == 'no list':
            listing.unlink()
        result = subprocess.run(['bash', '-c', f'{gate}echo gate passed' if gate else 'false'], cwd=folder,
                                capture_output=True, text=True)
        LOG.write(f'--- step 11 code check, {case} (exit {result.returncode})\n{result.stdout}{result.stderr}')
        outputs.append((case, result.returncode == 0, 'gate passed' in result.stdout))
    check(outputs == [('as listed', True, True), ('changed file', False, False), ('missing file', False, False),
                      ('malformed line', False, False), ('no list', False, False)],
          'FARM_metatoken.md steps 11-12: the code check in front of the metric and verdict lines (sha1sum -c --strict '
          '--quiet from the export root) passes on the listed files and stops the line on a changed or missing file, '
          'a malformed line or a missing list')


def test_runbook_new_lines(root: Path):
    """FARM_metatoken.md: the lines added after steps 9-12 ran on the farm (the environment check, the per-file count of
    code and versions records, the kept step-11 summary and the lock checks of step 12, the record of the unpinned
    inputs, the metric-log reader, the log reader of the batch jobs, the slow-job checks and the optional bmod) run
    here as written, with the farm folder /nfs/team361/sb75 moved into the scratch folder, stand-ins for the LSF
    commands and this Python as the venv's. The pins of the lock checks and of the kept copy (sha256 of the step-11
    verdicts.tsv, claims.json and verdict_lock.json) are replaced by those of the stand-in files."""
    farm = (HERE / 'FARM_metatoken.md').read_text()
    commands = re.findall(r'```bash\n(.*?)```', farm, flags=re.S)
    text = ' '.join(farm.split())
    prefix = 'cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && '
    top = (root / 'runbook_new').resolve()
    sb = top / 'sb75'
    export = sb / 'review_exports' / 'metatoken_integration'
    inference = export / 'analysis' / 'inference'
    logs = export / 'logs' / 'inference' / 'metatoken_integration'
    keep = sb / 'review_exports' / 'metatoken_integration_records' / 'step11_summary_2026-12-23'
    artifacts = sb / 'terra-reproducibility' / 'artifacts' / 'corpus0p1_ablation'
    mi = artifacts / 'metatoken_integration'
    summary = mi / 'summary'
    bin_dir = top / 'bin'
    for folder in (inference, logs, summary, bin_dir, top / 'venv' / 'bin'):
        folder.mkdir(parents=True, exist_ok=True)
    (top / 'venv' / 'bin' / 'python').write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')
    (top / 'venv' / 'bin' / 'python').chmod(0o755)
    manifest = artifacts / 'manifest.tsv'
    (inference / 'metatoken_integration.env').write_text(
        f'ENV_PATH="{top / "venv"}"\nMI_ROOT="{mi}"\nMANIFEST_FILE_PATHS="{manifest}"\n')
    calls = top / 'lsf_calls.txt'
    stand_ins = {
        'bjobs': 'if [ "$1" = -l ] && [ "$2" = -aff ]; then printf "Job <$3>, Job Name <mtk_metrics_base_rep1_1b>, '
                 'Status <RUN>,\\n Command <#!/bin/bash ...>\\nTue Dec 24 08:57:47: Submitted from host '
                 '<farm22-head1>;\\n RUNLIMIT\\n 240.0 min\\n"; exit 0; fi\n'
                 'if [ "$1" = -l ]; then printf " RUNLIMIT\\n 720.0 min of farm22-head1\\n"; exit 0; fi\n'
                 'if [ "$1" = -noheader ] && [ "$3" = "stat job_name" ]; then case "${FAKE_JOB:-run}" in '
                 'run) echo "RUN   mtk_metrics_base_rep1_1b";; done) echo "DONE  mtk_metrics_base_rep1_1b";; '
                 'other) echo "RUN   other_job";; *) echo "Job <$4> is not found" >&2; exit 255;; esac; exit 0; fi\n'
                 'if [ "$*" = "-noheader -o exec_host $4" ]; then echo "8*node-14-15:8*node-14-15"; exit 0; fi\n'
                 'if [ "$1" = -o ]; then echo "JOBID STAT JOB_NAME"; echo "$3 RUN mtk_metrics_base_rep1_1b"; '
                 'exit 0; fi\n'
                 'if [ -n "${FAKE_UNFINISHED:-}" ]; then echo "$FAKE_UNFINISHED"; fi\n',
        'bhist': 'printf "Job <$2>, User <u>,\\n Command <#!/bin/bash ...>\\nTue Dec 24 08:57:47: Submitted from host '
                 '<farm22-head1>;\\nSummary of time in seconds spent in various states:\\n"\n',
        'lsload': 'echo "HOST_NAME status r15s"; echo "$2 ok 254.0"\n',
        'bhosts': 'echo "HOST $2 STATUS closed_Full"\n',
        'badmin': 'if [ -n "${FAKE_BADMIN_FAIL:-}" ]; then echo "badmin: User permission denied." >&2; exit 255; fi\n'
                  'echo "MBD configuration at Fri Dec 25 10:00:00 2026"\n'
                  'if [ -n "${FAKE_MOD_ALL_JOBS:-}" ]; then echo "LSB_MOD_ALL_JOBS = $FAKE_MOD_ALL_JOBS"; fi\n'
                  'echo "LSB_SHAREDIR = /lsf/work"\n',
        'bmod': 'echo "Parameters of job <$3> are being changed"\n'}
    for name, body in stand_ins.items():
        (bin_dir / name).write_text(f'#!/bin/bash\necho "{name} $*" >> "$FAKE_CALLS"\n{body}')
        (bin_dir / name).chmod(0o755)

    def pick(*words):
        found = [c for c in commands if all(word in c for word in words)]
        return found[0][:-1] if len(found) == 1 and found[0].startswith(prefix) else prefix + 'false'

    def run(command, extra=None, label=''):
        local = command[len(prefix):].replace('/nfs/team361/sb75', str(sb))
        env = {'PATH': f'{bin_dir}:/usr/bin:/bin:/usr/sbin:/sbin', 'HOME': str(top), 'LANG': 'C',
               'FAKE_CALLS': str(calls)}
        env.update(extra or {})
        calls.write_text('')
        result = subprocess.run(['bash', '-c', local], cwd=top, env=env, capture_output=True, text=True)
        out = result.stdout.replace(str(sb), '/nfs/team361/sb75')
        LOG.write(f'--- runbook line {label} (exit {result.returncode})\n{out}{result.stderr}')
        return result.returncode, out, calls.read_text().splitlines()

    # The environment check before every submission
    c1 = pick("S=$(env | grep -E '^(CONTRASTS|")
    rc_clean, out_clean, _ = run(c1, label='environment, clean')
    rc_set, out_set, _ = run(c1, {'CONTRASTS': 'h2_5k_vs_256', 'OMP_NUM_THREADS': '1', 'CONTRASTS_OLD': 'x',
                                  'MY_OMP_NUM_THREADS': '3', 'CELL_SETS': 'h2', 'EMBED_MEMORY': '128G',
                                  'EMBEDX': '1'}, label='environment, set')
    check(rc_clean == 0 and out_clean.startswith('environment: none of CONTRASTS, EXTRA_ARGS, DRY_RUN, XLA_FLAGS, ')
          and out_clean.endswith(', VECLIB_MAXIMUM_THREADS, CELL_SETS, EMBED_* is set\n')
          and rc_set == 1
          and out_set.splitlines() == [
              'CELL_SETS=h2', 'CONTRASTS=h2_5k_vs_256', 'EMBED_MEMORY=128G', 'OMP_NUM_THREADS=1',
              'set in this shell, and bsub passes them to the job: unset them before submitting'],
          'FARM_metatoken.md environment check: "none ... is set" in a clean shell (exit 0); set variables, the '
          'embedding ones included, are listed (look-alike names are not), then the unset line (exit 1)')

    # The per-file count of code and versions records under MI_ROOT/metrics (every JSON, not only the markers)
    code = {Path(path).name: R2_CODE_SHA1[path] for path in ('analysis/inference/metatoken_integration_metrics.py',
                                                             'analysis/inference/metatoken_metrics_core.py')}

    def metric_json(relative, commit, versions=R2_A0_VERSIONS, record=True):
        path = mi / 'metrics' / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        body = {'code': {'repro_commit': commit, **code}, 'versions': versions} if record else {'note': 'no record'}
        path.write_text(json.dumps({'format': 'stand-in', **body}))
    for relative, commit in (('no_metatk_rep1_aa/h2_5k_vs_256/NONE/neighborhood.pca50.json', 'a' * 40),
                             ('no_metatk_rep1_aa/h2_5k_vs_256/controls.json', 'a' * 40),
                             ('no_metatk_rep1_aa/complete_a0.json', 'a' * 40),
                             ('base_rep1_bb/h2_5k_vs_256/PAD/neighborhood.pca50.json', 'b' * 40),
                             ('base_rep1_bb/mechanism.json', 'b' * 40), ('base_rep1_bb/complete_1a.json', 'b' * 40)):
        metric_json(relative, commit)
    pad = mi / 'metrics' / 'base_rep1_bb' / 'h2_5k_vs_256' / 'PAD'
    (pad / 'neighborhood.pca50.strata.tsv').write_text('unit\tlabel\n')
    (pad / 'cell.pca50.json.tmp-123').write_text('{"partial')     # an interrupted atomic write
    c2 = pick('per-file:')
    rc_one, out_one, _ = run(c2, label='per-file count, one record')
    metric_json('base_rep1_bb/h2_5k_vs_256/PAD/extra.json', '', record=False)
    rc_bad, out_bad, _ = run(c2, label='per-file count, one record and one JSON without')
    metric_json('base_rep1_bb/h2_5k_vs_256/PAD/cell.pca50.json', 'b' * 40, dict(R2_A0_VERSIONS, harmonypy='0.0.11'))
    rc_two, out_two, _ = run(c2, label='per-file count, two records and one without')
    lines = out_two.splitlines()
    check(rc_one == 0 and out_one == 'per-file: 6 JSONs with a code record; 1 distinct code+versions record(s); 0 '
                                     'without one []\n'
          and rc_bad == 1 and out_bad == "per-file: 6 JSONs with a code record; 1 distinct code+versions record(s); 1 "
                                         "without one ['metrics/base_rep1_bb/h2_5k_vs_256/PAD/extra.json']\n"
          and rc_two == 1 and lines[0] == "per-file: 7 JSONs with a code record; 2 distinct code+versions record(s); 1 "
                                          "without one ['metrics/base_rep1_bb/h2_5k_vs_256/PAD/extra.json']"
          and sorted(int(line.split(' ', 1)[0]) for line in lines[1:]) == [1, 6]
          and '`per-file: 339 JSONs with a code record; 1 distinct code+versions record(s); 0 without one []`' in text
          and '`per-file: 1089 JSONs with a code record; 1 distinct code+versions record(s); 0 without one []`' in text,
          'FARM_metatoken.md per-file count: every JSON under MI_ROOT/metrics (outputs, controls.json, mechanism.json, '
          'markers; commits ignored, temporary files and .tsv not counted) with one record exits 0; a JSON without a '
          'code record alone names the file (exit 1); other versions print each record with its count (exit 1); its '
          'Expected counts 339 after step 11 and 1089 after step 12')

    # The kept step-11 summary (step 12, before the verdict) and the lock checks after the step-12 verdict
    lock_mtime = 1798062738                                     # 2026-12-23 21:52:18 GMT, the step-11 reading
    secondary = {claim: {f'C1:{claim}{i}:neighborhood.pca50': 'UNTESTABLE' for i in range(n)}
                 for claim, n in (('X', 9), ('P', 8))}
    readings = [{'reading': 1, 'calibration_sha256': '1' * 64, 'seeds': [1000, 2000, 3000]}]

    def claims(step):
        out = {claim: {'verdict': 'UNTESTABLE', 'answer_text': f'No claim either way ({claim}).',
                       'flags': ['guard_insensitive'], 'secondary_verdicts': dict(secondary[claim])}
               for claim in ('X', 'P')}
        if step == 12:
            for claim in ('X', 'P'):
                out[claim]['secondary_verdicts'].update({f'C3:{claim}{i}:neighborhood.pca50': 'NO_EFFECT'
                                                         for i in range(4)})
        out['read_lock'] = {'this_reading': 1, 'new_reading': step == 11, 'readings': readings}
        out['not_scored'] = [f'comparison {i}' for i in range(47)] if step == 11 else []
        return out
    rows_11 = ['comparison\tcontrast\tverdict'] + [f'C2\tcontrast{i}\tUNTESTABLE' for i in range(27)]
    rows_12 = rows_11 + [f'C3\tcontrast{i}\tNO_EFFECT' for i in range(45)]
    states = {}
    for step, rows in ((11, rows_11), (12, rows_12)):
        folder = top / 'states' / f'step{step}'
        folder.mkdir(parents=True)
        (folder / 'claims.json').write_text(json.dumps(claims(step), indent=1))
        (folder / 'verdicts.tsv').write_text('\n'.join(rows) + '\n')
        (folder / 'calibration.json').write_text('{"stand-in": true}\n')
        (folder / 'verdict_lock.json').write_text('{"readings": 1}\n')
        os.utime(folder / 'verdict_lock.json', (lock_mtime, lock_mtime))
        states[step] = folder
    real_lock = '014ac69cde63696ba7e9fa50f47286926b6e7c810e44ebc398fe70cc2a08507a'
    pins = {'0986819ec94a2f25940880e840414dec7668852b789711392d2ee913b714459e': sha256(states[11] / 'verdicts.tsv'),
            '3abf6bd5da29c634af7cc23ffa3632888a108a312cfaab4208537b862b103c66': sha256(states[11] / 'claims.json'),
            real_lock: sha256(states[11] / 'verdict_lock.json')}

    def pinned(command):
        for real, stand_in in pins.items():
            command = command.replace(real, stand_in)
        return command

    def set_summary(state, mutate=None):
        shutil.rmtree(summary)
        shutil.copytree(state, summary)
        if mutate:
            mutate()
    c3a, c3 = pinned(pick('cp -a $S/. $K/')), pinned(pick('new_reading', 'verdict_lock.json', 'PASS'))
    farm_summary = '/nfs/team361/sb75/terra-reproducibility/artifacts/corpus0p1_ablation/metatoken_integration/summary'
    farm_keep = '/nfs/team361/sb75/review_exports/metatoken_integration_records/step11_summary_2026-12-23'
    set_summary(states[11])
    rc_fresh, out_fresh, _ = run(c3a, label='kept copy, fresh')
    sums = [f'{sha256(states[11] / name)}  ./{name}' for name in sorted(os.listdir(states[11]))]
    copied = (keep.is_dir() and sorted(os.listdir(keep)) == sorted(os.listdir(states[11]))
              and int((keep / 'verdict_lock.json').stat().st_mtime) == lock_mtime)
    kept = snapshot(keep) if keep.is_dir() else {}
    set_summary(states[12])
    rc_again, out_again, _ = run(c3a, label='kept copy, again after the step-12 verdict')
    check(rc_fresh == 0 and out_fresh.splitlines() == [f'copied {farm_summary} to {farm_keep}'] + sums and copied
          and rc_again == 0 and out_again.splitlines() == [f'kept copy exists in {farm_keep}: not overwritten'] + sums
          and snapshot(keep) == kept,
          'FARM_metatoken.md kept step-11 summary: copies a summary still at step 11 (mtimes kept) and prints the '
          'sha256 of its files; run again after the step-12 verdict it leaves the copy as it is')
    rc, out, _ = run(c3, label='lock checks, step 12')
    expected = ['PASS kept step-11 copy: verdicts.tsv 0986819e, claims.json 3abf6bd5',
                f'PASS verdict_lock.json sha256 {pins[real_lock][:8]} (014ac69c)',
                'PASS verdict_lock.json mtime 2026-12-23 21:52:18 GMT (2026-12-23 21:52:18)',
                'PASS claims.json read_lock new_reading False (False), readings as in the step-11 copy',
                'PASS claim X UNTESTABLE: record as in the step-11 copy, its 9 step-11 secondary verdicts unchanged',
                'PASS claim P UNTESTABLE: record as in the step-11 copy, its 8 step-11 secondary verdicts unchanged',
                'PASS verdicts.tsv: the 28 step-11 lines unchanged', 'PASS verdicts.tsv: 72 rows (72)',
                'PASS not scored: 0 (0)']
    check(rc == 0 and out.splitlines() == expected
          and all(f'`{line}`' in text for line in expected if 'sha256' not in line),
          'FARM_metatoken.md lock checks after the step-12 verdict: the 9 PASS lines of its Expected (exit 0)')

    def rewrite_lock():
        data = (summary / 'verdict_lock.json').read_bytes()
        (summary / 'verdict_lock.json').write_bytes(data)       # same bytes, new mtime

    def edit_claims(change):
        data = json.loads((summary / 'claims.json').read_text())
        change(data)
        (summary / 'claims.json').write_text(json.dumps(data))

    def edit_row():
        rows = (summary / 'verdicts.tsv').read_text().splitlines()
        rows[5] = rows[5].replace('UNTESTABLE', 'NO_EFFECT')
        (summary / 'verdicts.tsv').write_text('\n'.join(rows) + '\n')
    cases = [('lock rewritten with the same bytes', 12, rewrite_lock, ['verdict_lock.json mtime']),
             ('new reading', 12, lambda: edit_claims(lambda d: d['read_lock'].update(new_reading=True)),
              ['claims.json read_lock new_reading True']),
             ('a step-11 row changed', 12, edit_row, ['verdicts.tsv: the 28 step-11 lines']),
             ('claim X answer changed', 12, lambda: edit_claims(lambda d: d['X'].update(answer_text='changed')),
              ['claim X']),
             ('a comparison not scored', 12, lambda: edit_claims(lambda d: d.update(not_scored=['C3'])),
              ['not scored: 1']),
             ('before the step-12 verdict', 11, None,
              ['claims.json read_lock new_reading True', 'verdicts.tsv: 27 rows', 'not scored: 47'])]
    outcomes = []
    for label, step, mutate, expect in cases:
        set_summary(states[step], mutate)
        rc, out, _ = run(c3, label=f'lock checks, {label}')
        failed = [line[5:] for line in out.splitlines() if line.startswith('FAIL ')]
        outcomes.append(rc == 1 and len(failed) == len(expect)
                        and all(f.startswith(e) for f, e in zip(failed, expect)))
    keep.rename(keep.with_name(keep.name + '.moved'))
    set_summary(states[12])
    rc_late, out_late, _ = run(c3a, label='kept copy, none made before the step-12 verdict')
    late_made = keep.exists()
    set_summary(states[11], lambda: (summary / 'verdict_lock.json').write_text('{"readings": 2}\n'))
    rc_lock, out_lock, _ = run(c3a, label='kept copy, step-11 verdicts.tsv with another verdict_lock.json')
    late_made = late_made or keep.exists()
    keep.with_name(keep.name + '.moved').rename(keep)
    not_copied = [f'{farm_summary} is not the step-11 summary (verdicts.tsv or verdict_lock.json differ): not copied; '
                  'stop and report']
    check(all(outcomes) and rc_late != 0 and rc_lock != 0 and not late_made
          and out_late.splitlines() == not_copied and out_lock.splitlines() == not_copied,
          'FARM_metatoken.md lock checks: FAIL (exit 1) for a rewritten lock (same bytes, new mtime), a new reading, a '
          'changed step-11 row, a changed claim and a comparison not scored, and before the step-12 verdict; the kept '
          'copy is not made from a summary past step 11, nor from one whose verdict_lock.json alone differs')

    # The record of the inputs that metatoken_r2_code.sha1 does not pin (step 12)
    names = ('metatoken_integration_baselines.py', 'metatoken_integration_baselines.lsf',
             'plot_metatoken_integration.py')
    for name in names:
        shutil.copyfile(HERE / name, inference / name)
    manifest.write_text('run_name\trun_id\n')
    (export / 'REPRO_COMMIT').write_text('c' * 40 + '\n')
    rc, out, _ = run(pick('sha256sum $MANIFEST_FILE_PATHS'), label='record of the unpinned inputs')
    lines = out.splitlines()
    farm_manifest = str(manifest).replace(str(sb), '/nfs/team361/sb75')
    check(rc == 0 and len(lines) == 5 and re.fullmatch(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \S+ export c{40}', lines[0])
          and lines[1:] == [f'{sha256(manifest)}  {farm_manifest}'] + [f'{sha256(inference / n)}  {n}' for n in names],
          'FARM_metatoken.md record of the unpinned inputs: date and export commit, then the sha256 of the manifests '
          'and of the baselines and figure scripts of the export')
    check(all(f'`{sha256(HERE / name)}`' in text for name in names),
          'FARM_metatoken.md record of the unpinned inputs: its Expected quotes the sha256 of the baselines and figure '
          'scripts of this tree')

    # The metric-log reader: the newest job per run and stage, its end, the marker and the kept outputs
    def metric_log(job, run_id, stage, lines, age):
        path = logs / f'metrics_{job}.out'
        path.write_text('\n'.join([f'metatoken metrics: run {run_id}, stage {stage}, host node-1, repro {"c" * 40}, '
                                   'python /venv/bin/python'] + lines) + '\n')
        os.utime(path, (time.time() - age, time.time() - age))
    killed = ['-' * 60, 'TERM_RUNLIMIT: job killed after reaching LSF run time limit.', 'Exited with exit code 140.']
    metric_log(100, 'base_rep1_bb', '1a', ['wrote /mi/metrics/base_rep1_bb/h2/PAD/cell.pca50.json (12.0 s)'] + killed,
               400)
    metric_log(150, 'metatoken_dropout_rep1_dd', '1a', killed, 300)
    metric_log(200, 'base_rep1_bb', '1a', ['kept /mi/metrics/base_rep1_bb/h2/PAD/cell.pca50.json (inputs unchanged)',
                                           'kept /mi/metrics/base_rep1_bb/h2/PAD/cell.raw.json (inputs unchanged)',
                                           'wrote /mi/metrics/base_rep1_bb/complete_1a.json (66 output files of the '
                                           'stage, written or kept; 120.0 s)', '-' * 60, 'Successfully completed.'],
               200)
    metric_log(300, 'metatoken_dropout_rep1_dd', '1b', ['wrote /mi/metrics/x/h2/PAD/cell.pca50.json (30.0 s)'], 100)
    metric_log(400, 'base_rep2_ee', '1a', ['-' * 60, 'TERM_OWNER: job killed by owner.',
                                           'Exited with signal termination: 2.'], 50)
    rc, out, _ = run(pick('/metrics_*.out'), label='metric-log reader')
    check(rc == 0 and out.splitlines() == [
        'metrics_400: run base_rep2_ee, stage 1a: Exited with signal termination: 2 (TERM_OWNER); no completion '
        'marker, 0 kept',
        'metrics_300: run metatoken_dropout_rep1_dd, stage 1b: no LSF report yet (running); no completion marker, '
        '0 kept',
        'metrics_200: run base_rep1_bb, stage 1a: Successfully completed; marker of 66 output files, 2 kept',
        'metrics_150: run metatoken_dropout_rep1_dd, stage 1a: Exited with exit code 140 (TERM_RUNLIMIT); no '
        'completion marker, 0 kept'],
          'FARM_metatoken.md metric-log reader: one line per run and stage from its newest log (running, completed '
          'with its marker and kept outputs, stopped at the run limit, ended by a signal); the older log of a resumed '
          'run is left out')

    # The log reader of the batch jobs (verdict form)
    (logs / 'verdict_573140.out').write_text(
        'Wrote /mi/summary/verdicts.tsv (72 rows), claims.json, mechanism.tsv, summary_record.json.\nNOTE: mixed code '
        'versions\n' + '-' * 60 + '\n\nSuccessfully completed.\n\nResource usage summary:\n\n'
        '    Max Memory :   100 MB\n    Run time :   100 sec.\n')
    (logs / 'verdict_573140.err').write_text('')
    rc, out, _ = run(pick('N=verdict && '), label='log reader, verdict')
    (logs / 'verdict_573999.out').write_text('metatoken verdict: started\n')       # the partial log of a running job
    (logs / 'verdict_573999.err').write_text('')
    os.utime(logs / 'verdict_573140.out', (time.time() - 100, time.time() - 100))
    rc_busy, out_busy, _ = run(pick('N=verdict && '), {'FAKE_UNFINISHED': '573999  RUN'}, label='log reader, running')
    check(rc == 0 and out.splitlines()[:4] == [f'== {logs}/verdict_573140.out'.replace(str(sb), '/nfs/team361/sb75'),
                                               'Wrote /mi/summary/verdicts.tsv (72 rows), claims.json, mechanism.tsv, '
                                               'summary_record.json.', 'NOTE: mixed code versions', '-' * 60]
          and 'Successfully completed.' in out and 'Max Memory :   100 MB' in out and 'Run time :   100 sec.' in out
          and re.search(r'verdict_573140\.err: +0 lines \(the last 20 below\)', out)
          and out_busy.splitlines()[:3] == [
              'unfinished mtk_verdict job: 573999  RUN (the log below, if any, is its partial log or an older one)',
              f'== {logs}/verdict_573999.out'.replace(str(sb), '/nfs/team361/sb75'), 'metatoken verdict: started'],
          'FARM_metatoken.md log reader of the batch jobs: the job output up to the dashes, the end line, Max Memory, '
          'Run time and the .err line count; an unfinished job of that name is named first, then its partial log')

    # The slow-job checks (read-only) and the optional bmod (only with LSB_MOD_ALL_JOBS=Y)
    rc, out, used = run(pick('badmin showconf mbd', 'bhist -l'), label='slow-job checks')
    sections = [line for line in out.splitlines() if line.startswith('== ')]
    check(sections == ['== bjobs -l -aff 558869 (from its first event)', '== bhist -l 558869 (from its first event)',
                       '== lsload -l node-14-15', '== bhosts -l node-14-15',
                       '== badmin showconf mbd (exit 0): LSB_MOD_ALL_JOBS not listed; first lines: MBD configuration '
                       'at Fri Dec 25 10:00:00 2026 LSB_SHAREDIR = /lsf/work ']
          and 'Command <' not in out and sorted({call.split()[0] for call in used}) == ['badmin', 'bhist', 'bhosts',
                                                                                         'bjobs', 'lsload'],
          'FARM_metatoken.md slow-job checks: bjobs -l -aff and bhist -l from the first event (the Command header '
          'dropped), lsload -l and bhosts -l of the execution host, the LSB_MOD_ALL_JOBS line of badmin showconf mbd; '
          'only read-only commands')
    c7d = pick('bmod -W 12:00')
    outcomes = [run(c7d, extra, label=f'bmod, {extra}') for extra in ({}, {'FAKE_MOD_ALL_JOBS': 'N'},
                                                                      {'FAKE_MOD_ALL_JOBS': 'Y'})]
    refused = ('LSB_MOD_ALL_JOBS=Y is not listed by badmin showconf mbd: bmod -W does not apply to a running job; '
               'nothing changed\n')
    check([(rc, out) for rc, out, _ in outcomes[:2]] == [(0, refused), (0, refused)]
          and not any(call.startswith('bmod') for _, _, used in outcomes[:2] for call in used)
          and outcomes[2][0] == 0 and 'bmod -W 12:00 558869' in outcomes[2][2]
          and outcomes[2][1].splitlines() == ['Parameters of job <558869> are being changed', ' RUNLIMIT',
                                              ' 720.0 min of farm22-head1'],
          'FARM_metatoken.md optional bmod: runs bmod -W 12:00 only when badmin showconf mbd lists LSB_MOD_ALL_JOBS=Y, '
          'and shows the new RUNLIMIT; otherwise it changes nothing')
    not_metric = 'job 558869 is not a running mtk_metrics job: set J to the slow job; nothing changed\n'
    others = [run(c7d, dict(extra, FAKE_MOD_ALL_JOBS='Y'), label=f'bmod, {extra}')
              for extra in ({'FAKE_JOB': 'none'}, {'FAKE_JOB': 'done'}, {'FAKE_JOB': 'other'},
                            {'FAKE_BADMIN_FAIL': '1'})]
    check([(rc, out) for rc, out, _ in others] == [(0, not_metric)] * 3 + [
              (0, 'badmin showconf mbd failed: badmin: User permission denied.; nothing changed\n')]
          and all([call.split()[0] for call in used] == ['bjobs'] for _, _, used in others[:3])
          and [call.split()[0] for call in others[3][2]] == ['bjobs', 'badmin'],
          'FARM_metatoken.md optional bmod: a job id that is not a running mtk_metrics job (not found, ended, another '
          'job) is refused after bjobs alone, and a failing badmin showconf mbd is reported; neither runs bmod')


def test_selection_keys(root: Path):
    keys = mc.selection_keys(list(mc.KEY_TEST_VECTORS), 0)
    check(keys.dtype == np.uint64 and [int(k) for k in keys] == list(mc.KEY_TEST_VECTORS.values()),
          'selection keys equal the 4 registered test vectors (seed 0)')
    check(sum(int(k) >= 2 ** 63 for k in keys) == 2, 'two test vectors are >= 2**63')
    frame = pd.DataFrame({'cell_id': list(mc.KEY_TEST_VECTORS), 'sel_key': keys})
    path = root / 'keys.parquet'
    frame.to_parquet(path, index=False)
    import pyarrow.parquet as pq
    back = pd.read_parquet(path)
    check(str(pq.read_schema(path).field('sel_key').type) == 'uint64' and back['sel_key'].dtype == np.uint64
          and back['sel_key'].tolist() == frame['sel_key'].tolist(), 'uint64 keys round-trip through parquet')
    order = np.argsort(back['sel_key'].to_numpy(), kind='stable')
    wrong = np.argsort(back['sel_key'].to_numpy().view(np.int64), kind='stable')
    check([int(back['sel_key'][i]) for i in order] == sorted(mc.KEY_TEST_VECTORS.values())
          and not np.array_equal(order, wrong), 'uint64 order is the numeric order (an int64 view sorts wrongly)')
    check(np.array_equal(mc.selection_keys(['a', 'b'], 0), mc.selection_keys(['a', 'b'], 0))
          and not np.array_equal(mc.selection_keys(['a'], 0), mc.selection_keys(['a'], 1)),
          'keys are deterministic and depend on the seed')
    check(mc.selection_keys([], 0).dtype == np.uint64 and len(mc.selection_keys([], 0)) == 0, 'no cells, no keys')


def test_modes_unit():
    import torch
    check(mm.normalize_gpu_name('NVIDIA L40S') == mm.normalize_gpu_name('NVIDIAL40S') == 'nvidial40s'
          and mm.normalize_gpu_name('NVIDIA H100 80GB HBM3') == mm.normalize_gpu_name('NVIDIAH100_80GB_HBM3'),
          'GPU names compare normalized')
    check(raises(lambda: mm.Mode('PAD', True), ValueError) and raises(lambda: mm.Mode('OWN', True), ValueError)
          and raises(lambda: mm.Mode('RAND', False), ValueError) and mm.Mode('REF-1011_batch14', True, {2: 3}).kind
          == 'REF', 'mode names, kinds and keep flags are validated')
    pad = mm.SpecialValueHook(mm.Mode('PAD', False), 10, 1)
    check(pad(None, (torch.zeros((4, 1), dtype=torch.int32),)) is None and pad.record()['input_histogram']
          == {'0': 4} and raises(lambda: pad(None, (torch.tensor([[3]], dtype=torch.int32),)), RuntimeError, 'PAD'),
          'PAD monitor passes zeros unchanged and raises on a non-zero id')
    none = mm.SpecialValueHook(mm.Mode('NONE', False), 10, 0)
    check(none(None, (torch.zeros((5, 0), dtype=torch.int32),)) is None and none.cells == 5
          and raises(lambda: mm.SpecialValueHook(mm.Mode('NONE', False), 10, 1), ValueError),
          'NONE monitor sees (B, 0) calls; NONE is refused for a model with a metatoken')
    keep = mm.SpecialValueHook(mm.Mode('REF-x', True, {2: 7, 3: 7}), 10, 1)
    fed = keep(None, (torch.tensor([[2], [3], [3]], dtype=torch.int32),))[0]
    check(fed.dtype == torch.int32 and fed.flatten().tolist() == [7, 7, 7]
          and keep.record()['output_histogram'] == {'7': 3}, 'a keep mode remaps through its lookup (dtype kept)')
    check(raises(lambda: keep(None, (torch.tensor([[4]], dtype=torch.int32),)), RuntimeError, 'not in the lookup')
          and raises(lambda: keep(None, (torch.tensor([[12]], dtype=torch.int32),)), RuntimeError, 'outside'),
          'unknown ids and ids outside the table raise')
    check(raises(lambda: mm.SpecialValueHook(mm.Mode('OWN', True, {2: 10}), 10, 1), ValueError, 'outside')
          and raises(lambda: mm.SpecialValueHook(mm.Mode('OWN', True, {0: 0}), 10, 1), ValueError, 'outside'),
          'an out-of-table target and row 0 are refused')
    zero = mm.SpecialValueHook(mm.Mode('PAD', False), 10, 1)
    check(zero(None, (torch.tensor(0),)) is None and zero.zero_calls == 1 and zero.calls == 0
          and raises(lambda: zero(None, (torch.tensor(5),)), RuntimeError, '0-d'),
          '0-d zero-count calls are passed through and counted')
    rows = pd.DataFrame({'section': ['a', 'a', 'b'], 'batch_value': [2, 2, 3]})
    check(mm.expected_histograms(mm.Mode('PAD', False), rows) == ({'0': 3}, {'0': 3})
          and mm.expected_histograms(mm.Mode('NONE', False), rows) == ({}, {})
          and mm.expected_histograms(mm.Mode('SWAP', True, {2: 3, 3: 2}), rows) == ({'2': 2, '3': 1},
                                                                                   {'2': 1, '3': 2}),
          'expected hook histograms of PAD, NONE and a keep mode')


def lookup_fixture():
    """A token dictionary, rows of three sets and their tables for the lookup checks (no TERRA)."""
    token_dict = {'<pad>': 0, '<mask>': 1, '<cls_0>': 2, 'spv_homo_sapiens': 3}
    for i, section in enumerate(['900_batch0', '900_batch1', '900_batch2', '901_batch0', '901_batch1']):
        token_dict[f'spv_{section}'] = 4 + i
    subtract = mm.spv_subtract(token_dict)   # 4 - 2 - 1 = 1 -> values 3..8

    def rows(sections):
        out = []
        for s in sections:
            out += [{'section': s, 'spv_key': f'spv_{s}', 'batch_value': token_dict[f'spv_{s}'] - subtract}] * 3
        return pd.DataFrame(out)
    tables = {'town': pd.DataFrame({'section': ['900_batch0', '900_batch1'], 'swap_token_section': ['900_batch1',
                                                                                                    '900_batch0']}),
              'h2': pd.DataFrame({'section': ['901_batch0', '901_batch1'],
                                  'match_token_section': ['REF_b', '900_batch2']})}
    tables = {k: v.set_index('section', drop=False) for k, v in tables.items()}
    registry = {'modes': {'1b': {'A1': {'all': ['REF'], 'town': ['OWN', 'SWAP'], 'h2': ['MATCH']},
                                 'A2': {'all': ['REF'], 'town': ['OWN', 'SWAP'], 'h2': ['MATCH']}}},
                'r1': {'ref_list': ['900_batch2', '900_batch0', '900_batch1']}}
    return token_dict, rows, tables, registry


def test_lookups_unit():
    token_dict, rows, tables, registry = lookup_fixture()
    town = mm.build_lookups(rows(['900_batch0', '900_batch1']), tables, registry, token_dict, 'town')
    check(list(town) == ['REF-900_batch2', 'REF-900_batch0', 'REF-900_batch1', 'OWN', 'SWAP'],
          'town modes: REF per registered row, then OWN and SWAP')
    check(town['OWN'].lookup == {4: 4, 5: 5} and town['SWAP'].lookup == {4: 5, 5: 4}
          and town['REF-900_batch2'].lookup == {4: 6, 5: 6}, 'OWN identity, SWAP a permutation, REF the row value')
    check(town['SWAP'].lookup_record()[0] == {'section': '900_batch0', 'spv_key': 'spv_900_batch0', 'stored': 4,
                                              'fed': 5, 'fed_key': 'spv_900_batch1'}
          and town['OWN'].sha256() == town['OWN'].sha256() != town['SWAP'].sha256(),
          'lookup records name the section, keys and values; their sha256 identify them')
    h2 = mm.build_lookups(rows(['901_batch0', '901_batch1']), tables, registry, token_dict, 'h2')
    check(h2['MATCH'].lookup == {7: 4, 8: 6} and h2['MATCH'].entries[0]['fed_key'] == 'spv_900_batch0',
          'MATCH resolves the alias REF_b to r1.ref_list[1]')
    match_only = {'modes': {'1b': {arm: {'h2': ['MATCH']} for arm in ('A1', 'A2')}},
                  'r1': {'ref_list': ['900_batch2']}}
    check(raises(lambda: mm.build_lookups(rows(['901_batch0']), tables, match_only, token_dict, 'h2'), ValueError,
                 'r1.ref_list'), 'an alias without its R1 row is refused')
    check(raises(lambda: mm.build_lookups(rows(['900_batch0']), tables, {**registry, 'r1': {}}, token_dict, 'town'),
                 ValueError, 'ref_list'), 'REF modes before R1 are refused')
    bad_tables = {'town': tables['town'].assign(swap_token_section=['900_batch1', '900_batch1'])}
    check(raises(lambda: mm.build_lookups(rows(['900_batch0', '900_batch1']), bad_tables, registry, token_dict,
                                          'town'), ValueError, 'not a permutation'),
          'a non-permutation SWAP is refused')
    mixed = rows(['900_batch0'])
    mixed.loc[0, 'batch_value'] = 5
    check(raises(lambda: mm.build_lookups(mixed, tables, registry, token_dict, 'town'), ValueError, 'expected one'),
          'a section with two stored values is refused')
    big = dict(token_dict, spv_far=5000)
    check(raises(lambda: mm.build_lookups(rows(['900_batch0']), tables, {**registry, 'r1': {'ref_list': ['far', 'x',
                                                                                                         'y']}},
                                          big, 'town'), ValueError, 'outside'), 'a target outside the table is refused')
    trained = np.zeros(mm.N_TABLE_ROWS, dtype=bool)
    trained[[4, 5, 6]] = True
    check(mm.check_trainedness(town['REF-900_batch2'], trained, 'town') == []
          and mm.check_trainedness(town['OWN'], trained, 'town') == [], 'trained targets and OWN sources pass')
    untrained_target = trained.copy()
    untrained_target[6] = False
    check(any('target spv_900_batch2' in p for p in mm.check_trainedness(town['REF-900_batch2'], untrained_target,
                                                                         'town')), 'an untrained target is refused')
    untrained_source = trained.copy()
    untrained_source[5] = False
    check(any('source spv_900_batch1' in p and 'untrained' in p
              for p in mm.check_trainedness(town['OWN'], untrained_source, 'town')),
          'OWN on an untrained source is refused')
    borrowed = trained.copy()
    borrowed[7] = True
    problems = mm.check_trainedness(h2['MATCH'], borrowed, 'h2')
    check(any('held-out section 901_batch0 is trained' in p for p in problems)
          and mm.check_trainedness(h2['MATCH'], trained, 'h2') == [],
          'a trained held-out (or borrowed) source is refused')
    import embed_metatoken_modes as em
    run = {'seed': 1000}
    params = {'seed': 1000, 'meta': {'gt_type': 'combined', 'count_encoding': 'mlp', 'special_tokens': []},
              'data': {'nz_spc': True, 'n_special_values': 1448}, 'mask': {'special_token_pad_ratio': 0.0}}
    check(em.check_params(params, 'no_metatk', run, keep_modes=False) == []
          and any('keep modes are refused' in p for p in em.check_params(params, 'no_metatk', run, keep_modes=True)),
          'keep modes are refused for no_metatk')
    wrong = copy.deepcopy(params)
    wrong['meta'].update(special_tokens=['batch', 'assay'], count_encoding='value_bins')
    wrong['data']['n_special_values'] = 200
    problems = em.check_params(wrong, 'metatoken_dropout', run, keep_modes=True)
    check(len(problems) == 4, f'params refused: count_encoding, n_special_values, pad ratio, special tokens '
                              f'({len(problems)} problems)')


# --------------------------------------------------------------------------------------------- the fixture

def build_fixture(root: Path) -> dict:
    import metatoken_fixture as fx

    def quiet(*args, **kwargs):
        return None
    (record, cervilla), _ = call(lambda: (fx.build_fixture(root / 'fixture', train_epochs=3, force=True, log=quiet),
                                          fx.build_cervilla_like(root / 'fixture', log=quiet)))
    runs = {run['run_name']: run for run in record['runs']}
    check(len(runs) == 9 and all(run['special_value_embed_rows'] == mm.N_TABLE_ROWS for run in runs.values()),
          'fixture: 9 runs with the campaign\'s 1450-row special value table')
    trained = sorted(record['trained_batch_values'])
    check(all(run['rows_with_gradient'] == trained for run in runs.values() if run['variant'] != 'no_metatk')
          and trained == [1442, 1443, 1444, 1445] and record['n_special_values'] == mm.N_SPECIAL_VALUES,
          'fixture: the token runs trained the 4 training sections\' rows, held-out rows untrained')
    return {'record': record, 'cervilla': cervilla, 'runs': runs, 'dir': root / 'fixture'}


def builder_args(fx: dict, registry, mi_root, sets, extra=(), cervilla_dataset=None):
    d = fx['dir']
    return ['--registry', str(registry), '--mi_root', str(mi_root), '--cell_sets', *sets,
            '--manifest_file_path', str(d / 'manifest.tsv'),
            '--corpus_dataset_path', str(d / 'gold' / 'mi_fixture_corpus.dataset'),
            '--subset_split_file_path', str(d / 'tokenizer' / SUBSET_SPLIT),
            '--composition_file_path', str(d / 'tokenizer' / COMPOSITION),
            '--cervilla_dataset_path', str(cervilla_dataset or fx['cervilla']['dataset']),
            '--cervilla_silver_folder_path', fx['cervilla']['silver'],
            '--cervilla_sections_json', fx['cervilla']['sections_json'], *extra]


def embed_args(fx: dict, registry, mi_root, run_id, phase, extra=()):
    return ['--registry', str(registry), '--mi_root', str(mi_root), '--manifest_file_path',
            str(fx['dir'] / 'manifest.tsv'), '--run_id', run_id, '--phase', phase, '--expected_gpu', GPU,
            '--expected_terra_commit', COMMIT, *extra]


def amended_testbeds(registry: Path, out: Path, table=None, section=None, column=None, value=None, ref_list=None,
                     inference=None) -> Path:
    """A copy of a testbeds folder with one R1 amendment: a section-table value, r1.ref_list or inference keys.
    Returns the copy's registry path."""
    import yaml
    shutil.copytree(registry.parent, out)
    if table:
        path = out / table
        frame = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
        frame.loc[frame['section'] == section, column] = value
        frame.to_csv(path, sep='\t', index=False, quoting=csv.QUOTE_NONE)
    data = yaml.safe_load((out / 'registry.yaml').read_text())
    if ref_list is not None:
        data['r1']['ref_list'] = list(ref_list)
    data['inference'].update(inference or {})
    (out / 'registry.yaml').write_text(yaml.safe_dump(data, sort_keys=False))
    return out / 'registry.yaml'


def corpus_scan(fx: dict) -> pd.DataFrame:
    from datasets import load_from_disk
    from terra.datasets.utils import _batch_ids_from_cell_ids
    corpus = load_from_disk(str(fx['dir'] / 'gold' / 'mi_fixture_corpus.dataset'))
    ids = np.asarray(corpus['cell_id'], dtype='U')
    return pd.DataFrame({'row': np.arange(len(ids)), 'cell_id': ids, 'section': _batch_ids_from_cell_ids(ids)})


def copy_dataset(source, target, batch_value_of=None, record_update=None, keep_check=True):
    """A copy of a tokenized dataset (optionally with other batch values per section or another tokenizer record)
    with its corpus-eval files."""
    from datasets import load_from_disk
    from terra.datasets.utils import _batch_ids_from_cell_ids
    dataset = load_from_disk(str(source))
    if batch_value_of:
        def rewrite(row):
            section = str(_batch_ids_from_cell_ids(np.asarray([row['cell_id']], dtype='U'))[0])
            return {'batch_value': [batch_value_of.get(section, row['batch_value'][0])]}
        dataset = dataset.map(rewrite, keep_in_memory=True)
    dataset.save_to_disk(str(target))
    for name in ('terra_tokenizer_params.json', 'corpus_eval_provenance.json', 'corpus_eval_check.json'):
        if (Path(source) / name).is_file() and (keep_check or name != 'corpus_eval_check.json'):
            shutil.copyfile(Path(source) / name, Path(target) / name)
    if record_update:
        record = json.loads((Path(target) / 'terra_tokenizer_params.json').read_text())
        record.update(record_update)
        (Path(target) / 'terra_tokenizer_params.json').write_text(json.dumps(record, indent=2, sort_keys=True))
    return Path(target)


# --------------------------------------------------------------------------------------------- the builder

def test_builder(root: Path, fx: dict) -> dict:
    import metatoken_fixture as fixture
    registry = fixture.write_fixture_testbeds(root / 'testbeds', status='registered')
    draft = fixture.write_fixture_testbeds(root / 'testbeds_draft', status='draft')
    mi = root / 'mi'
    sets = ['xhs1022', 'h2', 'town', 'cervilla']
    code, out = call(mc.main, builder_args(fx, draft, mi, sets, ['--dry_run']))
    check(code == 0 and not mi.exists() and 'TOTAL 698 cells in 4 cell sets' in out
          and '(dry run: nothing written)' in out, 'builder --dry_run on a draft registry prints the totals, writes '
                                                    'nothing')
    town_line = next(line.split() for line in out.splitlines() if line.strip().startswith('900_batch0'))
    check(town_line[:5] == ['900_batch0', '80', '40', '40', '40'] and 'cosmx_lung1' in out and '901_batch1' in out,
          'the dry run lists every section with its rows, index rows dropped, eligible and selected cells')
    code, out = call(mc.main, builder_args(fx, draft, mi, ['xhs1022']))
    check(code == 2 and 'status is' in out and not mi.exists(), 'a draft registry is refused without --dry_run')
    params_path = Path(fx['runs']['base_rep2']['run_folder_path']) / 'params.yaml'
    original_params = params_path.read_text()
    params_path.write_text(original_params.replace('\nseed: 2000\n', '\nseed: 7\n'))
    try:
        code, out = call(mc.main, builder_args(fx, draft, mi, ['h2'], ['--dry_run']))
    finally:
        params_path.write_text(original_params)
    check(code == 2 and 'Run seeds' in out and 'params seed 7' in out and not mi.exists(),
          "a run whose params.yaml seed is not 1000 x replicate is refused")
    code, out = call(mc.main, builder_args(fx, registry, mi, sets))
    check(code == 0 and all((mi / 'cellsets' / s / 'split.pkl.json').is_file() for s in sets),
          'builder writes the 4 cell sets of a registered registry')
    for s in sets:
        folder = mi / 'cellsets' / s
        expected = {'split.pkl', 'rows.parquet', 'modes.json', 'split.pkl.json'}
        if s in ('h2', 'town'):
            expected |= {'check_split.pkl', 'check_rows.parquet'}
        files = {p.name for p in folder.iterdir() if p.is_file()}
        check(files == expected and (folder / 'meta' / f'{s}-meta' / f'{s}.h5ad').is_file(),
              f'{s}: files {sorted(files)} and the metadata stub')
    record = json.loads((mi / 'cellsets' / 'town' / 'split.pkl.json').read_text())
    for key in ('format', 'cell_set', 'created', 'repro_commit', 'registry_sha256', 'sections_table_sha256', 'dataset',
                'token_dictionary', 'subset_split', 'composition', 'selection', 'sections', 'totals',
                'full_value_check'):
        check(key in record, f'split.pkl.json has {key}')
    check(record['token_dictionary']['n_rows_table'] == 1450 and record['dataset']['kind'] == 'corpus'
          and set(record['totals']) >= {'n_rows', 'batch_counts', 'cell_ids_sha256', 'rows_sha256', 'split_sha256',
                                        'check_split'}, 'record: dictionary, dataset kind and totals')
    section = record['sections']['900_batch0']
    check(set(section) >= {'batch_id', 'spv_key', 'stored_value', 'n_rows_dataset', 'n_index_rows_dropped',
                           'n_eligible', 'n_selected', 'label_counts_selected', 'silver_file', 'silver_size',
                           'silver_mtime', 'silver_md5'} and section['silver_md5'] is None,
          'record sections carry the counts and the silver file (size and mtime for corpus files)')
    h2_record = json.loads((mi / 'cellsets' / 'h2' / 'split.pkl.json').read_text())
    check(section['table_values'] == {'role': 'pair', 'embed_cap': 1000, 'donor': 'd1', 'state': 'NL',
                                      'panel': 'xenium_prime5k', 'pair_id': 'NL_d1', 'swap_token_section': '900_batch1'}
          and h2_record['sections']['901_batch0']['table_values']['match_token_section'] == '900_batch3'
          and record['selection']['drop_index_rows'] is True and h2_record['selection']['drop_index_rows'] is False
          and record['modes_json_sha256'] == sha256(mi / 'cellsets' / 'town' / 'modes.json'),
          'record sections carry the table values their rows copy (aliases resolved); selection and modes.json sha256')
    scan = corpus_scan(fx)
    subset_rows = set(fx['record']['subset']['index_cells'])
    index_rows, _ = mc.read_index_rows(fx['dir'] / 'tokenizer' / SUBSET_SPLIT,
                                       __import__('datasets').load_from_disk(fx['record']['corpus']))
    town = pd.read_parquet(mi / 'cellsets' / 'town' / 'rows.parquet')
    check(all(record['sections'][s]['n_index_rows_dropped'] == 40 for s in subset_rows)
          and not np.isin(town['source_row'], index_rows).any(),
          'town: the index rows are dropped (40 per section, the composition table\'s n)')
    pair_rows = scan[scan.section.isin(['900_batch0', '900_batch1']) & ~scan.row.isin(index_rows)].row.tolist()
    check(town[town.section.isin(['900_batch0', '900_batch1'])].source_row.tolist() == pair_rows,
          'town: rows of the uncapped sections equal the scan minus the index rows')
    h2 = pd.read_parquet(mi / 'cellsets' / 'h2' / 'rows.parquet')
    h2_sections = ['901_batch0', '901_batch1', '902_batch0', '902_batch1']
    check(h2.source_row.tolist() == scan[scan.section.isin(h2_sections)].row.tolist()
          and (np.diff(h2.source_row) > 0).all(), 'h2: rows equal the scan of its sections, ascending')
    import pyarrow.parquet as pq
    for s in sets:
        rows = pd.read_parquet(mi / 'cellsets' / s / 'rows.parquet')
        check(rows['sel_key'].dtype == np.uint64 and str(pq.read_schema(mi / 'cellsets' / s / 'rows.parquet')
                                                          .field('sel_key').type) == 'uint64'
              and rows['sel_key'].tolist() == mc.selection_keys(rows['cell_id'].tolist(), 0).tolist(),
              f'{s}: sel_key is the registered key, stored as uint64')
        check(list(rows.columns[:8]) == ['source_row', 'cell_id', 'dataset', 'batch_id', 'section', 'spv_key',
                                         'batch_value', 'role'] and rows['batch_value'].dtype == np.int32
              and rows['source_row'].dtype == np.int64 and rows['fov_edge'].dtype == bool
              and list(rows.columns[-5:]) == ['fov_edge', 'in_shared_area', 'x_um', 'y_um', 'sel_key'],
              f'{s}: rows.parquet columns and dtypes (schema 6.1)')
    cerv = pd.read_parquet(mi / 'cellsets' / 'cervilla' / 'rows.parquet')
    check(set(cerv.section) == {'cosmx_lung1', 'xmt1_lung1'} and set(cerv.batch_id) == {'902_batch0', '902_batch1'}
          and set(cerv.dataset) == {'cervilla_like'} and set(cerv.spv_key) == {'spv_902_batch0', 'spv_902_batch1'}
          and cerv['cell_class'].notna().all() and not cerv['fov_edge'].any(),
          'cervilla: real sections and borrowed batch ids; only assigned, non-edge cells')
    check(set(cerv.match_token_section) == {'900_batch2', '900_batch3'}
          and set(h2.match_token_section) == {'900_batch3', '900_batch1', '900_batch0'},
          'match_token_section aliases are resolved (REF_b -> r1.ref_list[1])')
    cerv_record = json.loads((mi / 'cellsets' / 'cervilla' / 'split.pkl.json').read_text())
    town_targets = set(fixture.FIXTURE_REF_LIST) | {'900_batch0', '900_batch1', '900_batch2', '900_batch3'}
    check(set(cerv_record['full_value_check']) == {'902_batch0', '902_batch1', '900_batch0', '900_batch2',
                                                   '900_batch3'}
          and set(cerv_record['token_targets']) == {'900_batch0', '900_batch2', '900_batch3'}
          and set(record['full_value_check']) == set(record['sections']) | town_targets
          and cerv_record['full_value_check']['902_batch0']['key'] == 'spv_902_batch0',
          "value checks of a set's records: its sections (Cervilla: the borrowed slots) and its own token targets")
    # A built set is stale once a value its rows were built from changes, e.g. a batch slot or the quota label
    registry_data = mc.load_registry(registry)
    cerv_table = mc.read_table(mc.table_path(registry, registry_data, 'cervilla'))
    slot = cerv_table.loc['cosmx_lung1', 'batch_id']
    moved = cerv_table.copy()
    moved.loc['cosmx_lung1', 'batch_id'] = '902_batch5'
    relabelled = copy.deepcopy(registry_data)
    relabelled['cell_sets']['cervilla']['quota_label'] = 'niche_class'
    check(mc.stale_set_problems(cerv_record, 'cervilla', cerv_table, registry_data) == []
          and f"cosmx_lung1 batch_id '{slot}' -> '902_batch5'" in ' '.join(
              mc.stale_set_problems(cerv_record, 'cervilla', moved, registry_data))
          and "selection quota_label 'cell_class' -> 'niche_class'" in mc.stale_set_problems(
              cerv_record, 'cervilla', cerv_table, relabelled),
          'a built set is current for its registry and table, stale after a change of a batch slot or the quota label')
    # The selection: per (section, quota label, eligibility) the cap smallest keys among the eligible cells
    caps = fixture.write_fixture_testbeds(root / 'testbeds_caps', status='registered',
                                          caps={'901_batch1': 1000, '902_batch0': 1000, 'cosmx_lung1': 3,
                                                'xmt1_lung1': 3})
    code, _ = call(mc.main, builder_args(fx, caps, root / 'mi_caps', ['xhs1022', 'cervilla']))
    check(code == 0, 'builder with other caps')
    small = pd.read_parquet(mi / 'cellsets' / 'xhs1022' / 'rows.parquet')
    large = pd.read_parquet(root / 'mi_caps' / 'cellsets' / 'xhs1022' / 'rows.parquet')
    check(set(small.cell_id) <= set(large.cell_id) and len(large) > len(small), 'capped selections nest')
    ok = True
    for (section, label), part in large.groupby(['section', 'niche_type']):
        cap = {'901_batch0': 1000, '901_batch1': 5, '902_batch0': 3}[section]
        expected = np.sort(part['sel_key'].to_numpy(dtype=np.uint64))[:cap]
        chosen = small[(small.section == section) & (small.niche_type == label)]['sel_key'].to_numpy(dtype=np.uint64)
        ok &= np.array_equal(np.sort(chosen), expected)
    check(ok, 'each (section, label) keeps its cap smallest uint64 keys')
    full = pd.read_parquet(mi / 'cellsets' / 'cervilla' / 'rows.parquet')
    three = pd.read_parquet(root / 'mi_caps' / 'cellsets' / 'cervilla' / 'rows.parquet')
    groups_full = full.groupby(['section', 'cell_class', 'in_shared_area']).size()
    groups_three = three.groupby(['section', 'cell_class', 'in_shared_area']).size()
    check(groups_three.to_dict() == groups_full.clip(upper=3).to_dict() and full.in_shared_area.nunique() == 2,
          'cervilla: the cap applies per (section, cell_class, in_shared_area) (eligibility groups)')
    # TERRA reads the split back; infer() returns the stub's spatial
    import embed_metatoken_modes as em
    run = fx['runs']['base_rep1']
    params = mc.read_params(run['run_folder_path'])
    folder = mi / 'cellsets' / 'h2'
    params_e = em.eval_params(params, 'terra-latest.pth.tar', 128, folder / 'split.pkl', folder / 'meta',
                              fx['record']['corpus'])
    test, selection = em.prepare_cell_set(params_e, h2)
    check(selection['cell_ids_sha256'] == json.loads((folder / 'split.pkl.json').read_text())['totals'][
        'cell_ids_sha256'], 'TERRA prepare_dataset reads split.pkl back: the rows table\'s cells, in order')
    (adata, _), _ = call(lambda: (em.infer_call(params_e, test, run['run_folder_path'], False, {}), None))
    check(np.allclose(np.asarray(adata.obsm['spatial'])[:, 0], h2['x_um']) and adata.n_obs == len(h2),
          "infer() returns the stub's spatial coordinates (the silver obsm['spatial'])")
    # split.pkl.json is written last: a failure before it leaves no record
    original = mc.write_bytes_atomic

    def failing(*args, **kwargs):
        raise OSError('disk full (test)')
    mc.write_bytes_atomic = failing
    try:
        result = raises(lambda: call(mc.main, builder_args(fx, registry, root / 'mi_fail', ['h2'])), OSError, 'disk')
    finally:
        mc.write_bytes_atomic = original
    check(result and (root / 'mi_fail' / 'cellsets' / 'h2' / 'rows.parquet').is_file()
          and not (root / 'mi_fail' / 'cellsets' / 'h2' / 'split.pkl.json').exists(),
          'split.pkl.json is written last (a failure before it leaves no record)')
    code, out = call(mc.main, builder_args(fx, registry, mi, ['h2']))
    check(code == 0 and 'exists and is current' in out and 'kept' in out,
          'an existing set that the registry and tables still give is kept without --overwrite')
    # After an R1 amendment the kept set is refused, with the fix named (rows change: --overwrite; lookups: --modes_only)
    before = snapshot(mi / 'cellsets')
    panel = amended_testbeds(registry, root / 'testbeds_panel', 'h2_sections.tsv', '902_batch0', 'panel', 'xenium_x')
    code, out = call(mc.main, builder_args(fx, panel, mi, ['h2']))
    check(code == 2 and "902_batch0 panel 'xenium_skin256' -> 'xenium_x'" in out and '--overwrite' in out,
          'a changed table column that rows.parquet copies (panel) refuses the kept set: rebuild with --overwrite')
    cap = amended_testbeds(registry, root / 'testbeds_cap', 'h2_sections.tsv', '902_batch0', 'embed_cap', '4000')
    code, out = call(mc.main, builder_args(fx, cap, mi, ['h2']))
    check(code == 2 and '902_batch0 embed_cap 1000 -> 4000' in out and '--overwrite' in out,
          'a raised embed_cap refuses the kept set')
    ref_b = amended_testbeds(registry, root / 'testbeds_ref_b', ref_list=['900_batch2', '900_batch0', '900_batch3'])
    code, out = call(mc.main, builder_args(fx, ref_b, mi, ['h2']))
    check(code == 2 and "match_token_section '900_batch3' -> '900_batch0'" in out,
          'a REF amendment that changes a resolved match_token_section (REF_b) refuses the kept set')
    ref_a = amended_testbeds(registry, root / 'testbeds_ref_a', ref_list=['900_batch1', '900_batch3', '900_batch0'])
    code, out = call(mc.main, builder_args(fx, ref_a, mi, ['h2']))
    check(code == 2 and 'modes.json' in out and '--modes_only' in out and snapshot(mi / 'cellsets') == before,
          'a REF amendment that changes only the lookups refuses the kept set: rewrite modes.json with --modes_only; '
          'the refusals write nothing')
    built_extra = {'panel_registry': panel, 'ref_a_registry': ref_a, 'ref_b_registry': ref_b}
    # Refusals: a held-out set with index rows, a held-out section not excluded, a wrong composition count
    from datasets import load_from_disk
    from terra.datasets.utils import save_precomputed_split
    corpus = load_from_disk(fx['record']['corpus'])
    heldout_rows = scan[scan.section == '901_batch0'].row.tolist()[:3]
    bad_split = root / 'bad_split.pkl'
    save_precomputed_split(corpus, sorted(index_rows.tolist() + heldout_rows), str(bad_split),
                           excluded_batch_ids=fx['record']['subset']['excluded_batch_ids'])
    args = builder_args(fx, registry, root / 'mi_bad', ['xhs1022'])
    args[args.index('--subset_split_file_path') + 1] = str(bad_split)
    code, out = call(mc.main, args)
    check(code == 2 and 'held-out set are index rows' in out, 'a held-out set with index rows is refused')
    not_excluded = root / 'not_excluded_split.pkl'
    save_precomputed_split(corpus, index_rows.tolist(), str(not_excluded), excluded_batch_ids=[])
    args[args.index('--subset_split_file_path') + 1] = str(not_excluded)
    code, out = call(mc.main, args)
    check(code == 2 and 'excluded_batch_ids' in out, "a held-out section outside the subset's excluded_batch_ids is "
                                                      'refused')
    composition = Path(builder_args(fx, registry, mi, ['town'])[builder_args(fx, registry, mi, ['town']).index(
        '--composition_file_path') + 1])
    wrong = root / 'wrong_composition.tsv'
    wrong.write_text(composition.read_text().replace('\t80\t40\t', '\t80\t39\t', 1))
    args = builder_args(fx, registry, root / 'mi_bad', ['town'])
    args[args.index('--composition_file_path') + 1] = str(wrong)
    code, out = call(mc.main, args)
    check(code == 2 and 'composition table gives 39' in out, 'index rows that differ from the composition are refused')
    # Refusals of the Cervilla set: a stored value that is not the dictionary's, no corpus-eval check, the corpus
    values = {'902_batch1': 1448}
    wrong_values = copy_dataset(fx['cervilla']['dataset'], root / 'cerv_wrong_values.dataset', batch_value_of=values)
    code, out = call(mc.main, builder_args(fx, registry, root / 'mi_bad', ['cervilla'], cervilla_dataset=wrong_values))
    check(code == 2 and 'Stored batch values differ' in out and '902_batch1' in out,
          'a stored value that differs from the dictionary is refused')
    unchecked = copy_dataset(fx['cervilla']['dataset'], root / 'cerv_unchecked.dataset', keep_check=False)
    code, out = call(mc.main, builder_args(fx, registry, root / 'mi_bad', ['cervilla'], cervilla_dataset=unchecked))
    check(code == 2 and 'corpus_eval_check.json' in out, 'a Cervilla dataset without corpus_eval_check.json is refused')
    code, out = call(mc.main, builder_args(fx, registry, root / 'mi_bad', ['cervilla'],
                                           cervilla_dataset=fx['record']['corpus']))
    check(code == 2 and 'is the corpus' in out, 'a Cervilla set on the corpus dataset is refused')
    # --modes_only: an unchanged registry leaves modes.json as it is
    before = sha256(mi / 'cellsets' / 'h2' / 'modes.json')
    code, out = call(mc.main, builder_args(fx, registry, mi, ['h2'], ['--modes_only']))
    check(code == 0 and 'modes.json unchanged' in out and sha256(mi / 'cellsets' / 'h2' / 'modes.json') == before,
          '--modes_only with an unchanged registry leaves modes.json as it is')
    modes = json.loads((mi / 'cellsets' / 'town' / 'modes.json').read_text())
    check(sorted(modes['modes']) == sorted(['REF-900_batch2', 'REF-900_batch3', 'REF-900_batch0', 'OWN', 'SWAP'])
          and modes['format'] == 'terra_metatoken_modes_v1'
          and all(set(m) == {'kind', 'lookup', 'sha256'} for m in modes['modes'].values()),
          'modes.json of town: REF x3, OWN, SWAP with their lookups and sha256')
    # --modes_only after an R1 amendment of the REF rows (on copies of the h2 and xhs1022 sets)
    amend = root / 'mi_amend'
    for s in ('h2', 'xhs1022'):
        shutil.copytree(mi / 'cellsets' / s, amend / 'cellsets' / s)
    before = snapshot(amend)
    code, out = call(mc.main, builder_args(fx, ref_a, amend, ['h2'], ['--modes_only', '--dry_run']))
    check(code == 0 and 'would write modes.json' in out and snapshot(amend) == before,
          '--modes_only --dry_run reports what it would write and writes nothing')
    code, out = call(mc.main, builder_args(fx, ref_a, amend, ['xhs1022'], ['--modes_only']))
    check(code == 2 and "['900_batch1'] were not value-checked" in out and snapshot(amend) == before,
          '--modes_only refuses a new token target that the build did not value-check (rebuild with --overwrite)')
    folder = amend / 'cellsets' / 'h2'
    old_record = json.loads((folder / 'split.pkl.json').read_text())
    code, out = call(mc.main, builder_args(fx, ref_a, amend, ['h2'], ['--modes_only']))
    new_record = json.loads((folder / 'split.pkl.json').read_text())
    new_modes = json.loads((folder / 'modes.json').read_text())['modes']
    check(code == 0 and new_record['modes_json_sha256'] == sha256(folder / 'modes.json')
          != old_record['modes_json_sha256'] and new_record['registry_sha256'] == sha256(ref_a)
          and new_record['totals'] == old_record['totals']
          and new_record['modes_only_updates'][0]['previous_modes_json_sha256'] == old_record['modes_json_sha256']
          and set(new_record['token_targets']) == {'900_batch0', '900_batch1', '900_batch3'}
          and 'REF-900_batch1' in new_modes and 'REF-900_batch2' not in new_modes,
          '--modes_only after a REF amendment: modes.json, then split.pkl.json with its sha256, the amended registry and '
          'the token targets (rows unchanged)')
    h2_amended = mc.read_table(ref_a.parent / 'h2_sections.tsv')
    loaded = em.load_cell_set(amend, 'h2', h2_amended, mc.load_registry(ref_a), new_record['token_dictionary']['sha256'])
    check(loaded['modes_json_sha256'] == new_record['modes_json_sha256'],
          'the embedding job accepts the set after --modes_only')
    code, out = call(mc.main, builder_args(fx, ref_b, amend, ['h2'], ['--modes_only']))
    check(code == 2 and 'changes the rows' in out and 'match_token_section' in out,
          '--modes_only refuses an amendment that changes the rows (a resolved match_token_section)')
    (folder / 'modes.json').write_text('{}\n')
    check(raises(lambda: em.load_cell_set(amend, 'h2', h2_amended, mc.load_registry(ref_a),
                                          new_record['token_dictionary']['sha256']), mc.Refusal,
                 'modes.json is not the one its record names'),
          'the embedding job refuses a modes.json that is not the one its record names (an unfinished --modes_only)')
    return {'registry': registry, 'draft': draft, 'mi': mi, 'index_rows': index_rows, **built_extra}


# ------------------------------------------------------------------------------------------------ the hook

def same(a, b) -> bool:
    return list(a.obs_names) == list(b.obs_names) and all(
        np.array_equal(np.asarray(a.obsm[k]), np.asarray(b.obsm[k])) for k in ('neighborhood_emb_layer_3',
                                                                                'cell_emb_layer_3'))


def test_hook(root: Path, fx: dict, built: dict):
    import importlib
    import embed_metatoken_modes as em
    import eval_utils
    from datasets import load_from_disk
    from terra.datasets.utils import save_precomputed_split
    from terra.utils import helper

    folder = built['mi'] / 'cellsets' / 'h2'
    rows = pd.read_parquet(folder / 'rows.parquet')
    with open(fx['record']['token_dictionary'], 'rb') as f:
        token_dict = pickle.load(f)
    values = sorted(set(int(v) for v in rows['batch_value']))
    module = importlib.import_module(mm.INFER_MODULE)
    for name in ('base_rep1', 'metatoken_dropout_rep1', 'no_metatk_rep1'):
        run = fx['runs'][name]
        params = mc.read_params(run['run_folder_path'])
        params_e = em.eval_params(params, 'terra-latest.pth.tar', 128, folder / 'split.pkl', folder / 'meta',
                                  fx['record']['corpus'])
        test, _ = em.prepare_cell_set(params_e, rows)
        genes, _ = call(eval_utils.resolve_eval_training_genes, 'auto', run['run_folder_path'], params,
                        logging.getLogger('test'))
        kwargs = genes.infer_kwargs()
        folder_run = run['run_folder_path']
        (plain_pad, _), _ = call(lambda: (em.infer_call(params_e, test, folder_run, False, kwargs), None))
        if run['variant'] == 'no_metatk':
            (none, hook, _), _ = call(em.run_mode, params_e, test, folder_run, mm.Mode('NONE', False), 0, kwargs)
            check(same(none, plain_pad) and hook['input_histogram'] == {} and hook['calls'] == 3
                  and hook['cells'] == len(rows), f'{name}: NONE with the monitor equals plain inference bitwise')
            continue
        (pad, hook, _), _ = call(em.run_mode, params_e, test, folder_run, mm.Mode('PAD', False), 1, kwargs)
        check(same(pad, plain_pad) and hook['input_histogram'] == {'0': len(rows)}
              and hook['output_histogram'] == {'0': len(rows)} and hook['modules'] == ['backbone.special_value_embed']
              and hook['loads'] == 1, f'{name}: PAD with the monitor equals plain PAD bitwise; the table saw only 0')
        (keep_plain, _), _ = call(lambda: (em.infer_call(params_e, test, folder_run, True, kwargs), None))
        own_mode = mm.Mode('OWN', True, {v: v for v in values})
        (own, hook, _), _ = call(em.run_mode, params_e, test, folder_run, own_mode, 1, kwargs)
        check(same(own, keep_plain), f'{name}: the OWN identity hook equals plain keep bitwise')
        check(not same(keep_plain, plain_pad), f'{name}: keep differs from PAD')
        v_a, v_ref = mm.section_value(token_dict, '902_batch0'), mm.section_value(token_dict, '900_batch2')
        lookup = {v: v for v in values}
        lookup[v_a] = v_ref
        (ref, hook, _), _ = call(em.run_mode, params_e, test, folder_run, mm.Mode('REF-900_batch2', True, lookup), 1,
                                 kwargs)
        changed = ~(np.asarray(ref.obsm['neighborhood_emb_layer_3']) == np.asarray(
            own.obsm['neighborhood_emb_layer_3'])).all(1)
        check(np.array_equal(changed, (rows.section == '902_batch0').to_numpy())
              and hook['output_histogram'][str(v_ref)] == int((rows.section == '902_batch0').sum()),
              f'{name}: REF changes only the remapped section')
        rewritten = copy_dataset(fx['record']['corpus'], root / f'rewritten_{name}.dataset',
                                 batch_value_of={'902_batch0': v_ref})
        save_precomputed_split(load_from_disk(str(rewritten)), rows['source_row'].tolist(),
                               str(root / f'rewritten_{name}.pkl'))
        params_rw = em.eval_params(params, 'terra-latest.pth.tar', 128, root / f'rewritten_{name}.pkl',
                                   folder / 'meta', rewritten)
        test_rw, _ = em.prepare_cell_set(params_rw, rows)
        (keep_rw, _), _ = call(lambda: (em.infer_call(params_rw, test_rw, folder_run, True, kwargs), None))
        check(same(ref, keep_rw), f'{name}: REF equals keep on a rewritten batch_value column, bitwise')
        partial = mm.Mode('REF-x', True, {values[0]: values[0]})
        check(raises(lambda: call(em.run_mode, params_e, test, folder_run, partial, 1, kwargs), RuntimeError,
                     'not in the lookup'), f'{name}: an id outside the lookup raises')
        check(module.load_checkpoint is helper.load_checkpoint, f'{name}: load_checkpoint is restored')
    # Nested and foreign patches are refused; one load per block
    nested = False
    try:
        with mm.metatoken_mode(mm.Mode('PAD', False), mm.N_TABLE_ROWS, 1):
            nested = raises(lambda: mm.metatoken_mode(mm.Mode('PAD', False), mm.N_TABLE_ROWS, 1).__enter__(),
                            RuntimeError, 'refusing to hook')
        no_call = False
    except RuntimeError as error:
        no_call = '0 model loads' in str(error)
    check(nested and no_call, 'a nested patch is refused; a block without an infer() call raises')
    module.load_checkpoint = lambda *args, **kwargs: None
    try:
        foreign = raises(lambda: mm.metatoken_mode(mm.Mode('PAD', False), mm.N_TABLE_ROWS, 1).__enter__(),
                         RuntimeError, 'not terra.utils.helper.load_checkpoint')
    finally:
        module.load_checkpoint = helper.load_checkpoint
    check(foreign, 'a foreign load_checkpoint is refused')
    run = fx['runs']['base_rep1']
    params = mc.read_params(run['run_folder_path'])
    params_e = em.eval_params(params, 'terra-latest.pth.tar', 128, folder / 'split.pkl', folder / 'meta',
                              fx['record']['corpus'])
    test, _ = em.prepare_cell_set(params_e, rows)

    def twice():
        with mm.metatoken_mode(mm.Mode('PAD', False), mm.N_TABLE_ROWS, 1):
            em.infer_call(params_e, test, run['run_folder_path'], False, {})
            em.infer_call(params_e, test, run['run_folder_path'], False, {})
    check(raises(lambda: call(twice), RuntimeError, '2 model loads')
          and module.load_checkpoint is helper.load_checkpoint, 'two loads in one block raise; the patch is restored')
    checkpoint = __import__('torch').load(run['checkpoint'], map_location='cpu', weights_only=False)
    trained = mm.trained_rows(checkpoint, mm.N_TABLE_ROWS)
    check(sorted(np.flatnonzero(trained).tolist()) == [1442, 1443, 1444, 1445],
          'trained_rows: the non-zero exp_avg_sq rows of the unique (1450, D) optimizer state')
    table = mc.read_table(built['registry'].parent / 'h2_sections.tsv')
    registry = mc.load_registry(built['registry'])
    lookups = mm.build_lookups(rows, {'h2': table}, registry, token_dict, 'h2')
    check(all(mm.check_trainedness(m, trained, 'h2') == [] for m in lookups.values()),
          'the fixture\'s h2 lookups pass the trainedness rules')
    bad_registry = copy.deepcopy(registry)
    bad_registry['r1']['ref_list'] = ['901_batch0', '900_batch3', '900_batch0']
    town_rows = pd.read_parquet(built['mi'] / 'cellsets' / 'town' / 'rows.parquet')
    town_table = mc.read_table(built['registry'].parent / 'town_sections.tsv')
    bad = mm.build_lookups(town_rows, {'town': town_table}, bad_registry, token_dict, 'town')
    check(any('untrained' in p for p in mm.check_trainedness(bad['REF-901_batch0'], trained, 'town')),
          'a REF row that is untrained in the run is refused')
    xhs = pd.read_parquet(built['mi'] / 'cellsets' / 'xhs1022' / 'rows.parquet')
    borrowed_trained = trained.copy()
    borrowed_trained[mm.section_value(token_dict, '901_batch0')] = True
    xhs_table = mc.read_table(built['registry'].parent / 'xhs1022_sections.tsv')
    xhs_modes = mm.build_lookups(xhs, {'xhs1022': xhs_table}, registry, token_dict, 'xhs1022')
    check(any('held-out section 901_batch0 is trained' in p
              for p in mm.check_trainedness(xhs_modes['REF-900_batch2'], borrowed_trained, 'xhs1022')),
          'a held-out source trained in the run is refused')


# ----------------------------------------------------------------------------------------- the embedding job

def outputs_ok(mi: Path, run_id: str, cell_set: str, mode: str, rows_bytes: bytes) -> bool:
    folder = mi / 'embeddings' / run_id / cell_set / mode
    record = json.loads((folder / 'record.json').read_text())
    n = len(pd.read_parquet(folder / 'obs.parquet'))
    ok = (folder / 'obs.parquet').read_bytes() == rows_bytes and record['hook']['expected_output_ok']
    for name in ('neighborhood_emb_layer_3.f16.npy', 'cell_emb_layer_3.f16.npy'):
        array = np.load(folder / name)
        meta = record['outputs'][name]
        ok &= array.shape == (n, 16) and array.dtype == np.float16 and meta['sha256'] == sha256(folder / name)
        ok &= meta['max_abs_fp16_error'] <= 1e-3 * meta['max_abs_fp32']
    return bool(ok)


def orphan_records(mi: Path) -> list:
    """record.json files whose job record (job_<lsf_job_id>.json next to the run's embeddings) is missing or holds no
    passed MONCHECK (NONE, PAD) or IDCHECK (keep modes): the hook precondition of the metric side's summary
    (summarize_metatoken_integration.Store.job_check)."""
    out = []
    for path in sorted((mi / 'embeddings').glob('*/*/*/record.json')):
        record = json.loads(path.read_text())
        job_path = path.parents[2] / f"job_{record['lsf_job_id']}.json"
        name = 'MONCHECK' if record['mode']['kind'] in mm.TOKEN_FREE_MODES else 'IDCHECK'
        if not job_path.is_file() or (json.loads(job_path.read_text()).get(name) or {}).get('pass') is not True:
            out.append(str(path))
    return out


RECORD_KEYS = {'format', 'created', 'host', 'lsf_job_id', 'code', 'terra', 'run', 'cell_set', 'token_dictionary',
               'mode', 'hook', 'inference', 'outputs'}


def test_embed(root: Path, fx: dict, built: dict):
    import embed_metatoken_modes as em
    em.device_name = lambda: 'NVIDIA L40S'
    mi, registry = built['mi'], built['registry']
    runs = fx['runs']
    token_runs = [r for r in runs.values() if r['variant'] != 'no_metatk']
    codes = {}
    for run in runs.values():
        codes[(run['run_name'], '1a')], _ = call(em.main, embed_args(fx, registry, mi, run['run_id'], '1a'))
    for run in token_runs:
        codes[(run['run_name'], '1b')], _ = call(em.main, embed_args(fx, registry, mi, run['run_id'], '1b'))
    check(all(code == 0 for code in codes.values()) and len(codes) == 15,
          'embedding job: phase 1a for the 9 runs and phase 1b for the 6 token runs')
    code, out = call(em.main, embed_args(fx, registry, mi, runs['no_metatk_rep1']['run_id'], '1b'))
    check(code == 2 and 'no modes in phase 1b' in out, 'phase 1b of a no_metatk run is refused')
    expected_modes = {'1a_A0': ['NONE'], '1a': ['PAD'],
                      '1b': {'xhs1022': ['REF-900_batch2', 'REF-900_batch3', 'REF-900_batch0'],
                             'h2': ['REF-900_batch2', 'REF-900_batch3', 'REF-900_batch0', 'MATCH'],
                             'town': ['REF-900_batch2', 'REF-900_batch3', 'REF-900_batch0', 'OWN', 'SWAP'],
                             'cervilla': ['REF-900_batch2', 'REF-900_batch3', 'REF-900_batch0', 'MATCH']}}
    ok, n_modes = True, 0
    for run in runs.values():
        for cell_set in ('xhs1022', 'h2', 'town', 'cervilla'):
            rows_bytes = (mi / 'cellsets' / cell_set / 'rows.parquet').read_bytes()
            names = list(expected_modes['1a_A0' if run['variant'] == 'no_metatk' else '1a'])
            if run['variant'] != 'no_metatk':
                names += expected_modes['1b'][cell_set]
            present = sorted(p.name for p in (mi / 'embeddings' / run['run_id'] / cell_set).iterdir())
            ok &= present == sorted(names)
            for name in names:
                ok &= outputs_ok(mi, run['run_id'], cell_set, name, rows_bytes)
                n_modes += 1
    check(ok and n_modes == 3 * 4 + 6 * (4 + 16), f'{n_modes} (run, set, mode) outputs: fp16 files of (n, 16), '
                                                  'fp16 error <= 1e-3 relative, obs.parquet = rows.parquet bytes')
    run = runs['metatoken_dropout_rep2']
    record = json.loads((mi / 'embeddings' / run['run_id'] / 'h2' / 'MATCH' / 'record.json').read_text())
    check(set(record) == RECORD_KEYS and record['format'] == 'terra_metatoken_embedding_v1',
          'record.json has the keys of schema 6.4')
    check(set(record['code']) >= {'repro_commit', 'embed_metatoken_modes.py_sha1', 'metatoken_modes.py_sha1',
                                  'metatoken_cellsets.py_sha1', 'eval_utils.py_sha1', 'modes_json_sha256'}
          and record['terra']['commit'] == COMMIT and record['terra']['gpu_name_normalized'] == 'nvidial40s'
          and record['terra']['expected_gpu'] == GPU
          and set(record['run']) >= {'run_id', 'manifest_index', 'variant', 'arm', 'replicate', 'seed', 'run_folder',
                                     'special_tokens', 'special_token_pad_ratio', 'epochs', 'read_checkpoint',
                                     'checkpoint', 'loaded_epoch'}
          and record['run']['arm'] == 'A2' and record['run']['seed'] == 2000 and record['run']['loaded_epoch'] == 3
          and set(record['run']['checkpoint']) == {'identity', 'sha256'},
          'record: code sha1s, TERRA, GPU, run (arm, seed, checkpoint identity + sha256, loaded epoch)')
    check(record['mode']['distribution'] == 'token-IN-pairing-OUT' and record['mode']['keep_special_tokens']
          and all(set(e) == {'section', 'spv_key', 'stored', 'stored_trained', 'fed', 'fed_key', 'fed_trained',
                             'n_cells'} for e in record['mode']['lookup'])
          and all(not e['stored_trained'] and e['fed_trained'] for e in record['mode']['lookup'])
          and record['token_dictionary']['n_rows'] == 1450 and record['inference']['batch_size'] == 128
          and record['inference']['emb_layers'] == [3] and record['inference']['training_genes']['applied'] is False,
          'record: mode lookup with trainedness (held-out sources untrained, targets trained), inference settings')
    pad_a1 = json.loads((mi / 'embeddings' / runs['base_rep1']['run_id'] / 'xhs1022' / 'PAD' / 'record.json')
                        .read_text())
    pad_a2 = json.loads((mi / 'embeddings' / runs['metatoken_dropout_rep1']['run_id'] / 'xhs1022' / 'PAD' /
                         'record.json').read_text())
    none = json.loads((mi / 'embeddings' / runs['no_metatk_rep3']['run_id'] / 'town' / 'NONE' / 'record.json')
                      .read_text())
    check(pad_a1['mode']['distribution'] == 'OUT' and pad_a2['mode']['distribution'] == 'IN'
          and none['mode']['distribution'] == 'IN' and none['hook']['input_histogram'] == {}
          and pad_a1['hook']['output_histogram'] == {'0': pad_a1['cell_set']['n_cells']},
          'distributions: A1 PAD out, A2 PAD and A0 NONE in; monitor histograms')
    jobs = {}
    for run in runs.values():
        for path in (mi / 'embeddings' / run['run_id']).glob('job_*.json'):
            job = json.loads(path.read_text())
            jobs[(run['run_name'], job['phase'])] = job
    checks = {key: job.get('IDCHECK' if key[1] == '1b' else 'MONCHECK') or {} for key, job in jobs.items()}
    check(len(jobs) == 15 and all(c.get('pass') and c.get('bitwise') and c.get('rows') == 16 for c in checks.values())
          and set(checks[('base_rep2', '1b')]) >= {'rows', 'plain_repeat_max_abs', 'hooked_vs_plain_max_abs',
                                                   'bitwise', 'pass'}
          and jobs[('base_rep2', '1b')]['trained_rows']['n_trained'] == 4
          and all(job['status'] == 'complete' and job['written'] == job['planned'] for job in jobs.values()),
          'job records of the 15 jobs: MONCHECK (phase 1a) and IDCHECK (phase 1b) passed bitwise; trained-row '
          'summary; status complete with every planned mode written')
    check(not orphan_records(mi) and all(json.loads(p.read_text())['lsf_job_id'].startswith('local-')
                                         for p in (mi / 'embeddings').glob('*/*/*/record.json')),
          "every record.json names its job's record job_<lsf_job_id>.json, which holds the passed check "
          "('local-<time>-<pid>' outside LSF)")
    # A complete run is skipped; --dry_run writes nothing; a missing record or a changed input re-embeds
    run_id = runs['base_rep3']['run_id']
    before = snapshot(mi)
    code, out = call(em.main, embed_args(fx, registry, mi, run_id, '1a'))
    check(code == 0 and 'nothing to do' in out and snapshot(mi) == before, 'a rerun skips the complete modes')
    (mi / 'embeddings' / run_id / 'h2' / 'PAD' / 'record.json').unlink()
    before = snapshot(mi)
    code, out = call(em.main, embed_args(fx, registry, mi, run_id, '1a', ['--dry_run']))
    check(code == 0 and 'incomplete: h2 PAD (no record)' in out and 'DRY_RUN' in out and '1 incomplete, 3 complete'
          in out and snapshot(mi) == before, '--dry_run lists the incomplete modes and writes nothing')
    original_write = em.write_npy_atomic

    def slow_write(*args, **kwargs):  # writes that take measurable time: seconds_write must include them
        time.sleep(0.06)
        return original_write(*args, **kwargs)
    em.write_npy_atomic = slow_write
    try:
        code, out = call(em.main, embed_args(fx, registry, mi, run_id, '1a'))
    finally:
        em.write_npy_atomic = original_write
    written = json.loads((mi / 'embeddings' / run_id / 'h2' / 'PAD' / 'record.json').read_text())
    job = json.loads((mi / 'embeddings' / run_id / f"job_{written['lsf_job_id']}.json").read_text())
    check(code == 0 and job['written'] == ['h2/PAD'] and len(job['skipped']) == 3,
          'only the incomplete mode is embedded again')
    check(written['inference']['seconds_write'] >= 0.1
          and job['timings'][0]['seconds_write'] == written['inference']['seconds_write'],
          'record.json seconds_write measures the writes of the mode (and the job record copies it)')
    import yaml
    changed = root / 'testbeds_gpu'
    shutil.copytree(registry.parent, changed)
    data = yaml.safe_load((changed / 'registry.yaml').read_text())
    data['inference']['gpu_model'] = 'NVIDIAA100'
    (changed / 'registry.yaml').write_text(yaml.safe_dump(data, sort_keys=False))
    args = embed_args(fx, changed / 'registry.yaml', mi, run_id, '1a', ['--dry_run'])
    args[args.index('--expected_gpu') + 1] = 'NVIDIAA100'
    code, out = call(em.main, args)
    check(code == 0 and '4 incomplete' in out and 'expected GPU changed' in out,
          'a changed input (the pinned GPU model) makes every mode incomplete')
    # Refusals
    code, out = call(em.main, embed_args(fx, built['draft'], mi, run_id, '1a'))
    check(code == 2 and 'status' in out, 'a draft registry is refused')
    unpinned = amended_testbeds(registry, root / 'testbeds_unpinned', inference={'gpu_model': None})
    code, out = call(em.main, embed_args(fx, unpinned, mi, run_id, '1a', ['--dry_run']))
    check(code == 2 and 'no inference.gpu_model' in out, 'a registered registry without inference.gpu_model is refused')
    manifest = pd.read_csv(fx['dir'] / 'manifest.tsv', sep='\t', dtype=str, keep_default_na=False)
    manifest.loc[manifest['run_id'] == run_id, 'source'] = 'minicorpus'
    manifest.to_csv(root / 'manifest_minicorpus.tsv', sep='\t', index=False)
    args = embed_args(fx, registry, mi, run_id, '1a', ['--dry_run'])
    args[args.index('--manifest_file_path') + 1] = str(root / 'manifest_minicorpus.tsv')
    code, out = call(em.main, args)
    check(code == 2 and "source 'minicorpus'" in out, 'a run of another source than the corpus is refused')
    no_refs = root / 'testbeds_no_refs'
    shutil.copytree(registry.parent, no_refs)
    data = yaml.safe_load((no_refs / 'registry.yaml').read_text())
    data['r1'].pop('ref_list')
    (no_refs / 'registry.yaml').write_text(yaml.safe_dump(data, sort_keys=False))
    code, out = call(em.main, embed_args(fx, no_refs / 'registry.yaml', mi, run_id, '1b'))
    check(code == 2 and 'r1.ref_list' in out, 'phase 1b without the registered REF rows is refused')
    code, out = call(em.main, embed_args(fx, built['panel_registry'], mi, run_id, '1a', ['--dry_run']))
    check(code == 2 and "902_batch0 panel 'xenium_skin256' -> 'xenium_x'" in out and '--overwrite' in out,
          'a cell set whose section table changed since the build is refused (rebuild it with --overwrite)')
    em.device_name = lambda: 'Tesla T4'
    code, out = call(em.main, embed_args(fx, registry, mi, run_id, '1a'))
    em.device_name = lambda: 'NVIDIA L40S'
    check(code == 2 and 'Tesla T4' in out, 'another GPU than the pinned model is refused (stubbed device name)')
    commit_file = Path(os.environ['TERRA_SRC']).parent / 'TERRA_COMMIT'
    commit_file.write_text('0' * 40 + '\n')
    try:
        code, out = call(em.main, embed_args(fx, registry, mi, run_id, '1a'))
    finally:
        commit_file.write_text(COMMIT + '\n')
    check(code == 2 and 'expected f025864e' in out, 'another TERRA commit is refused')
    args = embed_args(fx, registry, mi, run_id, '1a')
    args[args.index('--expected_terra_commit') + 1] = '1' * 40
    code, out = call(em.main, args)
    check(code == 2 and 'terra_commit' in out, "an --expected_terra_commit that is not the registry's is refused")
    check_file = Path(fx['cervilla']['dataset']) / 'corpus_eval_check.json'
    emb = mi / 'embeddings' / run_id
    for cell_set in ('h2', 'cervilla'):
        (emb / cell_set / 'PAD' / 'record.json').unlink()
    check_file.rename(check_file.with_suffix('.moved'))
    before = snapshot(mi)
    try:
        code, out = call(em.main, embed_args(fx, registry, mi, run_id, '1a'))
    finally:
        check_file.with_suffix('.moved').rename(check_file)
    check(code == 2 and 'corpus_eval_check.json' in out and snapshot(mi) == before,
          'a Cervilla dataset without corpus_eval_check.json is refused before anything is written (h2 PAD included)')
    # A job that fails part-way keeps the job record that its written modes name (status failed, the passed check)
    original_mode = em.run_mode
    cervilla_path = str(fx['cervilla']['dataset'])

    def failing_on_cervilla(params, *args, **kwargs):
        if str(params['data']['tokenized_data_folder_path']) == cervilla_path:
            raise RuntimeError('simulated failure in a later cell set')
        return original_mode(params, *args, **kwargs)
    em.run_mode = failing_on_cervilla
    os.environ['LSB_JOBID'] = '111'
    try:
        failed = raises(lambda: call(em.main, embed_args(fx, registry, mi, run_id, '1a')), RuntimeError, 'simulated')
    finally:
        em.run_mode = original_mode
        os.environ.pop('LSB_JOBID')
    job = json.loads((emb / 'job_111.json').read_text())
    check(failed and json.loads((emb / 'h2' / 'PAD' / 'record.json').read_text())['lsf_job_id'] == '111'
          and not (emb / 'cervilla' / 'PAD' / 'record.json').exists() and job['status'] == 'failed'
          and job['written'] == ['h2/PAD'] and job['MONCHECK']['pass'] is True and 'simulated' in job['error'],
          'a job that fails part-way leaves its job record: status failed, the passed MONCHECK, the modes it wrote')
    os.environ['LSB_JOBID'] = '222'
    try:
        code, _ = call(em.main, embed_args(fx, registry, mi, run_id, '1a'))
    finally:
        os.environ.pop('LSB_JOBID')
    job = json.loads((emb / 'job_222.json').read_text())
    check(code == 0 and job['status'] == 'complete' and job['written'] == ['cervilla/PAD']
          and 'h2/PAD' in job['skipped'] and not orphan_records(mi),
          'the resubmitted job embeds the rest; every record.json still names a job record with its passed check')
    other = copy_dataset(fx['cervilla']['dataset'], root / 'cerv_other_record.dataset',
                         record_update={'rank_tie_break_norm_factor': 'mean'})
    mi_other = root / 'mi_other_record'
    code, _ = call(mc.main, builder_args(fx, registry, mi_other, ['cervilla'], cervilla_dataset=other))
    shutil.copytree(mi / 'cellsets' / 'h2', mi_other / 'cellsets' / 'h2')
    code, out = call(em.main, embed_args(fx, registry, mi_other, run_id, '1a', ['--cell_sets', 'cervilla']))
    check(code == 2 and 'not tokenized as' in out,
          "check_eval_tokenization refuses a Cervilla dataset whose record is not the run's corpus record")
    # A failing check exits 3 and writes nothing
    (mi / 'embeddings' / run_id / 'town' / 'PAD' / 'record.json').unlink()
    original = em.run_mode

    def perturbed(*args, **kwargs):
        adata, record, seconds = original(*args, **kwargs)
        adata.obsm['neighborhood_emb_layer_3'] = np.asarray(adata.obsm['neighborhood_emb_layer_3']) + 1e-3
        return adata, record, seconds
    em.run_mode = perturbed
    before = snapshot(mi)
    try:
        code, out = call(em.main, embed_args(fx, registry, mi, run_id, '1a'))
    finally:
        em.run_mode = original
    check(code == 3 and 'MONCHECK FAIL' in out and snapshot(mi) == before,
          'a MONCHECK that differs from plain inference exits 3 and writes nothing')
    code, _ = call(em.main, embed_args(fx, registry, mi, run_id, '1a'))
    check(code == 0, 'the run completes once the check passes')
    # --modes_only refuses once keep modes used the current modes.json and the lookups would change
    data = yaml.safe_load(registry.read_text())
    data['r1']['ref_list'] = ['900_batch3', '900_batch2', '900_batch1']
    amended = root / 'testbeds_amended'
    shutil.copytree(registry.parent, amended)
    (amended / 'registry.yaml').write_text(yaml.safe_dump(data, sort_keys=False))
    code, out = call(mc.main, builder_args(fx, amended / 'registry.yaml', mi, ['town'], ['--modes_only']))
    check(code == 2 and 'used another modes.json' in out,
          '--modes_only refuses to change a modes.json that keep-mode embeddings used')


# --------------------------------------------------------------------------------- tables and farm checks

def test_section_tables(root: Path):
    out = root / 'tables'
    result = subprocess.run([sys.executable, '-B', str(TESTBEDS / 'build_section_tables.py'), '--repo_root',
                             str(REPO_ROOT), '--output_folder_path', str(out)], capture_output=True, text=True)
    check(result.returncode == 0 and 'checks passed' in result.stdout,
          'build_section_tables.py runs and its asserts hold (H2 / T-own counts, pairs, 36 H1 sections, SWAP, roles)')
    check(all((out / name).read_bytes() == (TESTBEDS / name).read_bytes() for name in TABLES),
          'build_section_tables.py reproduces the committed tables')
    tables = {name: list(csv.DictReader(open(TESTBEDS / name), delimiter='\t')) for name in TABLES[:4]}
    check(all({'section', 'role', 'embed_cap', 'in_contrasts'} <= set(rows[0]) for rows in tables.values())
          and {'tech_group', 'tech_batch', 'panel', 'donor', 'disease', 'state'}
          <= set(tables['xhs1022_sections.tsv'][0])
          and {'panel', 'donor', 'timepoint', 'match_token_section'} <= set(tables['h2_sections.tsv'][0])
          and {'panel', 'donor', 'state', 'pair_id', 'swap_token_section', 'in_published_object'}
          <= set(tables['town_sections.tsv'][0]), 'the tables carry the consumer columns of the spec')
    caps = {(name, r['role'], r['embed_cap']) for name, rows in tables.items() for r in rows}
    check({c[2] for c in caps} == {'0', '250', '1000'}, 'embed caps are 0, CAP_OTHER 250 or CAP_SCORED 1000')
    candidates = list(csv.DictReader(open(TESTBEDS / 'match_candidates.tsv'), delimiter='\t'))
    check({(r['cervilla_platform'], r['cervilla_tumour']) for r in candidates} == {
        (p, t) for p in ('cosmx', 'xmt1', 'xmt2', 'x5k') for t in ('Breast', 'Lung', 'Colorectal')}
          and all(r['candidate_sections'] and r['priority'] in ('1', '2') for r in candidates),
          'match_candidates.tsv lists candidates for every Cervilla (platform, tumour)')


# The R1 state of the committed registry and tables (the rule outcomes, the amendments B1-B6 approved on 2026-12-15 and
# B7, the Cervilla label revision of SPEC 9.4, adopted on 2026-12-17 by the decision rule the user approved at about
# 05:14 GMT, before the diagnostic's report was read: rule 2), registered by the R1 commit (status registered) with
# R1-c, R1-d, the Cervilla MATCH of R1-f and the Cervilla labels that the user kept (r1.cervilla_labels)
R1_REF_LIST = ['1011_batch14', '1011_batch1', '1011_batch15']
MATCH_CYCLE = {'BK18': 'BK20', 'BK20': 'BK21', 'BK21': 'BK27', 'BK27': 'BK18'}
MATCH_256 = {'BK18': '1009_batch12', 'BK20': '1009_batch15', 'BK21': '1009_batch2', 'BK27': '1009_batch16'}
# Canonical sha256 (sorted-key JSON) of parts of the R0 registry (317626bb) that R1 must not change: the rules block and
# the Cervilla definitions (cell_sets.cervilla and the cervilla_* contrasts; R1-c (xmt1) and R1-d (the shared area)
# leave them as registered at R0)
R0_RULES_SHA256 = '2abc5161e3913d84afc96ac15e08da23f69303de54c95a58fbb8c935da0235b4'
R0_CERVILLA_SHA256 = '6bc80dc47656b73e0874f0d13359526bd6ff1bfaba102124a05398ae6f4424d7'
# B7's evidence: the sha256 of the diagnostic JSON of job 905746 and of the backed-up step-5 outputs (R0 labels)
B7_SHA256 = ['86eccc4a99a20fc5619f1e3f9ae6d5947eddac79675ff639e6ecdda665b73b25',  # diagnose_cervilla_labels_905746.json
             '53783d171699abe33b227a5bac28f18d48a5a539dd2b8d639a08a632ed8071c7',  # cervilla_xc_3p_sections.json
             '98109129f422abf18c72a65b4a4e3442e8c5e31eef1392a1d8fe847dae1108b8',  # cervilla_xc_3p_label_qc.tsv
             '91109bafa138de1136b76d77cf905f41f579a79dc29879e34640349d45b0ca6a',  # cervilla_xc_3p_overlap_check.tsv
             '70a21f639506c962ae2a52ca106a3e515cea1dc84ab372cfb50c6044e1c3b4ad']  # cervilla_xc_3p.done
# R1-a's recheck on the 17 primaries that B1 leaves (job 718168): the sha256 of its report farm_checks_r1a_17.json
R1A_17_REPORT_SHA256 = '8f05eea2ff8fde7fe96efa68811cc91989e01b4097193bf51939688e31d1fb68'
# R1-f, Cervilla: r1.cervilla_match (= cervilla_sections.tsv match_token_section since R1) and that table's sha256
R1_CERVILLA_MATCH = {'cosmx_breast': '59_batch2', 'cosmx_lung': '59_batch2', 'cosmx_colorectal': '61_batch0',
                     'xmt1_breast': '29_batch0', 'xmt1_lung': '29_batch0', 'xmt1_colorectal': '29_batch0',
                     'xmt2_breast': '28_batch0', 'xmt2_lung': '28_batch0', 'xmt2_colorectal': '28_batch0',
                     'x5k_breast': '81_batch0', 'x5k_lung': '1021_batch0', 'x5k_colorectal': '81_batch0'}
R1_CERVILLA_TABLE_SHA256 = 'a0a32fb79cb4e864ea8f45daa8f9c84e545b2b19e4ef195845a0ff250c3cc343'
# The registered Cervilla labels (r1.cervilla_labels; B7, kept by the user on 2026-12-18): the stored outputs of the
# prep rerun 70450 (export 638245c2, on an AVX-512 host), the diagnostic 905746 that decided B7 and its rerun 125394;
# SPEC 9.4's one label revision is used
R1_CERVILLA_LABELS = {
    'decision': 'B7', 'spec_revision_used': True, 'diagnostic_job': 905746, 'diagnostic_json_sha256': B7_SHA256[0],
    'prep_job': 70450, 'prep_date': '2026-12-18', 'prep_host': 'node-10-4-1',
    'export_commit': '638245c2735571f5a17c32b26443814d33ebd945',
    'label_code_sha1': 'ad8cf50d5d39b2e31987e320ada4f9a60665542f',
    'outputs_sha256': {
        'cervilla_xc_3p_sections.json': 'cd3dac2219d6071b4dd01424209f2346fc0a13e5445086c5b6aa24480e764f64',
        'cervilla_xc_3p_label_qc.tsv': '1687ff913873f6a0d6a55f4586dc7fa769bdcd1c95a5d41b6e35bb61b22bad74',
        'cervilla_xc_3p_overlap_check.tsv': 'c1d806e41cc10682a8003d70b0baca145de578fbcef96532aef138bb646509cb',
        'cervilla_xc_3p.done': '0a35624bdcad20eb7982bcf42f0ecd1e782aa48c8401f263c25bc23f4eacd679'},
    'diagnostic_rerun_job': 125394,
    'diagnostic_rerun_json_sha256': '62077136d87fa053950f43d33dfc06c6dc960dc2b0982688b6034d321eb39093',
    'model_output_read': False}
# ... and its text fields (the rerun's outcome, the CPU dependence of 19 calls, the contrasts affected, the decision,
# the V0 recheck note); the canonical sha256 of the whole mapping pins them as registered
R1_CERVILLA_LABEL_TEXTS = ('diagnostic_rerun_outcome', 'cpu_dependence', 'affects', 'user_decision', 'v0_recheck')
R1_CERVILLA_LABELS_SHA256 = 'ea8f9dd17322cc601d02261cfaf574fa7b251c0a274b311621123e2ae60ee086'
CERVILLA_LABEL_CODE = REPO_ROOT / 'analysis' / 'ablation' / 'ablation_pipeline' / 'cervilla_labels.py'
# R2 (status calibrated; the R1 keys unchanged): r2 records the calibration of farm22 job 338851 (calibration.json
# sha256, made on the R1 export a8648c98) and the gate it printed; the calibration pins the sha1 of
# metatoken_decision.py and summarize_metatoken_integration.py and the registry_rules_sha256 of the registry without
# status and r2
R2_CALIBRATION_SHA256 = '19f59d3fc0c2a64cee6fed319899ca21533b27de5e40d9f2b4d804e894550fc0'
R2_GATE = {'X': {'extend_to_5_seeds': False, 'skipped': 'not testable'},
           'P': {'extend_to_5_seeds': False, 'skipped': 'not testable'}, 'family': False}
R2_RULE_SHA1 = '79bc5fa95b19fea6a7856ececb140156a2d2cdff'
R2_SUMMARY_SHA1 = '052d83fa1ca63b9dc40322e363a730cc9768daba'
R2_REGISTRY_RULES_SHA256 = '70be1ff3541f78cd439eda57149731e2761ff27a5a15148f8488b1b1b050e315'
# ... the seeds decision as printed, and the keys of r2: the printed block, the answer to U9 (r1.answers.U9 stays
# 'decided at R2': r1 is inside registry_rules_sha256) and the records for the reader (no post_reading_registration)
R2_SEEDS_DECISION = '3 seeds (the family gate did not fire)'
R2_KEYS = ['calibration_sha256', 'gate', 'seeds_decision', 'gate_override', 'u9', 'calibration', 'untestable_primaries',
           'harmony_anchor', 'reporting', 'disclosures', 'metric_code']
# metatoken_r2_code.sha1: the sha1 of the metric and summary code at R1 (a8648c98), which R2 leaves unchanged; the A0
# metric files of jobs 331815-331817 record the first two, the calibration the decision rule and the summary
R2_CODE_SHA1 = {
    'analysis/inference/metatoken_integration_metrics.py': 'aabd134b16e1d6e42ca8ae6bfb143745f23c5d98',
    'analysis/inference/metatoken_metrics_core.py': '0072119fec1b244ed617a31a507ac1be804fbba0',
    'analysis/inference/eval_utils.py': '6b8edc4ef2a4d746f831a9f43b340a1750dbea91',
    'analysis/ablation/ablation_pipeline/evaluate_ablation_run.py': 'c2bcacbc5966624d874f3ccc9c5e2d9a92fa5438',
    'analysis/ablation/ablation_pipeline/ablation_utils.py': '76de557ac5b4744177feb98c9fdcb5498b219367',
    'analysis/inference/metatoken_decision.py': '79bc5fa95b19fea6a7856ececb140156a2d2cdff',
    'analysis/inference/summarize_metatoken_integration.py': '052d83fa1ca63b9dc40322e363a730cc9768daba',
    'analysis/inference/submit_metatoken_metrics.sh': 'd4d4b0a2c77d9ba5e565063df2e871eb195b8230',
    'analysis/inference/metatoken_integration_metrics.lsf': '513710798b9b56b506bd4c4aad56b28a6357fbc0',
    'analysis/inference/metatoken_integration.env': 'dad6e4c8f120ae6506ea62ed158d5bc36024a20b',
    'analysis/ablation/ablation_pipeline/datasets/corpus_sub0p1pct.env': '5b248f67b195aa19200298a2bbf056c97910d30c'}
# The versions record of all A0 metric files (metatoken_integration_metrics.package_versions in the farm venv), and
# the venv's scanpy (imported by evaluate_ablation_run.py, used by no endpoint, not recorded; farm check of 2026-12-14)
R2_A0_VERSIONS = {'numpy': '2.2.6', 'scipy': '1.15.3', 'sklearn': '1.7.2', 'scib_metrics': '0.5.6', 'jax': '0.6.2',
                  'pynndescent': '0.6.0', 'harmonypy': '0.0.10', 'pandas': '2.3.3'}
R2_FARM_SCANPY = '1.11.5'


def canonical_sha256(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode('utf-8')).hexdigest()


def test_r1_state():
    """The R1 registration: registry.yaml (r1 filled, status calibrated since R2; label keys, gpu_model, TG4 batches;
    R1-c, R1-d and the registered Cervilla labels), the section tables as build_section_tables.py's R1 block writes
    them, and cervilla_sections.tsv with the Cervilla MATCH of R1-f that the R1 commit set from r1.cervilla_match (the
    script does not write that table), read the way the consumers read them (the farm checks' sets, metatoken_cellsets
    targets and table values, metatoken_modes lookups)."""
    import yaml
    import metatoken_farm_checks as fc
    registry = yaml.safe_load((TESTBEDS / 'registry.yaml').read_text())
    r1, contrasts = registry['r1'], registry['contrasts']
    tables = {name: list(csv.DictReader(open(TESTBEDS / name), delimiter='\t')) for name in TABLES[:4]}
    x22, h2, town, refs = (tables[f'{n}.tsv'] for n in ('xhs1022_sections', 'h2_sections', 'town_sections',
                                                        'ref_candidates'))
    by = {r['section']: r for rows in (x22, h2, town) for r in rows}

    def with_role(rows, role):
        return sorted((r['section'] for r in rows if r['role'] == role), key=mc.section_sort_key)
    # What R1 must leave as registered at R0
    cervilla = {'cell_set': registry['cell_sets']['cervilla'],
                'contrasts': {k: v for k, v in contrasts.items() if k.startswith('cervilla')}}
    check(canonical_sha256(registry['rules']) == R0_RULES_SHA256 and canonical_sha256(cervilla) == R0_CERVILLA_SHA256
          and registry['status'] == 'calibrated' and registry['r1']
          and registry['r2']['calibration_sha256'] == R2_CALIBRATION_SHA256 and registry['r2']['gate_override'] is None
          and list(registry['r2']) == R2_KEYS,
          'R1: the rules block and the Cervilla definitions are those of R0 (sha256 pins); R2: status calibrated, r1 '
          'filled, r2 with the calibration sha256, no gate override and no post_reading_registration (the R2 keys)')
    # R1-a, B6: the label keys
    check(registry['cell_sets']['h2']['quota_label'] == contrasts['h2_5k_vs_256']['label_key'] == r1['h2_label_key']
          == 'cell_type' and contrasts['h2_5k_vs_256_celltype']['label_key'] == 'niche_type'
          and r1['h2_label_fact'] == {'primary_sections': 19, 'niche_type': 3, 'cell_type': 15}
          and r1['h2_label_fact_after_b1'] == {'primary_sections': 17, 'niche_type': 3, 'cell_type': 15}
          and r1['h2_label_fact_after_b1_report_sha256'] == R1A_17_REPORT_SHA256,
          'R1-a: H2 label cell_type (h2 quota label and h2_5k_vs_256, which stays nested), niche_type in the '
          'secondary; the fact on the 19 R0 primaries (3 vs 15 labels) and its recheck on the 17 after B1 (job '
          '718168: 3 vs 15, report sha256)')
    check(contrasts['town_pairs']['label_key'] == registry['mechanism']['label_key'] == 'cell_type'
          and registry['cell_sets']['town']['quota_label'] == 'niche_type'
          and all(c['label_key'] == 'niche_type' for k, c in contrasts.items() if k.startswith('xhs1022')),
          'B6: town_pairs and the mechanism read cell_type; the town quota label and the xhs1022 labels stay '
          'niche_type')
    # The recorded facts and answers
    check(r1['farm_check_report_sha256'] == 'e76185dd8e4392e761bcd56ab4f110bb4634e50e51bb0bf102ac9053e37a1ce0'
          and r1['regions_report_sha256'] == '17812eab08a059aaede9473d80fd74c35ccb8852220d27d2df2ce8a390cd871d'
          and r1['terra_commit'] == registry['inference']['terra_commit'] == COMMIT
          and r1['sesoi_anchor'] == 'harmony' and r1['harmonypy_version'] == '0.0.10'
          and r1['scib_metrics_version'] == '0.5.6'
          and r1['composition_file_path'].endswith('_subsample_train_sub0p1pct_composition.tsv')
          and r1['cervilla_mt'] == 'xmt1' and r1['shared_area_applied'] is True
          and [a['id'] for a in r1['amendments']] == ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7']
          and all(a['change'] and a['reason'] and a['evidence'] for a in r1['amendments'])
          and set(r1['answers']) == {'U1', 'U2', 'U3', 'U7', 'U8', 'U9', 'U14', 'U15', 'U16'},
          'r1: the farm-check and regions report sha256, TERRA commit, SESOI anchor and package versions, the '
          'composition table; R1-c xmt1, R1-d true; amendments B1-B7 with reason and evidence; the answers')
    # R1-c, R1-d: the outcomes the R0 Cervilla definitions were written for (claim X compares CosMx with xmt1 in the
    # shared area; xmt2 stays in the _alt contrast), so the R0_CERVILLA_SHA256 pin above holds unchanged
    check(contrasts['cervilla_cosmx_vs_mt']['batches'] == contrasts['cervilla_cosmx_vs_mt_niche']['batches']
          == ['cosmx', r1['cervilla_mt']] and contrasts['cervilla_cosmx_vs_mt_alt']['batches'] == ['cosmx', 'xmt2']
          and contrasts['cervilla_cosmx_vs_mt']['filter'] == contrasts['cervilla_cosmx_vs_mt_niche']['filter']
          == {'in_shared_area': r1['shared_area_applied']}
          and registry['cell_sets']['cervilla']['eligibility'] == ['in_shared_area'],
          'R1-c / R1-d: the claim X contrasts compare cosmx with r1.cervilla_mt (xmt1) inside the shared area '
          '(filter in_shared_area true), xmt2 in cervilla_cosmx_vs_mt_alt, as registered at R0')
    # The registered Cervilla labels (B7, kept by the user): the stored outputs of the prep rerun 70450 (sha256), the
    # label code of this tree (sha1 of the prep record), the rerun 125394 of the diagnostic and the CPU dependence of
    # its 19 x5k_colorectal calls
    labels = r1['cervilla_labels']
    check({k: labels.get(k) for k in R1_CERVILLA_LABELS} == R1_CERVILLA_LABELS
          and set(labels) == set(R1_CERVILLA_LABELS) | set(R1_CERVILLA_LABEL_TEXTS)
          and canonical_sha256(labels) == R1_CERVILLA_LABELS_SHA256
          and hashlib.sha1(CERVILLA_LABEL_CODE.read_bytes()).hexdigest() == labels['label_code_sha1']
          and all(s in labels['diagnostic_rerun_outcome']
                  for s in ('exit 3', 'only on x5k_colorectal', 'differ in 19 cells', '2,619,042 of 2,619,061',
                            '20 strata, 28,008', '7 strata, 8,524'))
          and all(s in labels['cpu_dependence'] for s in ('183,704 of 3,000,000', 'call_min_score 0.20'))
          and labels['affects'].startswith('only the secondary cervilla_mt_vs_5k')
          and all(s in labels['user_decision'] for s in ("'Keep, then step 6'", '17:44 GMT'))
          and all(s in labels['v0_recheck'] for s in ('AVX-512', 'node-10-4-1', 'AMD EPYC 7713', '19 x5k_colorectal')),
          'r1.cervilla_labels: B7 (diagnostic 905746; SPEC 9.4 revision used), the stored labels of prep 70450 (export '
          '638245c2, node-10-4-1; the sha256 of its 4 outputs; cervilla_labels.py sha1 = this tree), the rerun 125394 '
          '(exit 3: V0 differs only in 19 x5k_colorectal calls, the CPU path), the user decision keep, the V0 recheck '
          'note; no model output read; the canonical sha256 of the mapping')
    # B7: the one label revision of SPEC 9.4 (call-only), decided on the diagnostic job 905746 by the rule the user
    # approved before its report was read; it changes the Cervilla prep, not the section tables or the R0 definitions
    b7 = r1['amendments'][-1]
    check('final_classes' in b7['change'] and 'cell_class_call' in b7['change'] and 'before step 6' in b7['change']
          and '05:14 GMT' in b7['reason'] and 'job 905746' in b7['evidence']
          and 'No model output read' in b7['evidence'] and all(s in b7['evidence'] for s in B7_SHA256),
          'B7: call-only Cervilla labels (final_classes, prep rerun before step 6), the pre-approved rule applied to '
          'job 905746; its evidence holds the sha256 of the diagnostic JSON and of the four backed-up R0-label outputs')
    sha = r1['match_tables_sha256']
    check(set(sha) == {'xhs1022_sections.tsv', 'h2_sections.tsv', 'town_sections.tsv', 'ref_candidates.tsv',
                       'dataset_label_keys.tsv', 'match_candidates.tsv', 'cervilla_sections.tsv'}
          and all(sha256(TESTBEDS / name) == value for name, value in sha.items())
          and sha['cervilla_sections.tsv'] == R1_CERVILLA_TABLE_SHA256,
          'r1.match_tables_sha256 are the committed tables (all 7; cervilla_sections.tsv with the MATCH of R1-f)')
    # R1-e, R1-f: the REF rows; the MATCH of h2_sections.tsv is r1.h2_match (REF_b written as its row), the MATCH cycle
    # unchanged (1009_batch2 the token of the BK20 256-panel sections)
    tables_df = {s: mc.read_table(TESTBEDS / f'{s}_sections.tsv') for s in ('xhs1022', 'h2', 'town')}
    embedded_h2 = [r for r in h2 if int(r['embed_cap']) > 0]
    check(r1['ref_list'] == R1_REF_LIST and mm.ref_sections(registry) == R1_REF_LIST
          and mm.resolve_token_section('REF_b', registry) == '1011_batch1'
          and {r['section']: r['match_token_section'] for r in embedded_h2} == r1['h2_match']
          and {r['section']: mc.table_values('h2', tables_df['h2'], registry, r['section'])['match_token_section']
               for r in embedded_h2} == r1['h2_match']
          and all(r1['h2_match'][r['section']] == ('1011_batch1' if r['panel'] == 'xenium_prime5k'
                                                   else MATCH_256[MATCH_CYCLE[r['donor']]]) for r in embedded_h2)
          and [s for s, t in r1['h2_match'].items() if t == '1009_batch2'] == ['1009_batch6', '1009_batch7'],
          'R1-e / R1-f: r1.ref_list; h2_sections.tsv match_token_section = r1.h2_match (5K: REF_b = 1011_batch1; '
          '256: the unchanged donor cycle, 1009_batch2 the MATCH token of 1009_batch6/7)')
    match_rows = [r for r in refs if r['match_role']]
    farm_tables, sets, _ = fc.load_tables(TESTBEDS)
    check([r['section'] for r in match_rows] == list(MATCH_256.values()) == sets['MATCH256']
          and all(r['role'] == 'target' and r['embed_cap'] == '0' for r in refs) and sets['REF'][:3] == R1_REF_LIST,
          'ref_candidates.tsv: the 4 MATCH_256 donors (1009_batch2 included) and the REF order of R1-e')
    # R1-f, Cervilla: the R1 commit wrote r1.cervilla_match into cervilla_sections.tsv (match_token_section; the other
    # columns as at R0); test_prepare_cervilla_data.py compares the column with r1.cervilla_match too
    cervilla_rows = list(csv.DictReader(open(TESTBEDS / 'cervilla_sections.tsv'), delimiter='\t'))
    candidates = fc.read_match_candidates(TESTBEDS / 'match_candidates.tsv')
    check(r1['cervilla_match'] == R1_CERVILLA_MATCH
          and list(r1['cervilla_match']) == [r['section'] for r in cervilla_rows]
          and all(r1['cervilla_match'][r['section']] in [s for _, secs in candidates[(r['platform'], r['tumour'])]
                                                         for s in secs] for r in cervilla_rows)
          and {r['section']: r['match_token_section'] for r in cervilla_rows} == r1['cervilla_match'],
          'R1-f, Cervilla: r1.cervilla_match, one candidate of match_candidates.tsv per Cervilla section, is the '
          'match_token_section of cervilla_sections.tsv')
    # ... read the way the cell-set builder and the keep modes read it: the 6 MATCH targets of the 12 sections, and
    # MATCH fed with r1.cervilla_match (the stored keys are the borrowed slots)
    cervilla_df = mc.read_table(TESTBEDS / 'cervilla_sections.tsv')
    cervilla_targets = mc.target_sections(registry, {'cervilla': cervilla_df}, True)
    slots = list(cervilla_df['borrowed_slot'])
    keys = sorted({f'spv_{s}' for s in cervilla_targets} | set(slots))
    cervilla_dict = {'<pad>': 0, '<mask>': 1, '<cls_0>': 2, **{key: 3 + i for i, key in enumerate(keys)}}
    cervilla_rows_df = pd.DataFrame({'section': list(cervilla_df['section']), 'spv_key': slots,
                                     'batch_value': [cervilla_dict[k] - mm.spv_subtract(cervilla_dict) for k in slots]})
    cervilla_lookups = mm.build_lookups(cervilla_rows_df, {'cervilla': cervilla_df}, registry, cervilla_dict,
                                        'cervilla')
    check(set(cervilla_targets) == set(R1_REF_LIST) | set(R1_CERVILLA_MATCH.values())
          and all(cervilla_targets[t].count('MATCH cervilla') == list(R1_CERVILLA_MATCH.values()).count(t)
                  for t in set(R1_CERVILLA_MATCH.values()))
          and all(mc.table_values('cervilla', cervilla_df, registry, s)['match_token_section'] == t
                  for s, t in R1_CERVILLA_MATCH.items())
          and list(cervilla_lookups) == [f'REF-{s}' for s in R1_REF_LIST] + ['MATCH']
          and {e['section']: e['fed_key'] for e in cervilla_lookups['MATCH'].entries}
          == {s: f'spv_{t}' for s, t in R1_CERVILLA_MATCH.items()},
          'the consumers on the R1 Cervilla table: metatoken_cellsets targets (REF x3 and the 6 MATCH targets) and '
          'table values, metatoken_modes.build_lookups (REF x3, MATCH fed with r1.cervilla_match)')
    # B1: claim P keeps 17 primary sections (6 x 5K, 11 x 256), every H2 donor on both panels
    primaries = with_role(h2, 'primary')
    check(primaries == sets['H2_PRIMARY'] and len(primaries) == 17
          and sum(s.startswith('1000_') for s in primaries) == 6
          and with_role(h2, 'excluded') == ['1009_batch8', '1009_batch9']
          and all(by[s]['embed_cap'] == '0' and by[s]['in_contrasts'] == '' and by[s]['match_token_section'] == ''
                  and 'R1 amendment B1: ' in by[s]['note'] for s in ('1009_batch8', '1009_batch9'))
          and {by[s]['donor'] for s in primaries if s.startswith('1009_')} == set(MATCH_CYCLE)
          and {'1009_batch10', '1009_batch11'} <= set(primaries) and set(r1['h2_match']) == set(primaries),
          'B1: 1009_batch8/9 excluded (embed_cap 0, no contrast, no MATCH token); 17 H2 primaries, every donor on both '
          'panels (BK27 keeps 1009_batch10/11); r1.h2_match covers exactly them')
    # B2, B3: the technical groups
    tg = sets['H1_TG']
    check(tg['TG1'] == ['1022_batch0', '1022_batch15'] and tg['TG2'] == ['1022_batch1', '1022_batch14']
          and [by[s]['tech_batch'] for s in tg['TG1'] + tg['TG2']] == ['run_A', 'run_B'] * 2
          and all(by[s]['in_contrasts'] == f"xhs1022_{by[s]['tech_group'].lower()}" and by[s]['embed_cap'] == '1000'
                  for s in tg['TG1'] + tg['TG2'])
          and all(by[s]['role'] == 'excluded' and by[s]['embed_cap'] == '0' and not by[s]['tech_group']
                  and not by[s]['in_contrasts'] and by[s]['note'].startswith('R1 amendment B3')
                  for s in ('1022_batch2', '1022_batch3')),
          'B3: TG1 = 1022_batch0 (run_A) vs 1022_batch15 (run_B), TG2 = 1022_batch1 vs 1022_batch14; 1022_batch2/3 '
          'excluded (embed_cap 0, no technical group)')
    check('1022_batch30' not in contrasts['xhs1022_tg4']['batches'] and contrasts['xhs1022_tg4']['batches'] == tg['TG4']
          and len(tg['TG4']) == 8 and contrasts['xhs1022_tg3']['batches'] == tg['TG3']
          and by['1022_batch30']['role'] == 'excluded' and by['1022_batch30']['embed_cap'] == '0'
          and not by['1022_batch30']['tech_group'] and by['1022_batch30']['note'].startswith('R1 amendment B2')
          and len(sets['H1']) == 33 and not {'1022_batch2', '1022_batch3', '1022_batch30'} & set(sets['H1']),
          'B2: 1022_batch30 excluded (embed_cap 0, no technical group) and out of the xhs1022_tg4 batches (8 = the '
          'TG4 sections of the table); 33 labelled held-out sections stay in use')
    # B4, B5: the town set
    pairs = {p: sorted(s, key=mc.section_sort_key) for p, s in sets['PAIRS'].items()}
    embedded = [r for r in town if int(r['embed_cap']) > 0]
    check(pairs == {'NL_BK18': ['1000_batch4', '1009_batch12'], 'NL_BK20': ['1000_batch8', '1009_batch15'],
                    'NL_BK27': ['1000_batch9', '1009_batch16']}
          and with_role(town, 'pair') == sorted((s for v in pairs.values() for s in v), key=mc.section_sort_key)
          and with_role(town, 'excluded') == ['1000_batch14', '1009_batch2', '1011_batch12', '1011_batch13']
          and all(by[s]['embed_cap'] == '0' and not by[s]['pair_id'] and not by[s]['swap_token_section']
                  and not by[s]['in_contrasts'] for s in with_role(town, 'excluded'))
          and all(by[s]['note'].startswith('R1 amendment B4') for s in ('1000_batch14', '1009_batch2'))
          and 'it stays the MATCH_256 token of 1009_batch6, 1009_batch7' in by['1009_batch2']['note']
          and len(sets['TOWN_PRIMARY']) == 27 and len(embedded) == 34,
          'B4: 3 town pairs (NL_BK21 dropped); 1000_batch14 and 1009_batch2 excluded (embed_cap 0, pair and SWAP '
          'cleared; town_role primary kept for the R1-e median); 34 embedded town sections')
    check(all(by[s]['town_role'].startswith('excluded') and by[s]['note'].startswith('R1 amendment B5')
              for s in ('1011_batch12', '1011_batch13'))
          and not any(r['town_role'].startswith('bridge') for r in town)
          and sorted(r['swap_token_section'] for r in embedded) == sorted(r['section'] for r in embedded)
          and set(r1['town_labelled_sections']) == {r['section'] for r in embedded} | {'1000_batch14', '1009_batch2'}
          and len(r1['town_labelled_sections']) == 36 and r1['town_embed_cap_zero'] == []
          and r1['town_pairs_dropped'] == [],
          'B5: 1011_batch12/13 no longer town bridges (town_role excluded, no SWAP token); SWAP is a permutation of '
          'the embedded sections; R1-b as recorded (36 labelled sections at R0, none capped, no pair dropped by the '
          'rule)')
    # The consumers on the R1 tables: token targets, and the keep-mode lookups of every corpus cell set
    targets = mc.target_sections(registry, tables_df, True)
    check(set(targets) == set(R1_REF_LIST) | {r['section'] for r in embedded} | set(MATCH_256.values())
          and targets['1009_batch2'] == ['MATCH h2', 'MATCH h2'] and 'MATCH h2' in targets['1011_batch1']
          and not {'1000_batch14', '1011_batch12', '1011_batch13', '1009_batch8', '1009_batch9'} & set(targets),
          'metatoken_cellsets.target_sections: the REF rows, the MATCH targets (1009_batch2 for 1009_batch6/7) and the '
          'SWAP targets of the embedded town sections; no excluded section is a target')
    names = sorted({s for t in tables_df.values() for s in t['section']} | set(targets) | set(R1_REF_LIST),
                   key=mc.section_sort_key)
    token_dict = {'<pad>': 0, '<mask>': 1, '<cls_0>': 2, **{f'spv_{s}': 3 + i for i, s in enumerate(names)}}
    lookups = {}
    for cell_set, table in tables_df.items():
        sections = [s for s in table['section'] if table.loc[s, 'embed_cap'] > 0]
        rows = pd.DataFrame({'section': sections, 'spv_key': [f'spv_{s}' for s in sections],
                             'batch_value': [token_dict[f'spv_{s}'] - mm.spv_subtract(token_dict) for s in sections]})
        lookups[cell_set] = mm.build_lookups(rows, tables_df, registry, token_dict, cell_set)
    fed = {e['section']: e['fed_key'] for e in lookups['h2']['MATCH'].entries}
    check(list(lookups['town']) == [f'REF-{s}' for s in R1_REF_LIST] + ['OWN', 'SWAP']
          and list(lookups['h2']) == [f'REF-{s}' for s in R1_REF_LIST] + ['MATCH']
          and list(lookups['xhs1022']) == [f'REF-{s}' for s in R1_REF_LIST]
          and fed == {s: f'spv_{t}' for s, t in r1['h2_match'].items()}
          and len(lookups['town']['SWAP'].entries) == 34,
          'metatoken_modes.build_lookups on the R1 tables: REF x3 everywhere, OWN and SWAP on town (34 sections), '
          'MATCH on h2 fed with r1.h2_match')
    # The regions check: B5 leaves no town bridge, so 1011_batch12 is no active testbed section any more
    roles, fail, active, actions = fc.region_roles('1011_batch12', {'tables': farm_tables, 'sets': sets}, registry,
                                                   set(), {})
    roles30, _, active30, _ = fc.region_roles('1022_batch30', {'tables': farm_tables, 'sets': sets}, registry, set(),
                                              {})
    roles2, _, active2, _ = fc.region_roles('1009_batch2', {'tables': farm_tables, 'sets': sets}, registry, set(), {})
    check(not active and not fail and not actions and roles == ['town excluded'] and not active30
          and roles30 == ['xhs1022 excluded'] and active2 and 'MATCH_256 target' in roles2,
          f'regions roles on the R1 tables: 1011_batch12 ({roles}) and 1022_batch30 ({roles30}) are no active testbed '
          f'sections; 1009_batch2 stays active as the MATCH_256 target ({roles2})')


def farm_check_args(tree: dict, tables_dir=None) -> list:
    args = ['--artifact_folder_path', tree['artifact_folder_path'], '--eval_token_dictionary',
            tree['eval_token_dictionary'], '--silver_roots', *tree['silver_roots'], '--bronze_xhs1022',
            tree['bronze_xhs1022'], '--terra_src', tree['terra_src'], '--scan_workers', '2', '--no_import']
    return args + (['--tables_dir', str(tables_dir)] if tables_dir else [])


def summary_lines(text: str) -> list:
    return [line.split(None, 2) for line in text.split('=== SUMMARY', 1)[1].splitlines()[1:]
            if line.strip()[:4] in ('FAIL', 'WARN', 'GO  ', 'GO')]


def test_farm_checks(root: Path):
    import metatoken_fixture as fixture

    def quiet(*args, **kwargs):
        return None
    trees = {}
    for name, faults in (('clean', False), ('faults', True)):
        trees[name], _ = call(fixture.build_fake_farm, root / f'fake_{name}', TESTBEDS, REPO_ROOT, faults, quiet)
    harmony = __import__('importlib.util').util.find_spec('harmonypy') is not None
    outputs = {}
    for name, tree in trees.items():
        before = snapshot(root / f'fake_{name}')
        report = root / f'farm_report_{name}.json'
        result = subprocess.run([sys.executable, '-B', str(HERE / 'metatoken_farm_checks.py'),
                                 *farm_check_args(tree), '--report_json', str(report)],
                                capture_output=True, text=True)
        outputs[name] = (result, report)
        check(snapshot(root / f'fake_{name}') == before and not list((root / f'fake_{name}').rglob('__pycache__')),
              f'farm checks ({name} tree) change no file and write no byte code')
    result, report = outputs['clean']
    lines = summary_lines(result.stdout)
    fails = sorted({check_name for status, check_name, _ in lines if status == 'FAIL'})
    check(fails == ([] if harmony else ['packages']) and result.returncode == (0 if harmony else 1),
          f'clean tree: only packages FAILs (harmonypy {"present" if harmony else "missing"}): {fails}')
    gos = {check_name for status, check_name, _ in lines if status == 'GO'}
    check({'terra', 'runs', 'dictionaries', 'composition', 'tokens', 'borrow', 'labels', 'corpus', 'rows',
           'regions'} <= gos,
          'clean tree: GO for terra (I-1), runs (I-2), dictionaries (I-3), composition, tokens, borrow (C0), labels, '
          'corpus, rows, regions (P0-13)')
    go_regions = [text for status, name, text in lines if status == 'GO' and name == 'regions']
    check(not [line for line in lines if line[1] == 'regions' and line[0] != 'GO']
          and json.loads(report.read_text())['regions']['n_sections'] == 159
          and go_regions and go_regions[0].startswith('159 of 159 sections audited (the output folder in the obs names '
                                                      '120, metadata columns + repeated cell ids 39)')
          and '39 of them without an output folder in the obs names' in go_regions[0],
          'clean tree: regions audits the 159 skin sections, no FAIL or WARN (the anatomical slide hint of xhs1009 '
          'never decides); the GO line says that the 39 xhs1000 sections rest on metadata columns + repeated cell ids')
    data = json.loads(report.read_text())
    close = data['regions']['close_pairs']['datasets']
    shares = [f['close_share'] for f in data['regions']['sections'].values()]
    check(set(close) == {'1000', '1009', '1010', '1011', '1022'} and sum(g['sections'] for g in close.values()) == 159
          and all(g['spacing'] > 0 and g['outliers'] == [] and g['clusters'] == [] and g['not_comparable'] == []
                  and g['close_share_max'] < 0.005 for g in close.values())
          and None not in shares and max(shares) < 0.005 and not data['regions']['geometry_outliers']
          and not data['regions']['close_pair_findings'] and not data['regions']['to_verify']
          and not data['regions']['duplicated_rows'] and not data['regions']['conflicts']
          and 'close pairs (159 sections with coordinates, 0 not comparable): no testbed section is a geometry '
              'outlier, holds a cluster of close pairs or is not comparable (detection floor' in go_regions[0]
          and 'no testbed section holds overlaid acquisition regions, duplicated rows of >= 1% or a metadata conflict'
              in go_regions[0],
          f'clean tree: close pairs in every section (one tissue each: cells never nearly coincide), close shares '
          f'near 0 (max {max(shares)}), no geometry outlier, cluster, duplicated row or conflict; the GO line says '
          'so and states the detection floor')
    proposals = data['proposals']
    check(data['format'] == 'terra_metatoken_farm_checks_v1' and proposals['ref_list'] == ['1011_batch14',
                                                                                         '1011_batch1',
                                                                                         '1011_batch15']
          and proposals['h2_label_key'] == 'niche_type' and proposals['h2_match']['1009_batch0'] == '1009_batch16'
          and proposals['h2_match']['1000_batch0'] == '1011_batch1' and '1022_batch20' in proposals[
              'town_embed_cap_zero'] and 'r1:' in result.stdout,
          'clean tree: the R1 proposal (REF list R1-e, H2 label R1-a, MATCH R1-f, town labels R1-b) and the report')
    result, report = outputs['faults']
    fails = {check_name for status, check_name, _ in summary_lines(result.stdout) if status == 'FAIL'}
    planted = set(fixture.FAKE_FAULTS)
    check(planted <= fails and result.returncode == 1,
          f'faults tree: every planted fault is caught ({sorted(planted)})')
    proposal = json.loads(report.read_text())['proposals']
    # 1022_batch30 holds its overlay in the faults tree as on the farm, but R1 excluded it (amendment B2): no proposal
    check(set(proposal['regions_exclusions']) == {'1009_batch0', '1000_batch5', '1000_batch6', '1000_batch12',
                                                  '1000_batch16'}
          and proposal['regions_exclusions']['1000_batch16'].startswith('drop its 600 duplicated rows')
          and proposal['regions_to_verify'] == {'1000_batch0': ['close pairs: cluster'],
                                                '1000_batch3': ['two outputs side by side'],
                                                '1000_batch10': ['overlay without close pairs'],
                                                '1000_batch20': ['close pairs: outlier'],
                                                '1010_batch11': ['metadata conflict'],
                                                '1022_batch4': ['close pairs: not comparable']}
          and 'to verify first (plot): [' in result.stdout,
          'faults tree: the R1 proposal block lists the regions exclusions (one per section; duplicated rows: drop '
          'them; none for 1022_batch30, excluded at R1) and the sections to verify first')
    test_farm_check_regions(root, trees['faults'])
    # The Cervilla part of rule R1-f with a sections table and candidates
    tables = root / 'tables_cervilla'
    shutil.copytree(TESTBEDS, tables)
    with open(tables / 'cervilla_sections.tsv', 'w') as f:
        f.write('k\tsection\tplatform\ttumour\tborrowed_slot\tbatch_id\n')
        for k, (section, platform, tumour) in enumerate([('cosmx_lung', 'cosmx', 'Lung'),
                                                         ('cosmx_colorectal', 'cosmx', 'Colorectal'),
                                                         ('xmt1_lung', 'xmt1', 'Lung')]):
            f.write(f'{k}\t{section}\t{platform}\t{tumour}\tspv_1022_batch{38 + k}\t1022_batch{38 + k}\n')
    with open(tables / 'match_candidates.tsv', 'w') as f:
        f.write('cervilla_platform\tcervilla_tumour\tpriority\tcandidate_sections\n'
                'cosmx\tLung\t1\t59_batch2,59_batch3\ncosmx\tColorectal\t1\t59_batch0\n'
                'cosmx\tColorectal\t2\t3903_batch1\nxmt1\tLung\t1\t36_batch0\n')
    result = subprocess.run([sys.executable, '-B', str(HERE / 'metatoken_farm_checks.py'),
                             *farm_check_args(trees['clean'], tables), '--checks',
                             'runs,dictionaries,composition,tokens,labels,rows,proposals',
                             '--report_json', str(root / 'farm_report_cervilla.json')], capture_output=True, text=True)
    match = json.loads((root / 'farm_report_cervilla.json').read_text())['proposals']['cervilla_match']
    comp = pd.read_csv(Path(trees['clean']['artifact_folder_path']).parents[1] / 'lustre' / 'DATASETS' / 'tokenizer'
                       / ('hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_16_8704_subsample_train_'
                          'sub0p1pct_composition.tsv'), sep='\t', skiprows=1).set_index('section')
    best_59 = '59_batch2' if comp.loc['59_batch2', 'n'] >= comp.loc['59_batch3', 'n'] else '59_batch3'
    check(match == {'cosmx_lung': best_59, 'cosmx_colorectal': '3903_batch1', 'xmt1_lung': '36_batch0'},
          f'R1-f Cervilla: priority 1 when trained (most index cells first), else priority 2 ({match})')


def test_farm_check_regions(root: Path, tree: dict):
    """P0-13 regions alone (--checks regions) on the faults tree, whose silver sections carry the cases of
    metatoken_fixture.FAKE_REGION_SCENARIOS (the 1022_batch30 overlay, an H2 primary overlay, a key from Xenium slide
    number + Xenium region number2, a second output seen only in repeated cell ids, duplicated rows (a few, many, every
    row twice by a sheet join), two outputs side by side (copy groups apart; rows interleaved; two output folders), a
    partial overlay, a metadata conflict, touching sections, two pieces of one region, two disjoint key values, strays,
    no usable key); the rules themselves on small files (test_region_rules); the close pairs (test_farm_close_pairs)."""
    import metatoken_farm_checks as fc
    # TERRA's graph: 16 neighbours without the cell itself, also where duplicate coordinates and distance ties abound
    rng = np.random.default_rng(0)
    xy = np.vstack([np.zeros((30, 2)), np.ones((5, 2)), rng.uniform(0, 50, (20, 2)),
                    [(i, j) for i in range(5) for j in range(5)]])
    neighbours = fc.knn_neighbours(xy)
    check(neighbours.shape == (len(xy), 16) and not (neighbours == np.arange(len(xy))[:, None]).any()
          and all(len(set(row)) == 16 for row in neighbours.tolist())
          and fc.knn_neighbours(xy[:1]).shape == (1, 0) and fc.knn_neighbours(xy[:6]).shape == (6, 5),
          'regions: 16 distinct neighbours per cell without the cell itself (30 cells at one point, a grid of ties); '
          'fewer cells: all others')
    test_region_rules(root / 'region_rules')
    report = root / 'farm_report_regions.json'
    result = subprocess.run([sys.executable, '-B', str(HERE / 'metatoken_farm_checks.py'), *farm_check_args(tree),
                             '--checks', 'regions', '--report_json', str(report)], capture_output=True, text=True)
    LOG.write(f'--- farm checks --checks regions (exit {result.returncode})\n{result.stdout}{result.stderr}')
    data = json.loads(report.read_text())
    block = data['regions']
    heads = re.findall(r'^=== (\w+)', result.stdout, flags=re.M)
    check(result.returncode == 1 and data['checks'] == ['regions'] and heads == ['regions', 'SUMMARY']
          and block['n_sections'] == 159 and 'Traceback' not in result.stderr,
          f'regions alone: only the regions check runs (no runs, corpus scan or other check; {block["seconds"]} s), '
          'audits the 159 skin sections and writes its block into --report_json')
    flagged = {e['section']: e['severity'] for e in block['flagged']}
    check(flagged == {'1022_batch30': 'INFO', '1009_batch0': 'FAIL', '1000_batch5': 'WARN', '1000_batch6': 'FAIL',
                      '1011_batch20': 'INFO', '1022_batch50': 'INFO', '1000_batch10': 'WARN', '1000_batch12': 'WARN'}
          and [e['section'] for e in block['flagged'] if e['verify']] == ['1000_batch10'],
          f'regions: flagged = the overlaid cases (WARN T-own, FAIL H2 primaries, INFO training or excluded: '
          f'1022_batch30 since R1 amendment B2), the partial overlay, and the interleaved outputs side by side that '
          f'the cell ids take for an overlay (WARN verify: no close pairs among its mixed cells): {flagged}')
    sections = block['sections']
    s30 = sections['1022_batch30']
    names = s30['keys']['obs_names']
    ids30 = s30['keys']['cell ids']
    check(s30['key'] == 'obs_names' and s30['foreign_mean'] > 0.3 and s30['foreign_share'] > 0.5
          and [r['n'] for r in names['regions']] == [300, 255] and names['overlap'][0][2] > 0.8
          and {r['value'] for r in names['regions']} == {'XETG00200:0044444:R1022-30', 'XETG00200:0033333:R1022-37'}
          and set(s30['labels']) == {r['value'] for r in names['regions']}
          and ids30['repeated_ids'] == 260 and ids30['repeated_scored'] == 0 and ids30['partition'] == ['obs_names']
          and s30['duplicated']['rows'] == 5 and s30['duplicated_severity'] == 'INFO'
          and s30['duplicated']['other_values']['obs_names']['rows'] == 5,
          f"regions: 1022_batch30 (two regions of two slides in one frame, grid ties, 5 rows at positions of the other "
          f"region): foreign fraction {s30['foreign_mean']}, bbox overlap {names['overlap'][0][2]}, labels per region; "
          "the obs names decide; its 260 repeated ids repeat only across the two output folders; the 5 rows are "
          "duplicated rows (INFO, below 1 %)")
    exclusions = {e['section']: e['action'] for e in block['proposed_exclusions']}
    verify = {e['section']: e['kind'] for e in block['to_verify']}
    check(set(exclusions) == {'1000_batch5', '1000_batch6', '1009_batch0', '1000_batch12', '1000_batch16'}
          and 'replace it as swap_token_section of 1000_batch18' in exclusions['1000_batch5']
          and 'h2_5k_vs_256' in exclusions['1009_batch0'] and 'h2_5k_vs_256' in exclusions['1000_batch6']
          and exclusions['1000_batch16'].startswith('drop its 600 duplicated rows (rebuild the silver section with one '
                                                    'row per position), or exclude: embed_cap 0 in h2_sections.tsv')
          and verify == {'1000_batch0': 'close pairs: cluster', '1000_batch3': 'two outputs side by side',
                         '1000_batch10': 'overlay without close pairs', '1000_batch20': 'close pairs: outlier',
                         '1010_batch11': 'metadata conflict', '1022_batch4': 'close pairs: not comparable'}
          and 'exclude: embed_cap 0 in town_sections.tsv' in next(e['action_if_confirmed'] for e in block['to_verify']
                                                                   if e['section'] == '1000_batch10'),
          f"regions: R1 exclusion proposals (1000_batch5: {exclusions.get('1000_batch5')}; duplicated rows: drop "
          f"them; none for 1022_batch30, excluded at R1) and the sections to verify first ({verify})")
    s5, s6, s22, s32 = (sections[s] for s in ('1000_batch5', '1000_batch6', '1000_batch22', '1000_batch32'))
    check(s5['key'] == 'Xenium slide number+Xenium region number2' and not s5['keys']['obs_names']['usable']
          and 'xenium_id' not in s5['keys'] and s5['foreign_mean'] > 0.3,
          'regions: an xhs1000 section (obs names <cell id>_<sample>, no output folder) is flagged by Xenium slide '
          'number + Xenium region number2 where they differ')
    ids6 = s6['keys']['cell ids']
    check(s6['key'] == 'cell ids' and s6['severity'] == 'FAIL' and s6['basis'] == 'columns+ids'
          and s6['usable_keys'] == ['xenium_id', 'Xenium slide number+Xenium region number2'] and s6['n_regions'] == 1
          and ids6['columns'] == ['original_cell_id'] and ids6['repeated_ids'] == 300 == ids6['repeated_scored']
          and ids6['copies'] == 'several outputs' and ids6['twin_apart_median'] > 100 and ids6['overlay'] > 0.8
          and ids6['foreign_mean'] > 0.3 and ids6['cells_in_copies'] == 600,
          f"regions: a second Xenium output under an H2 primary whose sheet columns hold one value is caught by its "
          f"repeated cell ids (FAIL; copies a median {ids6['twin_apart_median']} apart, foreign {ids6['foreign_mean']} "
          "among the 600 cells of the copy groups)")
    ids22, ids32 = s22['keys']['cell ids'], s32['keys']['cell ids']
    check(not s22['contaminated'] and s22['severity'] == 'CLEAN' and s22['status'] == 'INFO'
          and s22['duplicated'] == {'rows': 200, 'share': 0.25, 'same_id': 200, 'other_values': {}}
          and s22['duplicated_severity'] == 'INFO' and ids22['copies'] == 'duplicated rows'
          and ids22['twin_distance_median'] == 0.0 and ids22['repeated_ids'] == 200 and ids22['repeated_scored'] == 0,
          'regions: 200 duplicated rows (copies at the same position) are no overlay: duplicated rows, INFO (h2 '
          'descriptive, embed_cap 0)')
    check(s32['severity'] == 'CLEAN' and not s32['contaminated'] and ids32['repeated_ids'] == 150
          and len(ids32['regions']) == 2 and ids32['foreign_mean'] < 0.01 and ids32['overlay'] < 0.3
          and s32['side_severity'] == 'INFO',
          f"regions: two outputs side by side whose ids repeat in part are not an overlay (the cells with a unique id "
          f"stay out of the copy groups: foreign {ids32['foreign_mean']}; INFO outside the testbeds)")
    s26, s2, s3, s23, s1 = (sections[s] for s in ('1022_batch26', '1009_batch2', '1009_batch3', '1022_batch23',
                                                  '1009_batch1'))
    check(s26['severity'] == 'CLEAN' and s26['n_regions'] == 1 and 'graph' not in s26,
          'regions: one region in two tissue pieces is clean (no graph needed)')
    disjoint = s2['keys']['slide_id+section_id']
    check(s2['severity'] == 'CLEAN' and len(disjoint['regions']) == 2 and disjoint['foreign_mean'] < 0.01
          and s2['n_regions'] == 2 and len(s2['keys']['obs_names']['regions']) == 1,
          f"regions: two disjoint key values are reported (2 regions) and clean (foreign {disjoint['foreign_mean']})")
    touch = s3['keys']['slide_id+section_id']
    check(s3['severity'] == 'CLEAN' and touch['contact'] and touch['foreign_mean'] >= 0.01 and touch['overlay'] < 0.3
          and touch['mixed_close_cells'] == 0 and not touch.get('partial')
          and 'slide_id+section_id' in block['contacts']['1009_batch3'],
          f"regions: an H2 primary whose two sections touch edge to edge is border contact, not an overlay (foreign "
          f"{touch['foreign_mean']}, core-box overlap {touch['overlay']}, no close pair among its mixed cells)")
    check(s23['severity'] == 'CLEAN' and s23['n_strays'] == 2 and block['strays'] == {'1022_batch23': 2}
          and s23['repeated_ids'] == 2,
          'regions: 2 stray cells of another region are strays (INFO), not a region (their 2 repeated ids too)')
    check(s1['severity'] == 'CLEAN' and s1['keys']['region']['kind'] == 'hint'
          and s1['keys']['region']['foreign_mean'] > 0.3,
          f"regions: an anatomical slide hint (xhs1009 region, foreign {s1['keys']['region']['foreign_mean']}) never "
          'decides')
    unauditable = {u['section'] for u in block['unauditable']}
    check('1010_batch5' in unauditable and sections['1010_batch5']['severity'] == 'UNAUDITABLE'
          and 'repeated cell ids (original_cell_id): 0' in sections['1010_batch5']['unauditable']
          and unauditable <= {'1010_batch5', '1022_batch0', '1022_batch1', '1022_batch2', '1022_batch3'},
          f'regions: sections without a usable acquisition key are unauditable ({sorted(unauditable)}; the renamed '
          '1022 halves of the faults tree too)')
    x1000 = block['datasets']['1000']
    check(x1000['keys_used'].get('obs_names') is None and x1000['audit_basis'] == {'columns+ids': 39}
          and x1000['cell_id_source'] == {'original_cell_id': 39}
          and set(x1000['repeated_id_sections']) == {'1000_batch3', '1000_batch5', '1000_batch6', '1000_batch10',
                                                     '1000_batch15', '1000_batch16', '1000_batch22', '1000_batch32'}
          and x1000['duplicated_sections'] == ['1000_batch15', '1000_batch16', '1000_batch22']
          and x1000['duplicated_rows'] == 803,
          f"regions: xhs1000 (no output folder in its obs names) is audited by metadata columns + repeated cell ids "
          f"({x1000['audit_basis']}); its duplicated rows per section")
    test_farm_region_cases(sections)
    summary = result.stdout.split('=== SUMMARY', 1)[1]
    lines = [line.split(None, 2) for line in summary.splitlines()[1:] if line.strip()]
    by_status = {status: [text for st, name, text in lines if st == status and name == 'regions']
                 for status in ('FAIL', 'WARN', 'GO', 'INFO')}
    warned = sorted(t.split()[0] for t in by_status['WARN'] if t[0].isdigit() and '_batch' in t.split()[0])
    check(sorted(t.split()[0] for t in by_status['FAIL']) == ['1000_batch16', '1000_batch6', '1009_batch0']
          and any(t.startswith('1009_batch0 (H2 primary, claim P)') for t in by_status['FAIL'])
          and any(t.startswith('1000_batch6 (H2 primary, claim P): 300 cell ids repeated (original_cell_id') and
                  'a second Xenium output in one frame (foreign-neighbour fraction ' in t
                  and 'among the 600 cells of the copy groups, 66.7% of the section\'s 900 cells' in t
                  for t in by_status['FAIL'])
          and warned == ['1000_batch0', '1000_batch10', '1000_batch12', '1000_batch20', '1000_batch3', '1000_batch5',
                         '1010_batch11', '1022_batch4']
          and any('cannot be audited' in t and '1010_batch5 (no key; no testbed role; close pairs 0.1040, geometry '
                  'outlier)' in t and '1022_batch0 (no key; xhs1022 secondary TG1; close pairs 0.0000)' in t
                  for t in by_status['WARN']) and not by_status['GO']
          and any(t.startswith('contaminated sections outside the testbeds') and '1011_batch20' in t
                  and '1022_batch50' in t and '1022_batch30 (obs_names foreign ' in t and '; xhs1022 excluded)' in t
                  for t in by_status['INFO'])
          and any(t.startswith('duplicated rows below 1%') and '1000_batch15 3 (0.50%' in t
                  and '1000_batch22 200 (25.00%' in t and '1022_batch30 5 (0.89%' in t for t in by_status['INFO'])
          and any(t.startswith('stray cells') and '1022_batch23' in t for t in by_status['INFO'])
          and any(t.startswith('regions that touch') and '1009_batch3' in t for t in by_status['INFO'])
          and any(t.startswith('repeated cell ids without an overlay') and '1000_batch32' in t and '1022_batch23' in t
                  and '1022_batch24 150 ids (several outputs; across the values of obs_names only' in t
                  for t in by_status['INFO'])
          and 'R1 proposal (P0-13): 1000_batch5: exclude: ' in result.stdout
          and 'R1 proposal (P0-13): 1022_batch30' not in result.stdout
          and 'verify (P0-13): 1000_batch10: overlay without close pairs; if confirmed: exclude: ' in result.stdout,
          'regions: SUMMARY FAIL 1009_batch0 / 1000_batch6 (overlays) / 1000_batch16 (duplicated rows), WARN for the '
          'other testbed cases (proposals and verify) and the unauditable sections (with roles and close pairs), INFO '
          'for the sections outside the testbeds (1022_batch30 since R1 amendment B2), duplicated rows below 1 %, '
          'border contact, repeated ids without an overlay and strays; the R1 proposal and verify lines')
    hint = next((t for t in by_status['INFO'] if t.startswith('slide-hint columns')), '')
    check('region in 17 sections' in hint and 'testbed sections with foreign >= 0.01: 1009_batch0' in hint
          and '(h2 primary' in hint and re.search(r'^  1009_batch1 CLEAN .*\n(      .*\n)*      slide hint \(reported '
                                                  r'only\) region: 2 regions', result.stdout, flags=re.M),
          'regions: a slide hint that splits sections names the testbed sections with their roles (INFO) and prints '
          'a detail line per section')
    check('the 12 Cervilla sections (claim X) are not in this silver index: prepare_cervilla_data.py builds each from '
          'one source' in result.stdout and '11 sources), so each holds one acquisition frame' in result.stdout
          and 'step 5 is another test' in result.stdout,
          'regions: the Cervilla line names the real reason (one source per section), not the corpus-overlap check')
    test_farm_close_pairs(result.stdout, block, by_status)


def test_farm_region_cases(sections: dict):
    """The cases of the regions check beyond overlays on the faults tree: duplicated rows (a few in an H2 primary:
    INFO; every row twice by a sheet join in an H2 primary: FAIL, not two regions), two outputs side by side in an H2
    primary (WARN verify), outputs in two folders with interleaved rows (clean), a metadata conflict (WARN verify), a
    partial overlay (WARN with a proposal)."""
    s15, s16, s3, s24, s11, s12 = (sections[s] for s in ('1000_batch15', '1000_batch16', '1000_batch3', '1022_batch24',
                                                         '1010_batch11', '1000_batch12'))
    check(not s15['contaminated'] and s15['duplicated']['rows'] == 3 and s15['duplicated_severity'] == 'INFO'
          and s15['status'] == 'INFO',
          'regions: 3 duplicated rows of an H2 primary (0.5 %, below 1 %) are INFO, not a FAIL')
    other = s16['duplicated']['other_values']
    check(not s16['contaminated'] and s16['duplicated']['rows'] == 600 and s16['duplicated']['share'] == 0.5
          and s16['duplicated_severity'] == 'FAIL' and set(other) == {'xenium_id', 'Xenium slide number+Xenium '
                                                                      'region number2'}
          and other['xenium_id']['rows'] == 600 and len(s16['keys']['xenium_id']['regions']) == 1,
          'regions: every row of an H2 primary twice, the copy with the sheet values of another region, is duplicated '
          'rows (FAIL: drop them), not two acquisition regions')
    ids3 = s3['keys']['cell ids']
    check(not s3['contaminated'] and s3['side_severity'] == 'WARN' and len(ids3['regions']) == 2
          and ids3['cells_in_copies'] == 300 and ids3['foreign_mean'] < 0.01,
          'regions: a second output side by side in an H2 primary (copy groups apart, a third of the cells) WARNs to '
          'verify that both outputs belong to the sample')
    ids24 = s24['keys']['cell ids']
    check(s24['status'] == 'CLEAN' and len(s24['keys']['obs_names']['regions']) == 2
          and s24['keys']['obs_names']['foreign_mean'] < 0.01 and ids24['repeated_ids'] == 150
          and ids24['repeated_scored'] == 0 and not ids24['regions'],
          'regions: two outputs in two folders side by side, rows interleaved, ids numbered from the start in each: '
          'the copies are counted within one folder, so the row order makes no overlay (clean)')
    check(not s11['contaminated'] and s11['conflicts'] == ['xenium_id'] and s11['conflict_severity'] == 'WARN'
          and s11['keys']['xenium_id']['conflict'] and s11['key'] == 'obs_names',
          'regions: a sheet column that splits the cells of one output folder (obs names) is a metadata conflict '
          '(WARN verify), not an overlay')
    check(s12['contaminated'] and s12['partial'] and s12['overlay'] < 0.3 and s12['severity'] == 'WARN'
          and s12['corroboration'] == 'close pairs corroborate' and s12['keys']['xenium_id']['partial']
          and s12['keys']['Xenium slide number+Xenium region number2']['partial'] and s12['contacts'] == [],
          f"regions: a second region whose frame is offset (core-box overlap {s12['overlay']}: border contact by the "
          "boxes) but whose cells sit on the first's where they mix is a partial overlay (WARN with a proposal)")


def test_farm_close_pairs(stdout: str, block: dict, by_status: dict):
    """The close pairs of the regions check on the faults tree (FAKE_REGION_SCENARIOS): the overlays are geometry
    outliers that corroborate, the cell ids' false overlay of interleaved outputs side by side does not (WARN verify),
    duplicated rows are no close pairs, a tissue at 0.6 of the usual spacing is comparable and no outlier, an overlay
    that no metadata key shows WARNs a testbed section to verify (INFO outside the testbeds), so do a cluster of close
    pairs and a section in another coordinate unit, and the clean sections have no close pairs."""
    import metatoken_farm_checks as fc
    sections, close = block['sections'], block['close_pairs']['datasets']
    overlays = {'1022_batch30', '1009_batch0', '1000_batch5', '1000_batch6', '1011_batch20', '1022_batch50'}
    expected = overlays | {'1000_batch20', '1010_batch5', '1000_batch12'}
    outliers = {e['section'] for e in block['geometry_outliers']}
    overlay_fails = [t for t in by_status['FAIL'] if 'duplicated rows' not in t.split(':')[1]]
    check(outliers == expected == {s for s, f in sections.items() if f['geometry_outlier']}
          and outliers == {s for g in close.values() for s in g['outliers']}
          and all(sections[s]['close_share'] >= 0.05 for s in overlays)
          and all(sections[s]['corroboration'] == fc.REGION_CORROBORATE for s in overlays | {'1000_batch12'})
          and len(overlay_fails) == 2 and all(fc.REGION_CORROBORATE in t for t in overlay_fails)
          and fc.REGION_CORROBORATE in next((t for t in by_status['WARN'] if t.startswith('1000_batch5 ')), '')
          and any(t.startswith('contaminated sections outside the testbeds') and t.count(fc.REGION_CORROBORATE) == 3
                  and '1022_batch30 (obs_names foreign ' in t for t in by_status['INFO']),
          f"close pairs: the overlays (1022_batch30, excluded at R1, the H2 primaries 1009_batch0 / 1000_batch6, ...) "
          f"are geometry outliers (close shares {sorted(sections[s]['close_share'] for s in overlays)}) and their "
          f"verdicts say '{fc.REGION_CORROBORATE}'")
    clean = [s for s in sections if s not in expected]
    worst = max(clean, key=lambda s: sections[s]['close_share'])
    check(all(sections[s]['close_share'] is not None and sections[s]['d1_median_rel'] is not None for s in sections)
          and sections[worst]['close_share'] < 0.01 and not any(sections[s]['geometry_outlier'] for s in clean)
          and all(g['close_share_median'] == 0.0 and g['spacing'] > 0 for g in close.values()),
          f'close pairs: the other {len(clean)} sections have close shares below 0.01 (max '
          f'{sections[worst]["close_share"]}, {worst}) and no outlier; every dataset median is 0')
    dense = sections['1010_batch6']
    check(dense['severity'] == 'CLEAN' and not dense['geometry_outlier'] and dense['close_share'] < 0.005
          and dense['comparable'] and 0.5 < dense['spacing_rel'] < 0.7 and 0.5 < dense['d1_median_rel'] < 0.7
          and not any('1010_batch6' in t for t in by_status['WARN']),
          f"close pairs: a real tissue at 0.6 of the usual spacing (a jittered lattice, no overlay) is comparable and "
          f"no outlier (close share {dense['close_share']}, spacing {dense['spacing_rel']} x)")
    dup = sections['1000_batch22']
    check(dup['close_share'] == 0.0 and not dup['geometry_outlier'] and dup['duplicated']['rows'] == 200,
          'close pairs: 200 duplicated rows are no close pairs (the cells at the position of another are left out)')
    s10 = sections['1000_batch10']
    ids10 = s10['keys']['cell ids']
    warn10 = next((t for t in by_status['WARN'] if t.startswith('1000_batch10 ')), '')
    check(s10['contaminated'] and s10['key'] == 'cell ids' and s10['close_share'] < 0.005
          and ids10['mixed_cells'] >= fc.REGION_JUDGE_CELLS and ids10['mixed_close_cells'] == 0
          and s10['corroboration'] == fc.REGION_NOT_CORROBORATE['ids'] and s10['judged_not']
          and fc.REGION_NOT_CORROBORATE['ids'] in warn10 and 'a second Xenium output in one frame' in warn10
          and 'verify (plot the section coloured by cell ids); if it is an overlay, R1 proposal: exclude: ' in warn10
          and warn10.endswith('if two outputs side by side, verify that both belong to the sample'),
          'close pairs: two outputs side by side, rows interleaved in the file, look overlaid to the cell ids, but '
          'none of their 600 mixed cells has a close pair: WARN verify (a proposal only if confirmed), not an '
          'exclusion')
    s20, warn20 = sections['1000_batch20'], next((t for t in by_status['WARN'] if t.startswith('1000_batch20 ')), '')
    check(s20['severity'] == 'CLEAN' and s20['geometry_severity'] == 'WARN' and s20['basis'] == 'columns+ids'
          and not s20['repeated_ids'] and '1000_batch20' not in {e['section'] for e in block['proposed_exclusions']}
          and warn20.startswith('1000_batch20 (town primary') and fc.REGION_GEOMETRY_WARN in warn20
          and 'no overlay under metadata columns + repeated cell ids' in warn20
          and warn20.endswith('no exclusion proposal from geometry alone'),
          f"close pairs: a second output that no metadata key shows (same sheet values, ids not repeating) WARNs its "
          f"testbed section to verify, without an exclusion proposal (close share {s20['close_share']})")
    s0, warn0 = sections['1000_batch0'], next((t for t in by_status['WARN'] if t.startswith('1000_batch0 ')), '')
    check(not s0['geometry_outlier'] and s0['close_share'] < fc.REGION_CLOSE_SHARE and s0['cluster']['found']
          and s0['cluster']['close_cells'] >= fc.REGION_SCAN_CELLS and s0['geometry_kind'] == 'cluster'
          and s0['geometry_severity'] == 'WARN' and 'a cluster in one part: ' in warn0
          and warn0.endswith('no exclusion proposal from geometry alone'),
          f"close pairs: a second output of 150 cells over one part of an H2 primary of 6,000 cells is below the "
          f"section's floor (close share {s0['close_share']}) but WARNs as a cluster of close pairs "
          f"({s0['cluster']['close_cells']} close cells within {fc.REGION_SCAN_RADIUS} s)")
    s4, warn4 = sections['1022_batch4'], next((t for t in by_status['WARN'] if t.startswith('1022_batch4 ')), '')
    check(not s4['comparable'] and 4.5 < s4['spacing_rel'] < 5 and s4['geometry_kind'] == 'not comparable'
          and warn4.startswith('1022_batch4 (xhs1022 descriptive): close pairs not comparable: its spacing is 4.7')
          and close['1022']['not_comparable'] == ['1022_batch4'],
          f"close pairs: a section in another coordinate unit (spacing {s4['spacing_rel']} x) is not comparable: WARN "
          "to verify its coordinates")
    s5 = sections['1010_batch5']
    info = next((t for t in by_status['INFO'] if t.startswith('close pairs outside the testbeds')), '')
    check(s5['severity'] == 'UNAUDITABLE' and s5['geometry_severity'] == 'INFO' and '1010_batch5 (outlier: close pairs'
          in info and not any(t.startswith('1010_batch5 ') for t in by_status['WARN']),
          'close pairs: an overlay in a section without any usable metadata key is a geometry outlier (INFO outside '
          'the testbeds)')
    x1000 = close['1000']
    check(re.search(r'^  xhs1000 close pairs: s [\d.]+ \(39 sections with coordinates, 0 not comparable\); close share '
                    r'median 0\.0000, 90th percentile [\d.]+, max [\d.]+ \(1000_batch20\); geometry outliers '
                    r'1000_batch5, 1000_batch6, 1000_batch12, 1000_batch20; clusters 1000_batch0; not comparable -$',
                    stdout, flags=re.M)
          and x1000['max_section'] == '1000_batch20' and x1000['clusters'] == ['1000_batch0']
          and block['datasets']['1000']['geometry_outliers'] == x1000['outliers']
          and set(block['thresholds']) >= {'close_pair_spacing_fraction', 'geometry_outlier_share',
                                           'geometry_outlier_factor', 'geometry_outlier_min_close_cells',
                                           'judge_min_mixed_cells', 'comparable_spacing', 'cluster_radius',
                                           'duplicated_rows_share', 'second_output_share'},
          'close pairs: a line per dataset (s, median / 90th percentile / max close share, the outliers, clusters, '
          'sections not comparable) and the JSON block (per dataset, per section, the outlier list, the thresholds)')
    check(re.search(r'^      duplicated rows: 200 duplicated rows \(25\.00% of its 800 rows: .*\n      cell ids '
                    r'\(original_cell_id\): 200 ids held by several rows \(copy pairs: 200 at the same position, 0 '
                    r'apart\); 0 repeated among the distinct rows; copy groups 0 cells \(0\.0% of the cells\); not '
                    r'scored\n      close pairs: 0\.0000 of the cells', stdout, flags=re.M)
          and re.search(r'^      cell ids \(original_cell_id\): 300 ids held by several rows \(copy pairs: 0 at the '
                        r'same position, 300 apart, a median [\d.]+ apart\); copy groups 600 cells \(66\.7% of the '
                        r'cells\): .* -> overlay\n      close pairs: 0\.0\d+ of the cells .*-> close pairs '
                        r'corroborate$', stdout, flags=re.M)
          and re.search(r'^      cell ids \(original_cell_id\): 300 ids .*copy groups 600 cells \(100\.0% of the '
                        r'cells\).* -> overlay\n      close pairs: 0\.0000 of the cells .*mixed cells 0\.0000 '
                        r'\(0 close of 600\) -> close pairs do NOT corroborate', stdout, flags=re.M)
          and any('1000_batch32 150 ids (several outputs; copy groups apart; 33.3% of the cells in copy groups; close '
                  'pairs 0.0000' in t for t in by_status['INFO']),
          'close pairs: a section with repeated cell ids shows the copy pairs at the same position and apart, the '
          'share of its cells in copy groups and its close pairs (overlay: copies apart, close pairs high; duplicated '
          'rows: reported apart, not scored; outputs side by side: close pairs at the baseline)')


def test_region_rules(folder: Path):
    """The rules of the regions check on small silver-like files, one rule per case (audit_regions directly): strays
    out of the foreign fraction, the fragmented-key, coverage, placeholder and region-size rules, the contamination
    threshold with the overlay rule (and the smaller-box denominator), border contact, filter_pass, the centroid
    fallback, degenerate and missing coordinates, the deciding key (the highest fraction), and the repeated cell ids
    (a second output, duplicated rows, two outputs side by side, the obs-name fallback); then the close pairs
    (test_close_pair_rules)."""
    import warnings
    import anndata as ad
    import metatoken_farm_checks as fc
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)

    def box(n, x0, x1, y0, y1):
        return np.column_stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)]).round(2)

    def xetg(regions, ids=None, slide='0011111'):
        ids = ids if ids is not None else [f'c{i:06d}-1' for i in range(len(regions))]
        return [f'{i}_output-XETG00001__{slide}__{r}__20250101__000000' for i, r in zip(ids, regions)]

    def audit(name, xy, columns=None, names=None, ids=None, spatial=True, centroids=False):
        xy = np.asarray(xy, dtype=float)
        n = len(xy)
        obs = pd.DataFrame(dict(columns or {}), index=names if names is not None else xetg(['R1'] * n))
        obs['original_cell_id'] = ids if ids is not None else [f'id{i}' for i in range(n)]
        if centroids:
            obs['x_centroid'], obs['y_centroid'] = xy[:, 0], xy[:, 1]
        with warnings.catch_warnings():  # repeated ids: obs names that are not unique (as the farm's xhs1000)
            warnings.simplefilter('ignore')
            a = ad.AnnData(X=np.zeros((n, 1), dtype=np.float32), obs=obs, var=pd.DataFrame(index=['g1']))
            if spatial:
                a.obsm['spatial'] = xy
            a.write_h5ad(folder / f'{name}.h5ad')
        return fc.audit_regions(str(folder / f'{name}.h5ad'))

    check(fc.bbox_overlap([0, 10, 0, 10], [2, 4, 2, 4]) == 1.0 and fc.bbox_overlap([0, 10, 0, 10], [10, 20, 0, 10]) == 0
          and list(fc.key_values(np.array(['1', 'nan', '', 'None', ' MISSING', 'NaN', 'n/a', 'x', None],
                                          dtype=object)).fillna('-')) == ['1', '-', '-', '-', '-', '-', '-', 'x', '-'],
          'region rules: bbox overlap over the smaller box; placeholders (nan, None, MISSING, n/a, any case) are missing')
    # Strays: two regions apart and 40 stray cells inside the first; strays stay out of the foreign fraction
    xy = np.vstack([box(500, 0, 1000, 0, 1000), box(500, 3000, 4000, 0, 1000), box(40, 0, 1000, 0, 1000)])
    f = audit('strays', xy, names=xetg(['RA'] * 500 + ['RB'] * 500 + ['RS'] * 40))
    k = f['keys']['obs_names']
    check(len(k['regions']) == 2 and k['n_strays'] == 40 and k['usable'] and k['foreign_mean'] < 0.002
          and not f['contaminated'] and f['n_strays'] == 40,
          f"region rules: 40 strays inside a region do not count as foreign neighbours (foreign {k['foreign_mean']})")
    # A key with a per-cell suffix is fragmented, a key with values for 90 % of the cells (placeholders) is not usable,
    # a key of placeholders only neither
    n = 400
    f = audit('fragmented', box(n, 0, 1000, 0, 1000), names=[f'c{i}' for i in range(n)],
              columns={'xenium_id': [f'R1_{i}' for i in range(n)]})
    check(not f['keys']['xenium_id']['usable'] and f['keys']['xenium_id']['reason'].startswith('fragmented: 400 values')
          and f['unauditable'].startswith('no usable acquisition key'),
          'region rules: a key with a per-cell suffix is fragmented (not usable): the section is unauditable')
    f = audit('coverage', box(n, 0, 1000, 0, 1000),
              columns={'xenium_id': ['X1'] * 360 + ['nan'] * 40, 'Xenium slide number': ['nan'] * n,
                       'Xenium region number2': ['MISSING'] * n})
    sheet = f['keys']['Xenium slide number+Xenium region number2']
    check(not f['keys']['xenium_id']['usable']
          and f['keys']['xenium_id']['reason'] == "values for 90.0% of the cells (placeholders {'nan': 40} count as "
                                                  'missing)'
          and not sheet['usable'] and sheet['coverage'] == 0.0 and f['usable_keys'] == ['obs_names'],
          "region rules: a key with values for 90 % of the cells is not usable; one of placeholders ('nan' + 'MISSING') "
          'neither')
    # A 2 % overlaid region inside the first one's box: a region (>= 50 cells, >= 0.5 %), contaminated at a fraction of
    # a few percent; its core box lies inside the other's (overlap over the smaller box: 1)
    xy = np.vstack([box(4000, 0, 4000, 0, 4000), box(80, 1000, 1800, 1000, 1800)])
    f = audit('small_overlay', xy, names=xetg(['RA'] * 4000 + ['RB'] * 80))
    k = f['keys']['obs_names']
    check([r['n'] for r in k['regions']] == [4000, 80] and f['contaminated'] and f['key'] == 'obs_names'
          and 0.01 < k['foreign_mean'] < 0.1 and k['overlay'] > 0.95,
          f"region rules: a 2 % region overlaid on a section is a region and contaminates it (foreign "
          f"{k['foreign_mean']}, core-box overlap {k['overlay']})")
    # Two pieces that touch edge to edge (no overlay), the second with 5 debris cells far off: border contact above the
    # fraction threshold, not contaminated (the debris stretch its bounding box over the first piece, not its core box)
    gx, gy = np.meshgrid(np.arange(0, 3000, 12.0), np.arange(0, 300, 12.0))
    strip = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0, 3.6, (gx.size, 2))
    xy = np.vstack([strip, strip + [0, 300], [[1500.0 + 100 * i, -2000.0] for i in range(5)]])
    f = audit('touch', xy, names=xetg(['RA'] * len(strip) + ['RB'] * (len(strip) + 5)))
    k = f['keys']['obs_names']
    check(k['foreign_mean'] >= 0.01 and k['overlay'] < 0.3 and k['contact'] and not f['contaminated']
          and f['contacts'] == ['obs_names'] and 'unauditable' not in f
          and fc.bbox_overlap(k['regions'][0]['bbox'], k['regions'][1]['bbox']) > 0.9,
          f"region rules: two strips touching edge to edge are border contact (foreign {k['foreign_mean']}, core-box "
          f"overlap {k['overlay']}; far debris cells stretch only the bounding box), not an overlay")
    # TERRA's cells only: a second region of filter_pass 0 cells is left out
    xy = box(500, 0, 1000, 0, 1000)
    f = audit('filter_pass', xy, names=xetg(['RA'] * 300 + ['RB'] * 200),
              columns={'filter_pass': [1] * 300 + [0] * 200})
    check(f['n'] == 300 and not f['contaminated'] and len(f['keys']['obs_names']['regions']) == 1
          and 'filter_pass: 200 cells left out (as TERRA filter_cells)' in f['notes'],
          'region rules: cells with filter_pass 0 are left out as TERRA filter_cells does (one region left)')
    two = xetg(['RA'] * 300 + ['RB'] * 200)
    f = audit('centroids', xy, names=two, spatial=False, centroids=True)
    check(f['coordinates'] == 'x_centroid/y_centroid (no obsm spatial)' and f['contaminated'],
          'region rules: without obsm spatial the x/y_centroid columns are the coordinates')
    f = audit('degenerate', np.zeros((500, 2)), names=two)
    check(f['coordinates'] == 'obsm spatial (degenerate: not used)'
          and f.get('unauditable', '').startswith('several regions under obs_names but no usable coordinates')
          and not f['contaminated'] and 'graph' not in f,
          'region rules: degenerate coordinates (all cells at one point) build no graph: unauditable')
    f = audit('no_coordinates', xy, names=two, spatial=False)
    check(f['coordinates'] == 'none' and f.get('unauditable', '').startswith(
        'several regions under obs_names but no usable coordinates (none)'),
          'region rules: several regions without coordinates: unauditable')
    # The deciding key is the one with the highest fraction (obs names: one region; xenium_id: a small overlay in a
    # corner; the Xenium slide + region numbers: two overlaid halves)
    xy = np.vstack([box(440, 0, 1000, 0, 1000), box(60, 0, 300, 0, 300)])
    halves = rng.permutation([1] * 300 + [2] * 200)
    columns = {'xenium_id': ['XA'] * 440 + ['XB'] * 60, 'Xenium slide number': halves,
               'Xenium region number2': [1] * 500}
    f = audit('max_key', xy, columns=columns, names=[f'c{i}' for i in range(500)])
    keys = f['keys']
    check(f['key'] == 'Xenium slide number+Xenium region number2' and f['contaminated'] and keys['xenium_id']['contaminated']
          and keys['xenium_id']['foreign_mean'] < keys['Xenium slide number+Xenium region number2']['foreign_mean']
          and not keys['obs_names']['usable'],
          f"region rules: the deciding key is the one with the highest fraction ({f['key']} {f['foreign_mean']} over "
          f"xenium_id {keys['xenium_id']['foreign_mean']}; obs names without an output folder)")
    # The output folder in the obs names outranks the sheet columns: the same columns under one output (obs names) are
    # a metadata conflict, not an overlay (a per-cell join error splits one output)
    f = audit('conflict', xy, columns=columns)
    keys = f['keys']
    check(not f['contaminated'] and f['conflicts'] == ['xenium_id', 'Xenium slide number+Xenium region number2']
          and keys['xenium_id']['conflict'] and not keys['xenium_id']['contaminated'] and f['key'] == 'obs_names'
          and len(keys['obs_names']['regions']) == 1 and 'unauditable' not in f,
          f"region rules: under one output folder (obs names), sheet columns that say overlay are conflicts "
          f"({f['conflicts']}), not an overlay; the obs names decide")
    # Repeated cell ids. A second output in the frame, ids numbered from the start, obs names <cell id>_<sample> and
    # one sample-sheet value: only the copies show it
    ids = [f'id{i}' for i in range(400)] + [f'id{i}' for i in range(300)]
    sheet = {'xenium_id': ['BK21-S4-B1'] * 700, 'Xenium slide number': [11111] * 700, 'Xenium region number2': [2] * 700}
    xy = box(700, 0, 2000, 0, 2000)
    f = audit('second_output', xy, columns=sheet, names=[f'{i}_BK21_Lesional Baseline' for i in ids], ids=ids)
    k = f['keys']['cell ids']
    check(f['contaminated'] and f['key'] == 'cell ids' and f['basis'] == 'columns+ids' and f['n_regions'] == 1
          and k['repeated_ids'] == 300 and [r['n'] for r in k['regions']] == [300, 300]
          and k['copies'] == 'several outputs' and k['foreign_mean'] > 0.3 and k['overlay'] > 0.8,
          f"region rules: a second output under one sample (sheet columns: one value) is caught by its repeated cell "
          f"ids (foreign {k['foreign_mean']}, copies a median {k['twin_distance_median']} apart)")
    f = audit('duplicated_rows', np.vstack([xy[:400], xy[:200]]), columns={c: v[:600] for c, v in sheet.items()},
              names=[f'{i}_BK21_Lesional Baseline' for i in ids[:400] + ids[:200]], ids=ids[:400] + ids[:200])
    k = f['keys']['cell ids']
    check(not f['contaminated'] and k['copies'] == 'duplicated rows' and k['twin_distance_median'] == 0.0
          and k['twins_same_position'] == 1.0 and k['repeated_ids'] == 200 and k['repeated_scored'] == 0
          and f['n'] == 600 and f['n_distinct'] == 400
          and f['duplicated'] == {'rows': 200, 'share': 0.3333, 'same_id': 200, 'other_values': {}},
          'region rules: rows written twice (copies at the same position) are duplicated rows, reported apart and left '
          'out of the overlay rules (a cell beside its own copy is no second tissue)')
    # Rows written twice with a small offset (copies of one id within 1 um): duplicated rows too; every row twice, the
    # copy with the sheet values of another region (a per-cell join): duplicated rows, not two acquisition regions
    f = audit('near_duplicates', np.vstack([xy[:400], xy[:200] + 0.3]), columns={c: v[:600] for c, v in sheet.items()},
              names=[f'{i}_BK21_Lesional Baseline' for i in ids[:400] + ids[:200]], ids=ids[:400] + ids[:200])
    check(not f['contaminated'] and f['duplicated']['rows'] == 200 and f['n_distinct'] == 400,
          'region rules: a copy of a cell id within 1 um of its first copy is a duplicated row')
    joined = {c: v[:400] + ([22222] * 400 if c == 'Xenium slide number' else
                            [3] * 400 if c == 'Xenium region number2' else ['BK21-S9-B2'] * 400)
              for c, v in sheet.items()}
    f = audit('sheet_join', np.vstack([xy[:400], xy[:400]]), columns=joined, ids=ids[:400] * 2,
              names=[f'{i}_BK21_Lesional Baseline' for i in ids[:400] * 2])
    other = f['duplicated']['other_values']
    check(not f['contaminated'] and f['duplicated']['rows'] == 400 and f['duplicated']['same_id'] == 400
          and set(other) == {'xenium_id', 'Xenium slide number+Xenium region number2'}
          and other['xenium_id'] == {'rows': 400, 'values': {'BK21-S9-B2': 400}}
          and len(f['keys']['xenium_id']['regions']) == 1,
          'region rules: every row twice with the sheet values of another region (a per-cell join) is duplicated rows '
          f'(their other values recorded: {dict(other["xenium_id"])}), not two acquisition regions')
    side = np.vstack([box(400, 0, 2000, 0, 2000), box(300, 3000, 5000, 0, 2000)])
    ids = [f'id{i}' for i in range(400)] + [f'id{i}' if i % 2 == 0 else f'new{i}' for i in range(300)]
    f = audit('side_by_side', side, columns={c: v for c, v in sheet.items()}, ids=ids,
              names=[f'{i}_BK21_Lesional Baseline' for i in ids])
    k = f['keys']['cell ids']
    check(not f['contaminated'] and k['repeated_ids'] == 150 and len(k['regions']) == 2 and k['foreign_mean'] < 0.01
          and k['overlay'] < 0.3,
          f"region rules: two outputs side by side whose ids repeat in part are no overlay (unique ids stay out of "
          f"the copy groups; foreign {k['foreign_mean']})")
    ids = [f'c{i:06d}-1' for i in range(300)] + [f'c{i:06d}-1' for i in range(200)]
    f = audit('names_fallback', box(500, 0, 1000, 0, 1000), ids=['x'] * 500,
              names=xetg(['RA'] * 300 + ['RA'] * 200, ids=ids),
              columns={'cell_id': [f'1022_batch30_{i}' for i in range(500)]})
    check(f['keys']['cell ids']['columns'] == ['obs names'] and f['keys']['cell ids']['repeated_ids'] == 200
          and f['contaminated'] and f['key'] == 'cell ids',
          'region rules: without a usable id column (a constant one, the silver cell_id) the ids come from the obs '
          'names before _output-')
    order = rng.permutation(600)
    ids = np.array([f'c{i:06d}-1' for i in range(300)] * 2)[order]
    f = audit('outputs_apart', np.vstack([box(300, 0, 1000, 0, 1000), box(300, 1500, 2500, 0, 1000)])[order],
              ids=list(ids), names=list(np.array(xetg(['RA'] * 300 + ['RB'] * 300,
                                                      ids=[f'c{i:06d}-1' for i in range(300)] * 2))[order]))
    k = f['keys']['cell ids']
    check(not f['contaminated'] and len(f['keys']['obs_names']['regions']) == 2 and k['repeated_ids'] == 300
          and k['repeated_scored'] == 0 and k['partition'] == ['obs_names'] and not k['regions'],
          'region rules: two outputs side by side (obs names) whose ids repeat, rows interleaved: the copies are '
          'counted within one output folder, so the row order makes no overlay')
    f = audit('no_ids', box(500, 0, 1000, 0, 1000), ids=['x'] * 500, names=[f'BK21_cell{i % 4}' for i in range(500)])
    check(not f['keys']['cell ids']['usable'] and f['keys']['cell ids']['reason'].startswith('not per-cell ids: 1 '
                                                                                             'distinct values')
          and f['repeated_ids'] == 0 and not f['contaminated'],
          'region rules: an obs-name prefix that is no cell id (one value for all cells) is not used as cell ids')
    test_close_pair_rules(folder, audit, xetg, sheet)


def test_close_pair_rules(folder: Path, audit, xetg, sheet: dict):
    """The close pairs of the regions check on small files (audit_regions, then close_pair_facts over the sections of
    one dataset): the nearest-neighbour distance from TERRA's graph query, a geometry outlier against the dataset's
    spacing and median, the corroboration of a contaminated section (by any of its groups, whatever the row order),
    an overlay that the close pairs make unlikely (verify), a partial overlay, sections that are not comparable, a
    cluster of close pairs, geometry without any metadata key; and the town bridges of the testbeds as active
    sections."""
    from collections import OrderedDict
    from scipy.spatial.distance import cdist
    import metatoken_farm_checks as fc
    import metatoken_fixture as fixture
    rng = np.random.default_rng(12)

    def tissue(n, x0, x1, y0, y1, angle=0.0):
        return fixture.fake_tissue(rng.uniform(0, 1, (n, 2)), (x0, x1, y0, y1), angle=angle)
    # d1 from the graph's query (the second sorted distance: 0 for cells at one point), as from the nearest neighbour
    # alone and by brute force
    xy = np.vstack([rng.uniform(0, 100, (60, 2)).round(2), np.zeros((3, 2)), [[0.0, 0.5]]])
    neighbours, d1 = fc.knn_neighbours(xy, d1=True)
    check(neighbours.shape == (64, 16) and np.allclose(d1, np.sort(cdist(xy, xy), axis=1)[:, 1])
          and np.array_equal(fc.knn_neighbours(xy, k=1, d1=True)[1], d1) and (d1[60:63] == 0).all() and d1[63] == 0.5
          and np.isnan(fc.knn_neighbours(xy[:1], d1=True)[1]).all()
          and np.array_equal(fc.knn_neighbours(xy, query=fc.knn_query(xy, 16)), neighbours),
          "close pairs: every cell's nearest-neighbour distance d1 comes from TERRA's graph query (the same from the "
          "nearest neighbour alone; 0 for cells at one point; the graph from a reused query)")
    check(fc.close_pairs(np.array([0.0, 0.0, 0.5, 3.0, 4.0, 5.0]), 4.0) == (0.25, 1, 0.875)
          and fc.close_pairs(np.array([1.0, 2.0]), 0.0)[0] is None and fc.close_pairs(None, 1.0)[0] is None
          and fc.geometry_outlier(0.01, 0.0025, 5) and not fc.geometry_outlier(0.0099, 0.0, 50)
          and not fc.geometry_outlier(0.03, 0.008, 50) and not fc.geometry_outlier(0.5, 0.0, 4)
          and not fc.geometry_outlier(None, 0.0, 0),
          'close pairs: close share (0 < d1 < 0.25 s; a cell at the position of another is a duplicated row, left '
          'out), close cells, median d1 / s; an outlier needs >= 5 close cells, >= 0.01 and >= 4 x the dataset '
          'median')
    # One dataset: tissues of spacing 100 (four of them clean), a denser one, overlays, duplicated rows, outputs side by
    # side mixed by the row order, a small overlay whose rows come first, interlocking regions, a partial overlay, a
    # section in another coordinate unit and a second output over one part of a large section
    side = 2000 * np.sqrt(20)  # 8,000 cells at the usual density
    facts = OrderedDict((f'1011_batch{k}', audit(f'close_clean{k}', tissue(400, 0, 2000, 0, 2000))) for k in range(4))
    facts['1011_batch4'] = audit('close_dense', tissue(400, 0, 1200, 0, 1200))
    facts['1011_batch5'] = audit('close_overlay', np.vstack([tissue(400, 0, 2000, 0, 2000),
                                                             tissue(300, 0, 2000, 0, 2000, angle=0.6)]),
                                 names=xetg(['RA'] * 400 + ['RB'] * 300))
    xy = tissue(300, 0, 2000, 0, 2000)
    ids = [f'id{i}' for i in range(300)] + [f'id{i}' for i in range(100)]
    facts['1011_batch6'] = audit('close_duplicated', np.vstack([xy, xy[:100]]), ids=ids,
                                 names=xetg(['RA'] * 400, ids=ids))
    # Two outputs side by side, each numbering its cells from the start, their rows interleaved in the file: copy 1 /
    # copy 2 of an id follow the row order, so the copy groups mix both outputs and look overlaid
    order = rng.permutation(600)
    ids = list(np.array([f'id{i}' for i in range(300)] * 2)[order])
    facts['1011_batch7'] = audit('close_interleaved', np.vstack([tissue(300, 0, 1400, 0, 2000),
                                                                 tissue(300, 1600, 3000, 0, 2000)])[order],
                                 columns={c: v[:1] * 600 for c, v in sheet.items()}, ids=ids,
                                 names=[f'{i}_BK21_Lesional Baseline' for i in ids])
    # A small overlay (200 cells over 8,000): diluted in the section's share, plain in its overlaid region
    facts['1011_batch8'] = audit('close_small_overlay', np.vstack([tissue(8000, 0, side, 0, side),
                                                                   tissue(200, 3000, 4400, 3000, 4400, angle=0.6)]),
                                 names=xetg(['RA'] * 8000 + ['RB'] * 200))
    # An overlay without any metadata key (no output folder, no acquisition column, ids that do not repeat)
    facts['1011_batch9'] = audit('close_no_key', np.vstack([tissue(400, 0, 2000, 0, 2000),
                                                            tissue(300, 0, 2000, 0, 2000, angle=0.6)]),
                                 names=[f'cell{i}' for i in range(700)])
    # A second output of 100 cells over one part of 8,000, its rows first, repeating 100 of the ids of the first (which
    # lie all over it): its copy group is copy 1, the first's cells with the same ids copy 2
    host_ids = [f'id{i}' for i in rng.permutation(8000)]
    ids = [f'id{i}' for i in range(100)] + host_ids
    facts['1011_batch10'] = audit('close_rows_first', np.vstack([tissue(100, 4000, 5000, 4000, 5000, angle=0.6),
                                                                 tissue(8000, 0, side, 0, side)]),
                                  ids=ids, names=xetg(['RA'] * 8100, ids=ids))
    # Two acquisition regions interlocked as a checkerboard of 0.8 mm blocks: their core boxes overlap, they mix only
    # along the borders and no cells coincide
    xy = tissue(1600, 0, 4000, 0, 4000)
    blocks = np.where((xy[:, 0] // 800 + xy[:, 1] // 800) % 2 == 0, 'RA', 'RB')
    facts['1011_batch11'] = audit('close_interlocked', xy, names=xetg(list(blocks)))
    # A partial overlay: the second region's frame offset by three quarters of its width (core-box overlap < 0.3)
    facts['1011_batch12'] = audit('close_partial', np.vstack([tissue(400, 0, 2000, 0, 2000),
                                                              tissue(400, 1500, 3500, 0, 2000)]),
                                  names=xetg(['RA'] * 400 + ['RB'] * 400))
    # Another coordinate unit (x 4.7: Xenium pixels), with a second output overlaid (ids repeating)
    ids = [f'id{i}' for i in range(400)] + [f'id{i}' for i in range(300)]
    facts['1011_batch13'] = audit('close_pixels', 4.7 * np.vstack([tissue(400, 0, 2000, 0, 2000),
                                                                   tissue(300, 0, 2000, 0, 2000, angle=0.6)]),
                                  ids=ids, names=xetg(['RA'] * 700, ids=ids))
    # A second output of 150 cells (ids not repeating, one folder) over one part of 8,000 cells
    facts['1011_batch14'] = audit('close_patch', np.vstack([tissue(8000, 0, side, 0, side),
                                                            tissue(150, 4000, 5200, 4000, 5200, angle=0.6)]))
    block = fc.close_pair_facts(facts)['1011']
    f = {s: facts[s] for s in facts}
    check(block['sections'] == 15 and 70 < block['spacing'] < 90 and block['close_share_median'] == 0.0
          and block['not_comparable'] == ['1011_batch13']
          and block['outliers'] == ['1011_batch5', '1011_batch9', '1011_batch12']
          and block['clusters'] == ['1011_batch14']
          and all(f[f'1011_batch{k}']['close_share'] == 0.0 and not f[f'1011_batch{k}']['geometry_outlier']
                  and f[f'1011_batch{k}']['comparable'] for k in range(4)),
          f"close pairs: in one dataset (s {block['spacing']}: the median of the section medians of d1) the tissues "
          f"have no close pairs; outliers are the overlays (the partial one too) and the overlay without a key, the "
          f"second output over one part is a cluster, the section in pixels is not comparable")
    check(f['1011_batch4']['close_share'] == 0.0 and 0.5 < f['1011_batch4']['d1_median_rel'] < 0.7
          and 0.5 < f['1011_batch4']['spacing_rel'] < 0.7 and f['1011_batch4']['comparable']
          and not f['1011_batch4']['geometry_outlier'],
          f"close pairs: a tissue at 0.6 of the spacing (no overlay) is comparable and no outlier (spacing "
          f"{f['1011_batch4']['spacing_rel']} x, close share 0)")
    check(f['1011_batch5']['contaminated'] and f['1011_batch5']['close_share'] >= 0.05
          and f['1011_batch5']['corroboration'] == fc.REGION_CORROBORATE,
          f"close pairs: an overlay of two tissues is a geometry outlier (close share "
          f"{f['1011_batch5']['close_share']}) and corroborates its key")
    check(f['1011_batch6']['duplicated']['rows'] == 100 and not f['1011_batch6']['contaminated']
          and f['1011_batch6']['close_share'] == 0.0 and not f['1011_batch6']['geometry_outlier'],
          'close pairs: 100 duplicated rows of 400 are reported apart (no overlay, no close pairs: the close pairs '
          'leave out cells at the position of another)')
    i7 = f['1011_batch7']['keys']['cell ids']
    check(f['1011_batch7']['contaminated'] and f['1011_batch7']['key'] == 'cell ids' and i7['foreign_mean'] > 0.3
          and f['1011_batch7']['close_share'] == 0.0 and i7['mixed_cells'] >= fc.REGION_JUDGE_CELLS
          and i7['mixed_close_cells'] == 0 and f['1011_batch7']['judged_not']
          and f['1011_batch7']['corroboration'] == fc.REGION_NOT_CORROBORATE['ids'],
          f"close pairs: interleaved outputs side by side look overlaid to the cell ids (foreign {i7['foreign_mean']}) "
          f"but none of their {i7['mixed_cells']} mixed cells has a close pair: judged not an overlay (verify)")
    small = f['1011_batch8']
    check(small['contaminated'] and small['key'] == 'obs_names' and not small['geometry_outlier']
          and small['close_share'] < 0.01
          and small['keys']['obs_names']['best_group']['value'] == 'XETG00001:0011111:RB'
          and small['keys']['obs_names']['best_group']['close_cells'] >= fc.REGION_CLOSE_MIN_CELLS
          and small['corroboration'] == fc.REGION_CORROBORATE,
          f"close pairs: a small overlay (200 of 8,200 cells) is diluted in the section (close share "
          f"{small['close_share']}), its overlaid region corroborates ({small['keys']['obs_names']['best_group']})")
    check(f['1011_batch9'].get('unauditable', '').startswith('no usable acquisition key')
          and not f['1011_batch9']['contaminated'] and f['1011_batch9']['geometry_outlier']
          and 'corroboration' not in f['1011_batch9'],
          'close pairs: an overlay without any metadata key is a geometry outlier (the check WARNs a testbed section '
          'to verify, INFO otherwise)')
    first = f['1011_batch10']
    check(first['contaminated'] and first['key'] == 'cell ids' and first['close_share'] < 0.01
          and not first['geometry_outlier'] and first['keys']['cell ids']['best_group']['value'] == 'copy 1'
          and first['corroboration'] == fc.REGION_CORROBORATE,
          f"close pairs: a small second output whose rows come first (copy 1) corroborates by its own copy group, "
          f"whatever the row order ({first['keys']['cell ids']['best_group']})")
    lock = f['1011_batch11']
    check(lock['contaminated'] and lock['overlay'] > 0.9 and lock['keys']['obs_names']['mixed_cells'] >= 500
          and lock['close_share'] == 0.0 and lock['judged_not']
          and lock['corroboration'] == fc.REGION_NOT_CORROBORATE['acquisition'],
          f"close pairs: two regions interlocked as a checkerboard (core boxes overlap {lock['overlay']}, "
          f"{lock['keys']['obs_names']['mixed_cells']} mixed cells, no close pair) are judged not an overlay, with "
          "the hint of an acquisition key (interlocking pieces), not the row order")
    part = f['1011_batch12']
    check(part['contaminated'] and part['partial'] and part['overlay'] < fc.REGION_OVERLAY
          and part['keys']['obs_names']['partial'] and part['keys']['obs_names']['mixed_corroborate']
          and part['contacts'] == [] and part['corroboration'] == fc.REGION_CORROBORATE and part['labels'],
          f"close pairs: two regions whose core boxes overlap by {part['overlay']} (border contact by the boxes) but "
          "whose mixed cells sit on cells of the other region are a partial overlay")
    pixels = f['1011_batch13']
    check(pixels['contaminated'] and not pixels['comparable'] and pixels['spacing_rel'] > 2
          and not pixels['geometry_outlier'] and pixels['corroboration'].startswith(fc.REGION_NOT_COMPARABLE),
          f"close pairs: a section in another coordinate unit (spacing {pixels['spacing_rel']} x) is not comparable: "
          f"no corroboration either way ({pixels['corroboration']})")
    patch = f['1011_batch14']
    check(not patch['contaminated'] and not patch['geometry_outlier'] and patch['close_share'] < 0.01
          and patch['cluster']['found'] and patch['cluster']['close_cells'] >= fc.REGION_SCAN_CELLS
          and 4000 <= patch['cluster']['centre'][0] <= 5200 and 4000 <= patch['cluster']['centre'][1] <= 5200,
          f"close pairs: a second output of 150 cells over one part of 8,000 is below the section's floor (close share "
          f"{patch['close_share']}) but a cluster of close pairs ({dict(patch['cluster'])})")
    check(all((f[f'1011_batch{k}']['cluster'] or {}).get('found') is not True for k in (0, 1, 2, 3, 4, 6, 7, 11)),
          'close pairs: no cluster in the sections without close pairs')
    # The town bridges (town_role bridge_conditional): active testbed sections, not already excluded. R1 (amendment
    # B5) ended the bridges of the committed tables, so the rule runs on a copy whose xhs1011 12/13 rows are the R0 ones
    tables, sets, _ = fc.load_tables(TESTBEDS)
    r0_tables = copy.deepcopy(tables)
    for r in r0_tables['town_sections']:
        if r['section'] in ('1011_batch12', '1011_batch13'):
            r.update(town_role='bridge_conditional (only if P0 duplication confirms the halves)',
                     swap_token_section='1011_batch13' if r['section'] == '1011_batch12' else '1011_batch12')
    ctx = {'tables': r0_tables, 'sets': sets}
    roles, fail, active, actions = fc.region_roles('1011_batch12', ctx, {}, set(), {})
    _, _, active50, actions50 = fc.region_roles('1022_batch50', ctx, {}, set(), {})
    check(active and not fail and any('bridge_conditional' in r for r in roles)
          and 'drop it as a town bridge (town_role bridge_conditional)' in actions
          and 'replace it as swap_token_section of 1011_batch13' in actions and not active50 and not actions50,
          f'regions: a town bridge (bridge_conditional, as 1011_batch12/13 at R0) is an active testbed section (WARN '
          f'with an R1 proposal if contaminated: {actions}); an excluded validation section is not')
    _, _, active12, actions12 = fc.region_roles('1011_batch12', {'tables': tables, 'sets': sets}, {}, set(), {})
    check(not active12 and not actions12,
          'regions: on the committed R1 tables 1011_batch12 is no town bridge any more (amendment B5): not active')


# ------------------------------------------------------------------------------------- shell scripts

def fake_lsf(root: Path) -> dict:
    """Stand-ins for bsub (records its arguments, joined by spaces (ARGS) and by | (ARGV), its folder, CELL_SETS of its
    environment and the first line of its script) and bjobs (prints the states of the jobs of FAKE_BJOBS named by -J;
    FAKE_BJOBS_FAIL makes it fail). EMBED_* values of the calling environment are left out (the tests set them)."""
    folder = root / 'lsfbin'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'bsub').write_text(
        '#!/bin/bash\n'
        'n=$(( $(cat "$FAKE_LSF_COUNTER" 2>/dev/null || echo 122) + 1 )); echo "$n" > "$FAKE_LSF_COUNTER"\n'
        '{ echo "ARGS=$*"; printf "ARGV="; printf "%s|" "$@"; echo; echo "PWD=$(pwd)"; '
        'echo "CELL_SETS=${CELL_SETS-unset}"; echo "STDIN=$(head -1)"; echo "--"; } >> "$FAKE_LSF_LOG"\n'
        'echo "Job <$n> is submitted to queue <inference>."\n')
    (folder / 'bjobs').write_text(
        '#!/bin/bash\n'
        'if [ -n "$FAKE_BJOBS_FAIL" ]; then echo "LSF is down" >&2; exit 1; fi\n'
        'name=""; while [ $# -gt 0 ]; do [ "$1" = "-J" ] && name="$2"; shift; done\n'
        'if [ -s "$FAKE_BJOBS" ] && grep -q "^$name " "$FAKE_BJOBS"; then grep "^$name " "$FAKE_BJOBS" | '
        "awk '{print $2}'; else echo \"Job <$name> is not found\" >&2; exit 255; fi\n")
    for name in ('bsub', 'bjobs'):
        (folder / name).chmod(0o755)
    environ = {key: value for key, value in os.environ.items() if not key.startswith('EMBED_')}
    return {**environ, 'PATH': f"{folder}:{os.environ['PATH']}", 'FAKE_LSF_LOG': str(root / 'lsf.log'),
            'FAKE_BJOBS': str(root / 'bjobs.txt'), 'FAKE_LSF_COUNTER': str(root / 'lsf_counter'),
            'PYTHON': sys.executable}


def write_env_file(path: Path, fx: dict, built: dict, terra_src: Path, gpu: str = GPU, env_path: str = '/nonexistent',
                   extra_lines=()):
    d = fx['dir']
    path.write_text('\n'.join([
        f'MI_ROOT="{built["mi"]}"', f'REGISTRY_FILE_PATH="{built["registry"]}"',
        f'MANIFEST_FILE_PATHS="{d / "manifest.tsv"}"', f'TERRA_EVAL_SRC="{terra_src}"',
        f'EXPECTED_TERRA_COMMIT="{COMMIT}"', f'GPU_MODEL="{gpu}"', f'ENV_PATH="{env_path}"',
        f'CORPUS_DATASET_PATH="{d / "gold" / "mi_fixture_corpus.dataset"}"',
        f'SUBSET_SPLIT_FILE_PATH="{d / "tokenizer" / SUBSET_SPLIT}"',
        f'COMPOSITION_FILE_PATH="{d / "tokenizer" / COMPOSITION}"',
        f'CERVILLA_DATASET_PATH="{fx["cervilla"]["dataset"]}"',
        f'CERVILLA_SILVER_FOLDER_PATH="{fx["cervilla"]["silver"]}"',
        f'CERVILLA_SECTIONS_JSON="{fx["cervilla"]["sections_json"]}"', *extra_lines]) + '\n')


def submitted(root: Path) -> list:
    log = root / 'lsf.log'
    if not log.is_file():
        return []
    return [dict(line.split('=', 1) for line in block.strip().splitlines())
            for block in log.read_text().split('--\n') if block.strip()]


def test_submit(root: Path, fx: dict, built: dict, terra_copy: Path):
    env = fake_lsf(root)
    script = HERE / 'submit_metatoken_embeddings.sh'
    env_file = root / 'submit.env'
    runs = fx['runs']

    def submit(phase, names, env_file=env_file, **extra):
        return subprocess.run(['bash', str(script), str(env_file), phase] + ([names] if names else []),
                              capture_output=True, text=True, env={**env, **extra})
    write_env_file(env_file, fx, built, terra_copy / 'src', gpu='')
    result = submit('1a', 'base_rep1')
    check(result.returncode == 1 and 'GPU_MODEL is empty' in result.stderr and not submitted(root),
          'submit: an empty GPU_MODEL is refused')
    write_env_file(env_file, fx, built, terra_copy / 'src', gpu='NVIDIAA100')
    result = submit('1a', 'base_rep1')
    check(result.returncode == 1 and 'differs from registry.yaml' in result.stderr,
          "submit: a GPU_MODEL that is not the registry's is refused")
    write_env_file(env_file, fx, built, terra_copy / 'src')
    mi = built['mi']
    (mi / 'embeddings' / runs['base_rep2']['run_id'] / 'h2' / 'PAD' / 'record.json').unlink()
    (root / 'bjobs.txt').write_text('mtk_embed_no_metatk_rep2_1a RUN\n')
    result = submit('1a', 'base_rep1,base_rep2,no_metatk_rep2', DRY_RUN='1')
    out = result.stdout
    check('base_rep1: complete (phase 1a), skipped' in out and 'base_rep2: 1 incomplete' in out
          and 'no_metatk_rep2: refused, a mtk_embed_no_metatk_rep2_1a job is unfinished' in out
          and result.returncode == 1 and not submitted(root),
          'submit DRY_RUN: complete runs skipped, an unfinished job refused, nothing submitted')
    line = next(line for line in out.splitlines() if line.startswith('DRY_RUN: '))
    check(line.startswith('DRY_RUN: CELL_SETS="xhs1022 h2 town cervilla" bsub -J mtk_embed_base_rep2_1a ')
          and '-gpu "num=1:gmodel=NVIDIAL40S:mode=exclusive_process:block=yes" ' in line
          and f'-env "all,MI_ENV_FILE_PATH={env_file},RUN_ID={runs["base_rep2"]["run_id"]},PHASE=1a" ' in line
          and line.endswith('< embed_metatoken_modes.lsf'),
          'submit DRY_RUN prints the bsub line (CELL_SETS, job name, pinned gmodel, -env with the run and phase)')
    defaults = resource_words()
    check(f' bsub -J mtk_embed_base_rep2_1a {shell_words(defaults)} -gpu "' in line,
          f'submit DRY_RUN: the job resources are on the line; an env file without EMBED_* gives the #BSUB values of '
          f'the .lsf ({shell_words(defaults)})')
    (root / 'bjobs.txt').write_text('')
    result = submit('1a', 'base_rep2', CELL_SETS='h2 town')
    jobs = submitted(root)
    check(result.returncode == 0 and len(jobs) == 1 and '-J mtk_embed_base_rep2_1a' in jobs[0]['ARGS']
          and jobs[0]['STDIN'] == '#!/bin/bash' and jobs[0]['PWD'] == str(HERE)
          and jobs[0]['CELL_SETS'] == 'h2 town' and 'CELL_SETS' not in jobs[0]['ARGS']
          and (REPO_ROOT / 'logs' / 'inference' / 'metatoken_integration').is_dir(),
          'submit: bsub < embed_metatoken_modes.lsf from the script folder, CELL_SETS in its environment (-env all); '
          'the logs folder is made')
    check(jobs[0]['ARGV'].startswith('|'.join(['-J', 'mtk_embed_base_rep2_1a', *defaults, '-gpu', ''])),
          'submit: bsub gets -q -G -n -M -R -W as separate arguments (the -R string as one), before -gpu and -env')
    result = submit('1a', 'base_rep2', FAKE_BJOBS_FAIL='1')
    check(result.returncode == 1 and 'refused' in result.stdout and len(submitted(root)) == 1,
          'submit: a failing bjobs refuses the run')
    result = submit('1b', 'no_metatk_rep1')
    check(result.returncode != 0 and 'not registered runs of phase 1b' in result.stderr,
          'submit: phase 1b covers the token runs only')
    result = submit('1c', '')
    check(result.returncode == 1 and 'Usage' in result.stderr, 'submit: the phase must be 1a or 1b')
    # The resubmission of FARM_metatoken.md step 9 after TERM_MEMLIMIT / TERM_RUNLIMIT: with the EMBED_* lines of the
    # real env file, a value set in the submitting shell reaches bsub (-M with -R, -W) and the DRY_RUN line
    embed_lines = [line for line in (HERE / 'metatoken_integration.env').read_text().splitlines()
                   if line.startswith('EMBED_')]
    embed_env = root / 'submit_embed.env'
    write_env_file(embed_env, fx, built, terra_copy / 'src', extra_lines=embed_lines)
    result = submit('1a', 'base_rep2', env_file=embed_env, DRY_RUN='1')
    check(result.returncode == 0 and f' bsub -J mtk_embed_base_rep2_1a {shell_words(defaults)} -gpu "' in result.stdout,
          'submit DRY_RUN with the EMBED_* lines of metatoken_integration.env: their defaults are the .lsf values')
    bigger = {'EMBED_MEMORY': '128G', 'EMBED_RUN_LIMIT': '12:00'}
    resubmit = resource_words(memory='128G', run_limit='12:00')
    result = submit('1a', 'base_rep2', env_file=embed_env, DRY_RUN='1', **bigger)
    check(result.returncode == 0 and f' bsub -J mtk_embed_base_rep2_1a {shell_words(resubmit)} -gpu "' in result.stdout
          and len(submitted(root)) == 1,
          f'submit DRY_RUN: EMBED_MEMORY=128G EMBED_RUN_LIMIT=12:00 of the submitting shell win over the env file '
          f'({shell_words(resubmit[6:])})')
    result = submit('1a', 'base_rep2', env_file=embed_env, **bigger)
    jobs = submitted(root)
    check(result.returncode == 0 and len(jobs) == 2
          and jobs[1]['ARGV'].startswith('|'.join(['-J', 'mtk_embed_base_rep2_1a', *resubmit, '-gpu', ''])),
          'submit: the resubmission passes -M 128G, the -R string of 128G and -W 12:00 to bsub')
    for name, value in (('EMBED_MEMORY', '128 G'), ('EMBED_RUN_LIMIT', '12h'), ('EMBED_CORES', '0')):
        result = submit('1a', 'base_rep2', env_file=embed_env, **{name: value})
        check(result.returncode == 1 and f"{name}='{value}' is not a bsub value" in result.stderr
              and not result.stdout.strip() and len(submitted(root)) == 2,
              f'submit: a malformed {name} ({value!r}) is refused before any run is looked at')


def test_lsf(root: Path, fx: dict, built: dict, terra_copy: Path):
    venv = root / 'fakevenv'
    (venv / 'bin').mkdir(parents=True)
    (venv / 'bin' / 'activate').write_text(f'export PATH="{venv / "bin"}:$PATH"\n')
    (venv / 'bin' / 'python').write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')
    (venv / 'bin' / 'python').chmod(0o755)
    env_file = root / 'lsf.env'
    write_env_file(env_file, fx, built, terra_copy / 'src', env_path=str(venv))
    base = {**os.environ, 'MI_ENV_FILE_PATH': str(env_file)}
    base.pop('TERRA_SRC', None)
    run_id = fx['runs']['base_rep1']['run_id']
    (built['mi'] / 'embeddings' / run_id / 'xhs1022' / 'PAD' / 'record.json').unlink()
    commit_file = terra_copy / 'TERRA_COMMIT'
    commit_file.write_text('0' * 40 + '\n')
    result = subprocess.run(['bash', str(HERE / 'embed_metatoken_modes.lsf')], cwd=HERE, capture_output=True, text=True,
                            env={**base, 'RUN_ID': run_id, 'PHASE': '1a'})
    commit_file.write_text(COMMIT + '\n')
    check(result.returncode == 2 and 'not EXPECTED_TERRA_COMMIT' in result.stderr,
          'embed .lsf: a TERRA export of another commit stops the job before Python')
    result = subprocess.run(['bash', str(HERE / 'embed_metatoken_modes.lsf')], cwd=HERE, capture_output=True, text=True,
                            env={**base, 'RUN_ID': run_id, 'PHASE': '1a', 'CELL_SETS': 'xhs1022 h2'})
    check(result.returncode == 2 and f'TERRA commit: {COMMIT}' in result.stdout and 'TERRA imported from' in
          result.stdout and "The job runs on 'cpu'" in result.stderr,
          'embed .lsf: the export check passes and the job refuses a host without the pinned GPU (no GPU here)')
    result = subprocess.run(['bash', str(HERE / 'embed_metatoken_modes.lsf')], cwd=HERE, capture_output=True, text=True,
                            env={**base, 'PHASE': '1a'})
    check(result.returncode != 0 and 'RUN_ID' in result.stderr, 'embed .lsf: RUN_ID is required')
    before = snapshot(built['mi'])
    result = subprocess.run(['bash', str(HERE / 'build_metatoken_cellsets.lsf')], cwd=HERE, capture_output=True,
                            text=True, env={**base, 'CELL_SETS': 'xhs1022 h2 town cervilla', 'EXTRA_ARGS': '--dry_run'})
    check(result.returncode == 0 and 'TOTAL 698 cells in 4 cell sets' in result.stdout
          and snapshot(built['mi']) == before, 'cell-set .lsf: the builder runs with the env file (dry run of the 4 '
                                               'sets, Cervilla paths added)')


# ------------------------------------------------------------------------------------------------- main

def main():
    global LOG
    parser = argparse.ArgumentParser()
    parser.add_argument('--scratch', default=None,
                        help='Folder in which a new temporary folder is made (default: the system temporary folder).')
    cli = parser.parse_args()
    if cli.scratch:
        Path(cli.scratch).mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix='test_metatoken_inference_', dir=cli.scratch)).resolve()
    os.environ.setdefault('HF_DATASETS_CACHE', str(root / 'hf_cache'))
    os.environ.setdefault('HF_HOME', str(root / 'hf_home'))
    LOG = open(root / 'test.log', 'w')
    print(f'Working in {root} (log: {LOG.name})')
    test_scripts()
    test_help()
    test_runbook_job_check(root)
    test_runbook_r2_lines(root)
    test_runbook_new_lines(root)
    test_selection_keys(root)
    test_modes_unit()
    test_lookups_unit()
    test_section_tables(root)
    test_r1_state()
    test_farm_checks(root)
    import terra
    logging.basicConfig(level=logging.WARNING, stream=LOG, force=True)
    # The eval TERRA as an export with its TERRA_COMMIT: a link for this process, a copy for the shell scripts
    source = Path(terra.__file__).resolve().parent.parent
    (root / 'terra_link').mkdir()
    os.symlink(source, root / 'terra_link' / 'src')
    (root / 'terra_link' / 'TERRA_COMMIT').write_text(COMMIT + '\n')
    os.environ['TERRA_SRC'] = str(root / 'terra_link' / 'src')
    terra_copy = root / 'terra_copy'
    shutil.copytree(source / 'terra', terra_copy / 'src' / 'terra', ignore=shutil.ignore_patterns('__pycache__'))
    (terra_copy / 'TERRA_COMMIT').write_text(COMMIT + '\n')
    fx = build_fixture(root)
    built = test_builder(root, fx)
    test_hook(root, fx, built)
    test_embed(root, fx, built)
    logs = REPO_ROOT / 'logs'
    made_logs = not logs.exists()
    try:
        test_submit(root, fx, built, terra_copy)
        test_lsf(root, fx, built, terra_copy)
    finally:
        # The submit script makes ../../logs/inference/metatoken_integration next to the scripts: remove what the
        # test made (empty folders only)
        if made_logs and logs.is_dir() and not any(p.is_file() for p in logs.rglob('*')):
            shutil.rmtree(logs)
    print(f'\nAll {N_PASS} checks passed.')


if __name__ == '__main__':
    main()

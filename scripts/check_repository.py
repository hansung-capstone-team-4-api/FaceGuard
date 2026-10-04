"""CPU-only checks of shared records, source syntax and publication boundaries."""
import ast
import json
import math
from pathlib import Path
import subprocess
import sys
import zipfile

from build_shared_reports import dataset, raw_cosine

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    # Inspect only the published tree when Git is present, not ignored local weights.
    try:
        raw = subprocess.check_output(['git', 'ls-files', '--cached', '-z'], cwd=ROOT)
        files = [ROOT / p.decode() for p in raw.split(b'\0') if p]
    except (FileNotFoundError, subprocess.CalledProcessError):
        files = [p for folder in ['scripts', 'configs', 'runs', 'reports', 'third_party'] for p in (ROOT / folder).rglob('*') if p.is_file() and p.suffix in ['.py', '.json', '.csv']]
    require(files, 'No shared files found')
    parsed = 0
    sources = 0
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        require(path.exists(), f'Tracked file missing: {rel}')
        require(path.stat().st_size < 95 * 1024**2, f'File exceeds publication size policy: {rel}')
        require(not rel.startswith(('.venv/', 'logs/', '.cache/')), f'Local artifact tracked: {rel}')
        require(not rel.startswith('inputs/') or rel == 'inputs/README.md', f'Original input tracked: {rel}')
        require(path.suffix not in {'.onnx', '.safetensors', '.pt', '.pth', '.bin', '.npy', '.npz', '.pem', '.key'}, f'Private/model artifact tracked: {rel}')
        require(not path.name.startswith('.env'), f'Credentials file tracked: {rel}')
        if rel.startswith('runs/'):
            require(path.suffix in {'.json', '.csv', '.py'}, f'Run image/log tracked: {rel}')
        if path.suffix == '.json':
            json.loads(path.read_text())
            parsed += 1
        if path.suffix == '.py':
            ast.parse(path.read_text(), filename=rel)
            sources += 1
    data = dataset()
    require(data['valid_run_count'] >= 38, 'Historical valid run records missing')
    require(data['stored_evaluation_rows_including_controls_and_reuse'] >= 348, 'Historical evaluation records missing')
    paired = protected = 0
    records = json.loads((ROOT / 'runs/identity_all_reassessment_20261003/summary.json').read_text())['records']
    for record in records:
        rows = json.loads((ROOT / 'runs' / record['run'] / 'metrics.json').read_text())['results']
        for condition in record['conditions']:
            name = Path(condition['output']).name
            row = next(r for r in rows if r['file'] == name)
            require(math.isclose(raw_cosine(row), condition['protected'], abs_tol=1e-12), f'Reassessment value mismatch: {name}')
            protected += 1
            if condition['matched_clean_control_present']:
                clean_name = name.replace(record['variant'], 'clean', 1)
                clean = next(r for r in rows if r['file'] == clean_name)
                require(math.isclose(raw_cosine(clean), condition['clean'], abs_tol=1e-12), f'Clean score mismatch: {clean_name}')
                paired += 1
    for case in data['comparisons']:
        require((ROOT / case['metrics']).is_file(), f'Missing numeric source: {case["metrics"]}')
        require(case['identity_nonmatch_validated'] is False, 'Identity claim needs independent validation')
        require(case['paired_clean_valid'] or case['clean'] is None, 'Invalid control presented as valid')
        for key in ['clean', 'protected', 'random']:
            value = case[key]
            require(value is None or math.isfinite(value) and -1.000001 <= value <= 1.000001, f'Invalid cosine: {case}')
    # Vendored sources must retain the provenance bytes, including the tokenizer.
    vendored = 0
    for manifest in (ROOT / 'third_party').glob('*/source_manifest.json'):
        import hashlib
        for item in json.loads(manifest.read_text())['files']:
            path = manifest.parent / item['file']
            require(path.is_file(), f'Missing vendored file: {path}')
            require(hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], f'Vendored source changed: {path}')
            vendored += 1
    deck = ROOT / 'presentations/team_review_20261004/딥페이크_실험총정리_레몬클라우드_20261004.pptx'
    with zipfile.ZipFile(deck) as archive:
        require(archive.testzip() is None, 'Presentation ZIP damaged')
        slides = [n for n in archive.namelist() if n.startswith('ppt/slides/slide') and n.endswith('.xml')]
        require(len(slides) == 25, 'Reviewed presentation should have 25 slides')
    require(deck.with_suffix('.pdf').read_bytes().startswith(b'%PDF'), 'Reviewed PDF missing/damaged')
    require((ROOT / 'presentations/templates/lemon-cloud.pptx').is_file(), 'Template missing')
    subprocess.run([sys.executable, str(ROOT / 'scripts/build_shared_reports.py'), '--check'], check=True, cwd=ROOT)
    print(json.dumps({'status': 'passed', 'json_records': parsed, 'python_sources': sources, 'protected_scores_checked': protected, 'matched_clean_scores_checked': paired, 'vendored_source_hashes': vendored, 'valid_runs': data['valid_run_count'], 'stored_rows': data['stored_evaluation_rows_including_controls_and_reuse'], 'scope': 'CPU records and publication checks; no synthesis or protection validation'}, ensure_ascii=False))


if __name__ == '__main__':
    main()

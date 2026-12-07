#!/usr/bin/env python3
"""Check Nemo's finite microphone-capture lifecycle model with checksum-pinned TLC
and (optionally) verify the unbounded Lean 4 proofs in verification/capture-lean."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'verification/capture'
LEAN_DIR = ROOT / 'verification/capture-lean'
TLC_URL = 'https://github.com/tlaplus/tlaplus/releases/download/v1.7.4/tla2tools.jar'
TLC_SHA256 = '936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88'


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_sources(root: Path) -> None:
    bindings = json.loads((MODEL / 'source-map.json').read_text())
    changed = [
        name for name, entry in bindings.items()
        if not (root / name).is_file() or digest(root / name) != entry['sha256']
    ]
    if changed:
        raise RuntimeError(
            'Modeled capture source changed; review the action mapping and source-map.json: '
            + ', '.join(changed)
        )


def java_command():
    candidates = [
        os.environ.get('JAVA'),
        str(Path(os.environ['JAVA_HOME']) / 'bin/java') if os.environ.get('JAVA_HOME') else None,
        '/opt/homebrew/opt/openjdk@21/bin/java',
        shutil.which('java'),
    ]
    for candidate in filter(None, candidates):
        try:
            result = subprocess.run([candidate, '-version'], capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                return candidate, result.stderr.strip() or result.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            pass
    raise RuntimeError('Install Java 17+ (for example brew install openjdk@21), or set JAVA to its executable')


def run_case(java: str, jar: Path, output: Path, name: str, configuration: str):
    folder = output / name
    folder.mkdir()
    config = folder / 'Capture.cfg'
    config.write_text(configuration)
    shutil.copyfile(MODEL / 'Capture.tla', folder / 'Capture.tla')
    command = [
        java, '-XX:+UseParallelGC', '-Xmx512m', '-cp', str(jar), 'tlc2.TLC',
        '-workers', '1', '-seed', '1', '-fp', '0', '-metadir', 'states',
        '-config', 'Capture.cfg', 'Capture.tla',
    ]
    try:
        result = subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired as error:
        chunks = [error.stdout or '', error.stderr or '']
        log = ''.join(chunk.decode(errors='replace') if isinstance(chunk, bytes) else chunk for chunk in chunks)
        (folder / 'tlc.log').write_text(log + '\nTLC exceeded the 60-second timeout.\n')
        raise RuntimeError(f'{name}: TLC timed out; partial output retained in {folder / "tlc.log"}') from error
    log = result.stdout + result.stderr
    (folder / 'tlc.log').write_text(log)
    violations = [
        line for line in log.splitlines()
        if line.startswith('Error: Invariant ') or line.startswith('Error: Deadlock ')
    ]
    if result.returncode == 0 and 'Model checking completed. No error has been found.' in log:
        status = 'passed'
    elif result.returncode in (11, 12) and violations:
        status = 'counterexample'
    else:
        raise RuntimeError(f'{name}: TLC did not complete a valid check; inspect {folder / "tlc.log"}')
    return {
        'status': status,
        'exit_code': result.returncode,
        'violations': violations,
        'command': command,
        'cwd': str(folder),
        'log': str(folder / 'tlc.log'),
        'states': [line for line in log.splitlines() if 'distinct states found' in line],
    }


def source_mutation_check(output: Path) -> None:
    with tempfile.TemporaryDirectory(prefix='nemo-capture-mutation-') as temporary:
        scratch = Path(temporary)
        for name in json.loads((MODEL / 'source-map.json').read_text()):
            target = scratch / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        engine_sb = scratch / 'sandbox/engine-local-only.sb'
        before = engine_sb.read_text()
        assert '(deny device-microphone)' in before
        engine_sb.write_text(before.replace('(deny device-microphone)\n', '', 1))
        try:
            check_sources(scratch)
        except RuntimeError as error:
            (output / 'source-mutation.txt').write_text(
                'Scratch Seatbelt change: removed (deny device-microphone) from sandbox/engine-local-only.sb.\n'
                f'Drift gate rejected it: {error}\n'
                'This is source-drift detection, not automatic Rust-to-TLA refinement.\n'
            )
        else:
            raise AssertionError('Source drift gate missed removing (deny device-microphone)')
    check_sources(ROOT)


def run_lean_proofs(output: Path):
    lake = shutil.which('lake') or str(Path.home() / '.elan/bin/lake')
    if not Path(lake).is_file():
        raise RuntimeError('Lean 4 `lake` not found on PATH or ~/.elan/bin/lake')
    build = subprocess.run(
        [lake, 'build'],
        cwd=LEAN_DIR,
        capture_output=True,
        text=True,
        timeout=180,
    )
    audit = subprocess.run(
        [lake, 'env', 'lean', 'CaptureProof.lean'],
        cwd=LEAN_DIR,
        capture_output=True,
        text=True,
        timeout=180,
    )
    log = (
        '=== lake build ===\n'
        + build.stdout + build.stderr
        + '\n=== lake env lean CaptureProof.lean ===\n'
        + audit.stdout + audit.stderr
    )
    (output / 'lean.log').write_text(log)
    if build.returncode != 0 or audit.returncode != 0:
        raise RuntimeError(f'Lean 4 proof check failed; inspect {output / "lean.log"}')
    if "declaration uses 'sorry'" in log or 'sorryAx' in log:
        raise RuntimeError(f'Lean 4 proof contains sorry; inspect {output / "lean.log"}')
    expected_theorems = [
        'CaptureProof.idle_implies_mic_closed',
        'CaptureProof.shutdown_implies_mic_closed',
        'CaptureProof.zero_samples_ever_accepted_outside_window',
        'CaptureProof.no_spontaneous_recording',
        'CaptureProof.stream_open_implies_active_authorized_session',
        'CaptureProof.single_permit_conservation',
        'CaptureProof.monotonic_session_ids',
        'CaptureProof.recording_requires_explicit_user_start_in_trace',
        'CaptureProof.non_capture_processes_never_have_mic',
    ]
    axiom_lines = [line.strip() for line in (audit.stdout + audit.stderr).splitlines() if 'CaptureProof.' in line]
    for theorem in expected_theorems:
        matching = [line for line in axiom_lines if f"'{theorem}'" in line]
        if not matching:
            raise RuntimeError(f'Missing Lean axiom audit for {theorem}; inspect {output / "lean.log"}')
        for line in matching:
            if 'sorryAx' in line or 'Classical.choice' in line:
                raise RuntimeError(f'Unexpected axiom in {line}; inspect {output / "lean.log"}')
    return {
        'status': 'passed',
        'lake': lake,
        'theorems_verified': len(expected_theorems),
        'axioms': axiom_lines,
        'log': str(output / 'lean.log'),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='new evidence directory')
    parser.add_argument('--jar', type=Path, default=ROOT / 'artifacts/formal-tools/tla2tools-1.7.4.jar')
    parser.add_argument('--fetch-tools', action='store_true', help='download the pinned developer-only TLC JAR if missing')
    parser.add_argument('--self-test', action='store_true', help='require all seven broken models and a scratch source edit to be caught')
    parser.add_argument('--check-lean', action='store_true', help='also compile and verify the unbounded Lean 4 proofs')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {'status': 'incomplete', 'model_sha256': digest(MODEL / 'Capture.tla'), 'cases': {}}
    try:
        check_sources(ROOT)
        java, version = java_command()
        jar = args.jar.resolve()
        if not jar.exists() and args.fetch_tools:
            data = urllib.request.urlopen(TLC_URL, timeout=30).read()
            if hashlib.sha256(data).hexdigest() != TLC_SHA256:
                raise RuntimeError('Downloaded TLC checksum mismatch')
            jar.parent.mkdir(parents=True, exist_ok=True)
            jar.write_bytes(data)
        if not jar.is_file() or digest(jar) != TLC_SHA256:
            raise RuntimeError('Missing or incorrect TLC 1.7.4 JAR; use --fetch-tools or --jar')
        report.update(java=version, tlc_sha256=TLC_SHA256)

        baseline = (MODEL / 'Capture.cfg').read_text()
        report['cases']['capture'] = run_case(java, jar, output, 'capture', baseline)
        if report['cases']['capture']['status'] != 'passed':
            raise RuntimeError('Capture invariant failed; preserve and investigate the counterexample')

        deadlock_cfg = (MODEL / 'DeadlockFree.cfg').read_text()
        report['cases']['deadlock_free'] = run_case(java, jar, output, 'deadlock-free', deadlock_cfg)
        if report['cases']['deadlock_free']['status'] != 'passed':
            raise RuntimeError('Deadlock freedom failed; preserve and investigate the counterexample')

        if args.self_test:
            mutations = [
                ('spontaneous-start', 'RequireUserTrigger', 'NoSpontaneousRecording'),
                ('ungated-stop', 'GateBeforeStop', 'NoSamplesOutsideWindow'),
                ('missing-dekker-cancel-gate', 'DekkerCancelGate', 'NoSamplesOutsideWindow'),
                ('premature-idle-on-delivery', 'WaitStreamCloseBeforeIdle', 'IdleMeansMicClosed'),
                ('premature-idle-on-transcribing-cancel', 'WaitStreamCloseOnCancel', 'IdleMeansMicClosed'),
                ('engine-mic-allowed', 'DenyEngineMic', 'NonCaptureProcessesHaveNoMic'),
                ('duplicate-stream-no-permit', 'LinearPermit', 'SinglePermitConservation'),
            ]
            constants = baseline.split('INVARIANTS', 1)[0]
            for name, constant, invariant in mutations:
                config = (
                    constants.replace(f'{constant} = TRUE', f'{constant} = FALSE')
                    + f'INVARIANT {invariant}\n'
                )
                case = run_case(java, jar, output, name, config)
                report['cases'][name] = case
                if case['status'] != 'counterexample' or not any(
                    f'Invariant {invariant} is violated' in line for line in case['violations']
                ):
                    raise RuntimeError(f'Mutation {name} was not caught by its intended invariant {invariant}')
            source_mutation_check(output)
            report['source_mutation_caught'] = True

        if args.check_lean:
            report['lean'] = run_lean_proofs(output)

        check_sources(ROOT)
        assert digest(MODEL / 'Capture.tla') == report['model_sha256'], 'Model changed during verification'
        report['status'] = 'passed'
    except BaseException as error:
        report['error'] = str(error)
        raise
    finally:
        (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': report['status'], 'report': str(output / 'report.json')}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

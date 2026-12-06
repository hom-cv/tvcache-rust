"""Prepare one job's exported training batches for a continuous results-only replay."""
import hashlib
import json
from pathlib import Path

from collect import load_terminal


def prepare_job(job, output):
    """Validate individual batches, keep original clocks, and preserve state across batches."""
    entries = json.loads((job/'export-summary.json').read_bytes())
    batches, skipped, events, verdicts, roots, keys = {}, [], [], [], {}, set()
    base = None
    for entry in entries:
        folder = (job / entry['directory']).resolve()
        if folder.parent != job.resolve():
            raise ValueError('Expected batch directories from one job')
        manifest = json.loads((folder/'manifest.json').read_bytes())
        if manifest['phase'] == 'evaluation':
            skipped.append(entry['directory'])
            continue
        if manifest['kind'] != 'terminal_bench_1_full_weight_rl' or not entry['valid']:
            raise ValueError(f'Invalid training export in {folder}')
        _, _, source = load_terminal(folder)
        if base is None:
            base = manifest
        if (manifest['model_source'] != base['model_source'] or
                manifest['tasks']['commit'] != base['tasks']['commit']):
            raise ValueError('Batches have different base models or benchmark revisions')
        run = manifest['run_id']
        if run in batches:
            raise ValueError(f'Duplicate training batch {run}')
        batches[run] = {k:source[k] for k in ('phase','training_step','policy_version','epoch','training_steps','trace_sha256')}
        batches[run]['directory'] = entry['directory']
        batches[run]['manifest_sha256'] = hashlib.sha256((folder/'manifest.json').read_bytes()).hexdigest()
        with (folder/'events.jsonl').open() as stream:
            for line in stream:
                e = json.loads(line)
                if e['event'] not in ('trajectory_start','tool_call','verification','trajectory_end','snapshot_probe'):
                    continue
                if e['event'] == 'trajectory_start':
                    if roots.setdefault(e['task_id'],e['root_id']) != e['root_id']:
                        raise ValueError(f"Setup changed for {e['task_id']}; evaluate its batches separately")
                elif e['event'] == 'tool_call':
                    keys.add((e['task_id'],e['prefix_id']))
                elif e['event'] == 'trajectory_end':
                    verdicts.append(e['verifier_passed'])
                    for field in ('prompt_ids','response_ids','response_mask'):
                        e.pop(field,None)
                e.update(batch_run_id=run, run_id=job.name,
                         event_id=f"{run}/{e['event_id']}",trajectory_id=f"{run}/{e['trajectory_id']}")
                events.append(e)
    if not batches:
        raise ValueError('No training batches in this job export')
    events.sort(key=lambda e:e['timestamp_ns'])
    merged = dict(base, run_id=job.name, training_batches=batches, excluded_evaluation_batches=skipped,
                  training_steps=max(b['training_steps'] for b in batches.values()))
    for field in ('epoch','policy_version'):
        merged.pop(field)
    validation = dict(valid=True,trajectories=len(verdicts),successful_trajectories=sum(verdicts),
                      tool_calls=sum(e['event']=='tool_call' for e in events),unique_stateful_keys=len(keys),
                      snapshot_probes=sum(e['event']=='snapshot_probe' for e in events))
    output.mkdir(parents=True,exist_ok=False)
    for name,data in [('manifest',merged),('validation',validation)]:
        (output/(name+'.json')).write_text(json.dumps(data,indent=2)+'\n')
    with (output/'events.jsonl').open('w') as stream:
        for event in events:
            stream.write(json.dumps(event)+'\n')
    return output

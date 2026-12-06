"""Same-format synthetic batches check cross-update cache reuse without training a model."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'analysis/pilot'))
from terminal_replay import load_input, simulate
from training_export import prepare_job


def batch(job, version):
    name = f'step-{version+1:03}-training-policy-{version:03}'
    folder = job/name
    folder.mkdir()
    phase = dict(phase='training',epoch=version+1,policy_version=version)
    manifest = dict(run_id=name,kind='terminal_bench_1_full_weight_rl',cache_mode='off',
                    tasks={'commit':'fixture'},training_steps=version,
                    model_source={'repo_id':'fixture','revision':'fixture-base'},**phase)
    validation = dict(valid=True,trajectories=1,successful_trajectories=1,tool_calls=1,
                      unique_stateful_keys=1,snapshot_probes=0)
    start = (version+1)*10**9
    events = [dict(event='trajectory_start',root_id='root',image_id='image',sandbox_setup={'wall_ms':1}),
              dict(event='tool_call',arguments={'command':'pwd'},parent_prefix_id='root',prefix_id='prefix',
                   state_mutating=True,start_ns=start,end_ns=start+10**6,execution_ms=1,
                   cache_status='off',result=dict(exit_code=0,stdout='/app',stderr='')),
              dict(event='verification',start_ns=start+2*10**6,end_ns=start+3*10**6,execution_ms=1),
              dict(event='trajectory_end',calls=1,verifier_passed=True)]
    for i,e in enumerate(events):
        e.update(phase,training_step=version+1,run_id=name,task_id='task',event_id=i,
                 trajectory_id='same-local-id',timestamp_ns=e.get('end_ns',start+i))
    (folder/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    for stem,data in [('manifest',manifest),('validation',validation)]:
        (folder/(stem+'.json')).write_text(json.dumps(data))
    return dict(directory=name,**validation)


class TrainingExportTest(unittest.TestCase):
    def test_warm_cache_and_identity_across_batches(self):
        with TemporaryDirectory() as tmp:
            job = Path(tmp)
            entries = [batch(job,i) for i in (0,1)]
            (job/'export-summary.json').write_text(json.dumps(entries[::-1]))
            folder = prepare_job(job,job/'combined')
            data,_,_,source = load_input(folder)
            self.assertEqual(len(source['training_batches']),2)
            self.assertEqual(len({c['trajectory'] for c in data['calls']}),2)
            self.assertEqual(len({c['source_event_id'] for c in data['calls'] if not c['verifier']}),2)
            path = job/'input.json'
            path.write_text(json.dumps(data))
            self.assertEqual(simulate(path,'lru',10**6)['value_hits'],1)
            data,_,_,_ = load_input(job/entries[1]['directory'])
            path.write_text(json.dumps(data))
            self.assertEqual(simulate(path,'lru',10**6)['value_hits'],0)

    def test_mixed_versions_fail_validation(self):
        with TemporaryDirectory() as tmp:
            job = Path(tmp)
            folder = job/batch(job,1)['directory']
            p = folder/'events.jsonl'
            rows = list(map(json.loads,p.read_text().splitlines()))
            rows[1]['policy_version'] = 0
            p.write_text(''.join(json.dumps(e)+'\n' for e in rows))
            with self.assertRaisesRegex(ValueError,'policy version'):
                load_input(folder)


if __name__ == '__main__':
    unittest.main()

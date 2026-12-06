"""Evaluate fixed policies under cache pressure on saved SQL and terminal traces."""
import argparse
import asyncio
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from collect import BINARY, POLICIES, REPO, ROOT, in_process, load_bird, start_server
from training_export import prepare_job
from terminal_replay import collect as terminal_collect, load_input, simulate
sys.path.insert(0, str(ROOT/'tvclient'))
from tvclient import TVCacheClient

FRACTIONS=(1/64,1/32,1/16,1/8,1/4,3/8,1/2,5/8,3/4,7/8,1,1.25)
SOURCE_REVISION='56c2b1902da0bfa41d947750ed9fa0f975a83ec1'
SQL_CASES=('full-dev','mixed-pressure','table-scans','page-sweep')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def reference_path(path):
    path=Path(path).resolve()
    try:return str(path.relative_to(ROOT))
    except ValueError:return str(path)
def save(path,data): path.write_text(json.dumps(data,indent=2)+'\n')
def budgets(footprint): return sorted({max(1,round(footprint*f)) for f in FRACTIONS}|{2**30,2**31})


def serial_input(calls,groups,path):
    rows=[dict(task_id=c.task_id,path=list(c.path),value=c.cache_value(),runtime_ms=int(c.cost_ms),
               observed_runtime_us=round(c.cost_ms*1000),group=g) for c,g in zip(calls,groups,strict=True)]
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    return rows


def inventory(graph):
    values,nodes=set(),set()
    def walk(task,node,path):
        if path:
            nodes.add((task,path))
            if node['value'] is not None:values.add((task,path))
        for key,child in node['children'].items():walk(task,child,path+(key,))
    for task,g in graph.items():walk(task,g['root'],())
    return values,nodes,sum(g['size_in_bytes'] for g in graph.values())


async def audit_case(case,policy,budget,model,server_pid,output=None,observe=None):
    counts=dict(hits=0,misses=0,values_evicted=0,nodes_evicted=0,insertions=0,rejected_inserts=0,
                peak_cache_bytes=0,peak_server_rss_bytes=0)
    operations=[];previous_values=set();previous_nodes=set()
    async with TVCacheClient() as client:
        async def insert(row,time,expected=None):
            nonlocal previous_values,previous_nodes
            result=await client.insert(row['task_id'],row['path'],row['value'],None,runtime=row['runtime_ms'])
            if expected is not None:assert result.value_inserted==expected
            values,nodes,size=inventory(await client.dump_all())
            removed=previous_values-values
            counts['values_evicted']+=len(removed)
            counts['nodes_evicted']+=len(previous_nodes-nodes)
            counts['insertions']+=int(result.value_inserted)
            counts['rejected_inserts']+=int(not result.value_inserted)
            counts['peak_cache_bytes']=max(counts['peak_cache_bytes'],size)
            assert size<=budget
            for line in Path(f'/proc/{server_pid}/status').read_text().splitlines():
                if line.startswith('VmRSS:'):
                    counts['peak_server_rss_bytes']=max(counts['peak_server_rss_bytes'],int(line.split()[1])*1024)
            operations.append(dict(kind='insert',admitted=result.value_inserted,evicted_values=len(removed),
                                   resident_values=len(values),cache_bytes=size))
            if observe:
                observe(time,row,"store" if result.value_inserted else "reject",values,nodes,size)
            previous_values,previous_nodes=values,nodes
        if case['kind']=='terminal':
            calls=case['input']['calls']
            for event in model['events']:
                if event['kind']=='lookup':
                    row=calls[event['request']]
                    async with await client.find(row['task_id'],row['path']) as found:
                        hit=found.value is not None and row['value'] is not None
                        assert hit==event['hit']
                        if hit:assert found.value==row['value']
                        assert found.sandbox_id is None
                    counts['hits']+=int(hit);counts['misses']+=int(not hit)
                    if observe and not row['verifier']:
                        observe(event['time_us'],row,'hit' if hit else 'miss')
                elif event['kind']=='insert':
                    row=calls[event['source']]
                    await insert(dict(row,runtime_ms=min(2**32-1,row['tool_us']//1000)),event['time_us'],event['value_inserted'])
            assert counts['hits']==model['value_hits'] and counts['misses']==model['misses']
        else:
            for index,row in enumerate(case['input'],1):
                async with await client.find(row['task_id'],row['path']) as found:
                    hit=found.value is not None and row['value'] is not None
                    if hit:assert found.value==row['value']
                counts['hits']+=int(hit);counts['misses']+=int(not hit)
                if observe:
                    observe(index,row,'hit' if hit else 'miss')
                if not hit and row['value'] is not None:await insert(row,index)
            assert counts['hits']==model['hits'] and counts['misses']==model['misses']
        assert counts['peak_cache_bytes']==model['peak_cache_bytes']
        assert counts['rejected_inserts']==model['rejected_inserts']
    result=dict(case=case['name'],policy=policy,budget_bytes=budget,**counts,matched_simulator=True,
                scope='TCP cache-policy audit in simulated event order; no actual SQL/shell execution or wall-speed claim',
                rss_scope='server process RSS sampled after inserts, not active sandbox RAM',operations=operations)
    if output is not None:save(output,result)
    return {k:v for k,v in result.items() if k!='operations'}


def prepare_sql_inputs(output):
    """Read only the pinned query logs/manifests; never touch the SQL working tree."""
    for name in SQL_CASES:
        folder=output/'inputs/sql'/name;folder.mkdir(parents=True,exist_ok=True)
        for filename in ('manifest.json','queries.jsonl'):
            raw=subprocess.check_output(['git','-C',str(ROOT/'verl-spider'),'show',
                f'{SOURCE_REVISION}:traces/bird-perlmutter-extended/{name}/{filename}'])
            path=folder/filename
            if path.exists():assert path.read_bytes()==raw, f'Saved SQL input changed: {path}'
            else:path.write_bytes(raw)
    readme=subprocess.check_output(['git','-C',str(ROOT/'verl-spider'),'show',
        f'{SOURCE_REVISION}:traces/bird-perlmutter-extended/README.md'])
    (output/'inputs/sql/README.md').write_bytes(readme)
    save(output/'inputs/sql/source.json',dict(repository='hom-cv/verl-spider',revision=SOURCE_REVISION,
        kind='completed ordered immutable SQLite query execution, no model or training'))


def history_sensitivity(output,cases=None):
    output=output.resolve()
    if cases is None:cases=json.loads((output/'evaluation.json').read_text())['cases']
    rows=[]
    for case in (c for c in cases if c['name'] in ('terminal','sql-mixed-pressure')):
        folder=Path(case['folder'])
        arg='--simulate-stateful=' if case['kind']=='terminal' else '--simulate='
        source=folder/('timed-input.json' if case['kind']=='terminal' else 'calls.jsonl')
        for fraction in (.0625,.25,1.):
            budget=round(case['footprint']*fraction)
            for window in (64,256,1024,4096):
                r=json.loads(subprocess.check_output([str(BINARY),arg+str(source),'--eviction-policy=cost_aware',
                    f'--high-watermark-bytes={budget}',f'--recent-request-window={window}']))
                row=dict(workload=case['name'],fraction=fraction,budget_bytes=budget,window=window,
                    hits=r.get('value_hits',r.get('hits')),observed_tool_time_saved_us=r['observed_tool_time_saved_us'],
                    peak_cache_bytes=r['peak_cache_bytes'])
                if window==4096:
                    original=next(x for x in case['rows'] if x['budget_bytes']==budget and x['policy']=='cost_aware')
                    assert row['hits']==original['hits']
                rows.append(row)
    save(output/'history-sensitivity.json',dict(rows=rows,primary_window=4096,server_sha256=sha(BINARY),
        scope='Exploratory sensitivity only; default policy and main comparison unchanged.',command=sys.argv))


def run(trace,output):
    trace,output=trace.resolve(),output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    if (output/'evaluation.json').exists():raise ValueError('Choose a new output directory')
    save(output/'design.json',dict(primary_candidate='existing cost_aware, unchanged',baselines=list(POLICIES[:-1]),
        fractions=FRACTIONS,large_controls_bytes=[2**30,2**31],highlight_fraction=.25,
        snapshots=False,terminal_schedule='recorded arrivals and delayed same-rollout completion',
        sql_schedule='recorded serial order',sql_cases=list(SQL_CASES),
        note='No policy tuning or reordering; quarter footprint chosen before new sweep. All SQL cases retained.'))
    prepare_sql_inputs(output)
    cases=[]
    if (trace/'export-summary.json').is_file():
        trace=prepare_job(trace,output/'training-input')
    data,_,_,source=load_input(trace)
    temp=output/'terminal-footprint-input.json';temp.write_text(json.dumps(data)+'\n')
    footprint=simulate(temp,'none',0)['peak_cache_bytes']
    folder=output/'terminal';report=terminal_collect(trace,folder,budgets(footprint),results_only=True)
    audit_input=json.loads((folder/'timed-input.json').read_text());audit_input['record_events']=True
    save(folder/'audit-input.json',audit_input)
    cases.append(dict(name='terminal',title='Terminal-Bench',kind='terminal',folder=str(folder),footprint=footprint,
        source=report['trace'],rows=report['cpu'],input=audit_input))
    for name in SQL_CASES:
        source_dir=output/'inputs/sql'/name
        calls,groups,source=load_bird(source_dir)
        source.update(source_revision=SOURCE_REVISION,tool_calls=len(calls),replay_kind='serial',
                      recorded_tool_us=sum(round(c.cost_ms*1000) for c in calls),
                      source_kind='completed ordered SQLite benchmark, no model or training')
        _,full=in_process(calls,groups,[])
        footprint=full['peak_cache_bytes'];grid=budgets(footprint)
        rows,full=in_process(calls,groups,grid)
        folder=output/('sql-'+name);folder.mkdir()
        payload=serial_input(calls,groups,folder/'calls.jsonl')
        report=dict(trace=source,cpu=rows,unbounded=full,tcp=[])
        save(folder/'replay-data.json',report)
        cases.append(dict(name='sql-'+name,title='SQL '+name,kind='sql',folder=str(folder),footprint=footprint,
                          source=source,rows=rows,input=payload))
        print(name,'calls',len(calls),'full accounted bytes',footprint,flush=True)
    audits=[]
    for case in cases:
        if case['name'] not in ('terminal','sql-mixed-pressure'):continue
        folder=Path(case['folder']);(folder/'audit').mkdir()
        for fraction in (.25,1.):
            budget=round(case['footprint']*fraction)
            for policy in POLICIES:
                if case['kind']=='terminal':model=simulate(folder/'audit-input.json',policy,budget)
                else:
                    model=next(r for r in case['rows'] if r['policy']==policy and r['budget_bytes']==budget)
                with start_server(policy,budget) as server:
                    result=asyncio.run(audit_case(case,policy,budget,model,server.pid,folder/'audit'/f'{policy}-{budget}.json'))
                audits.append(result)
                print('audit',case['name'],fraction,policy,'hits',result['hits'],'evicted values',result['values_evicted'],flush=True)
    history_sensitivity(output,cases)
    return finalize(trace,output,cases,audits)


def finalize_saved(trace,output):
    trace,output=trace.resolve(),output.resolve()
    if (trace/'export-summary.json').is_file():
        trace=output/'training-input'
    cases=[]
    for name in ('terminal',*('sql-'+n for n in SQL_CASES)):
        folder=output/name;report=json.loads((folder/'replay-data.json').read_text())
        footprint=report['unbounded']['peak_cache_bytes']
        cases.append(dict(name=name,title='Terminal-Bench' if name=='terminal' else name.replace('sql-','SQL '),
            kind='terminal' if name=='terminal' else 'sql',folder=str(folder),footprint=footprint,
            source=report['trace'],rows=report['cpu']))
        if name=='terminal':assert report['trace']['trace_sha256']==sha(trace/'events.jsonl')
        else:assert report['trace']['trace_sha256']==sha(output/'inputs/sql'/name[4:]/'queries.jsonl')
    audits=[]
    for p in sorted(output.glob('*/audit/*.json')):
        d=json.loads(p.read_text());assert d['matched_simulator']
        audits.append({k:v for k,v in d.items() if k!='operations'})
    assert len(audits)==16
    return finalize(trace,output,cases,audits)


def finalize(trace,output,cases,audits):
    # Save the main data before deriving figures: no replay is required for redraw.
    result=dict(cases=[{k:v for k,v in c.items() if k!='input'} for c in cases],audits=audits,
                gpu_hours=0,command=sys.argv,server_sha256=sha(BINARY),
                source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),
                    Path(__file__).with_name('collect.py').resolve(),Path(__file__).with_name('training_export.py').resolve(),Path(__file__).with_name('terminal_replay.py').resolve(),
                    *sorted((REPO/'src').rglob('*.rs'))]},
                input_sha256={reference_path(p):sha(p) for p in [trace/'events.jsonl',trace/'manifest.json',
                    *sorted((output/'inputs/sql').rglob('manifest.json')),*sorted((output/'inputs/sql').rglob('queries.jsonl'))]})
    save(output/'evaluation.json',result)
    rows=[]
    for case in result['cases']:
        for row in case['rows']:
            rows.append(dict(workload=case['name'],fraction=row['budget_bytes']/case['footprint'],
                **{k:v for k,v in row.items() if not isinstance(v,(dict,list))}))
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (output/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace-dir',type=Path,default=ROOT/'tb1-v3-dataset500')
    parser.add_argument('--output-dir',type=Path,required=True)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--finalize-only',action='store_true',help='Rebuild the combined report from saved case/audit files')
    mode.add_argument('--history-only',action='store_true',help='Run the separate reuse-window sensitivity from saved inputs')
    args=parser.parse_args()
    if args.history_only:history_sensitivity(args.output_dir)
    else:(finalize_saved if args.finalize_only else run)(args.trace_dir,args.output_dir)

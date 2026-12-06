"""Capture the live result-cache graph and draw synchronized policy frames."""
import argparse
import asyncio
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from collect import BINARY, start_server, _key
from plot import POLICIES
from poster_policy_eval import audit_case, sha
from terminal_replay import simulate

ORDER = ('lru', 'lfu', 'ttl_and_watermark', 'cost_aware')
INK, MUTED, LIGHT = '#182c3e', '#4e6578', '#e1e8ed'
KEPT, STORED, REJECTED, EVICTED, HIT = '#14556a', '#208457', '#a35410', '#b53e54', '#475ac4'


def read(path):
    return json.loads(path.read_bytes())


def capture(evaluation, case_name, output):
    study = read(evaluation)
    if sha(BINARY) != study['server_sha256']:
        raise ValueError('Use the same binary as the evaluation')
    case = next(c for c in study['cases'] if c['name'] == case_name)
    folder = evaluation.parent / case_name
    terminal = case['kind'] == 'terminal'
    source = folder / ('audit-input.json' if terminal else 'calls.jsonl')
    if terminal:
        case['input'] = read(source)
        if case['input']['mode'] != 'values' or not case['input']['record_events']:
            raise ValueError('Expected a timed results-only audit input')
        calls = [r for r in case['input']['calls'] if not r['verifier']]
    else:
        calls = [json.loads(line) for line in source.read_text().splitlines()]
        case['input'] = calls
    ids, catalog = {}, []
    for row in calls:
        task, path = row['task_id'], tuple(row['path'])
        for depth in range(1, len(path)+1):
            key = (task, path[:depth])
            if key not in ids:
                node = len(catalog) + 1
                ids[key] = node
                catalog.append(dict(id=node, task=task, parent=ids.get((task, path[:depth-1])), key=path[depth-1]))
    if terminal:
        for item in catalog:
            item['tool'] = json.loads(item['key'])['command']
    else:
        query_file = evaluation.parent/'inputs/sql/mixed-pressure/queries.jsonl'
        if sha(query_file) != case['source']['trace_sha256']:
            raise ValueError('The SQL log differs from the evaluated input')
        queries = [json.loads(line)['sql'] for line in query_file.read_text().splitlines()]
        for row,query in zip(calls,queries,strict=True):
            assert row['path'] == [_key({'sql':query})]
            catalog[ids[row['task_id'], tuple(row['path'])]-1]['tool'] = query
    budget = max(1, round(.25 * case['footprint']))
    histories, audits = {}, {}
    for policy in ORDER:
        previous_values, previous_nodes = set(), set()
        events = []

        def observe(tick, row, action, values=None, nodes=None, size=None):
            nonlocal previous_values, previous_nodes
            event = dict(t=tick, node=ids[row['task_id'], tuple(row['path'])], action=action)
            if values is not None:
                for name, change in [('added', values-previous_values), ('evicted', previous_values-values),
                                     ('nodes_added', nodes-previous_nodes), ('nodes_removed', previous_nodes-nodes)]:
                    event[name] = sorted(ids[key] for key in change)
                previous_values, previous_nodes = values, nodes
                event['bytes'] = size
            events.append(event)

        model = (simulate(source, policy, budget) if terminal else
                 next(r for r in case['rows'] if r['budget_bytes'] == budget and r['policy'] == policy))
        with start_server(policy, budget) as server:
            audit = asyncio.run(audit_case(case, policy, budget, model, server.pid, observe=observe))
        expected = next(r for r in case['rows'] if r['budget_bytes'] == budget and r['policy'] == policy)
        counts = Counter(e['action'] for e in events)
        assert counts['hit'] == expected['hits'] and counts['miss'] == expected['misses']
        assert sum(len(e.get('evicted', ())) for e in events) == audit['values_evicted']
        assert events == sorted(events,key=lambda e:e['t'])
        histories[policy] = events
        audits[policy] = {k:audit[k] for k in ('insertions','values_evicted','rejected_inserts','peak_cache_bytes')}
    payload = dict(case=case_name, run=case['source']['run_id'], calls=len(calls), budget=budget,
                   clock='microseconds' if terminal else 'query', input_sha256=sha(source),
                   trace_sha256=case['source']['trace_sha256'], binary_sha256=sha(BINARY),
                   nodes=catalog, histories=histories, audits=audits)
    output.write_text(json.dumps(payload,separators=(',',':'))+'\n')
    return payload


def layout(data):
    nodes = data['nodes']
    by_task = defaultdict(list)
    for node in nodes:
        by_task[node['task']].append(node)
    # Select roots by repeated requests, independent of the winning policy.
    lookups = Counter(e['node'] for e in data['histories']['lru'] if e['action'] in ('hit','miss'))
    repeats = {t:sum(max(0,lookups[n['id']]-1) for n in items) for t,items in by_task.items()}
    tasks = sorted(by_task, key=lambda t:(-repeats[t],-len(by_task[t])))[:2]
    positions, roots = {}, {}
    for i,task in enumerate(tasks):
        subset = by_task[task]
        if len(by_task)>2 or len(nodes)>32:
            subset = subset[:12]
        children = defaultdict(list)
        for n in subset:
            children[n['parent']].append(n['id'])
        leaves = 0
        coords = {}
        def visit(node,depth):
            nonlocal leaves
            xs = [visit(child,depth+1) for child in children[node]]
            if xs:
                x = (min(xs)+max(xs))/2
            else:
                x = leaves
                leaves += 1
            coords[node] = (x,depth)
            return x
        visit(None,0)
        width = 645 / len(tasks)
        depth = max(d for _,d in coords.values())
        for node,(x,d) in coords.items():
            pos = (30 + i*width + (x+.5)*width/leaves, 112 + d*178/max(1,depth))
            if node is None:
                roots[task] = pos
            else:
                positions[node] = pos
    return positions, roots


def sample_ticks(data, visible):
    timeline = defaultdict(list)
    for events in data['histories'].values():
        for e in events:
            timeline[e['t']].append(e)
    times = sorted(timeline)
    active = [t for t in times if any(e['action'] != 'miss' for e in timeline[t])]
    stages = {'final':times[-1]}
    for t in active:
        batch = timeline[t]
        stores = {e['node'] for e in batch if e['action']=='store'} & visible
        rejects = {e['node'] for e in batch if e['action']=='reject'}
        victims = {v for e in batch for v in e.get('evicted',())} & visible
        if stores:
            stages.setdefault('first-store',t)
        if victims:
            stages.setdefault('first-eviction',t)
        if stores & rejects and victims:
            stages.setdefault('pressure',t)
        if any(e['action']=='hit' and e['node'] in visible for e in batch):
            stages.setdefault('first-visible-hit',t)
    cost_hit = next((e for e in data['histories']['cost_aware'] if e['action']=='hit' and e['node'] in visible),None)
    if cost_hit:
        stages['cost-aware-hit'] = cost_hit['t']
    stride = max(1,(len(active)+35)//36)
    return sorted({-1,*active[::stride],*stages.values()}), stages


class State:
    def __init__(self,events):
        self.events = events
        self.times = [e['t'] for e in events]
        self.index = self.size = self.evictions = 0
        self.values, self.nodes = set(), set()
        self.counts = Counter()

    def advance(self,tick):
        marks = defaultdict(set)
        end = bisect_right(self.times,tick)
        for e in self.events[self.index:end]:
            self.counts[e['action']] += 1
            if 'bytes' in e:
                self.size = e['bytes']
                self.evictions += len(e['evicted'])
                self.values.difference_update(e['evicted'])
                self.values.update(e['added'])
                self.nodes.difference_update(e['nodes_removed'])
                self.nodes.update(e['nodes_added'])
            if e['t'] == tick:
                marks[e['action']].add(e['node'])
                marks['evicted'].update(e.get('evicted',()))
        self.index = end
        return marks


def render(data, output, title):
    pos, roots = layout(data)
    with (output/'tool-keys.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('node','parent','scope','displayed','tool'))
        for n in data['nodes']:
            writer.writerow((n['id'],n['parent'],n['task'],n['id'] in pos,n['tool']))
    ticks, stages = sample_ticks(data,set(pos))
    states = {p:State(events) for p,events in data['histories'].items()}
    labels = {n['id']:n for n in data['nodes']}
    regular = font_manager.findfont('DejaVu Sans')
    bold = font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans',weight='bold'))
    fonts = {s:ImageFont.truetype(p,s) for s,p in [(12,bold),(15,regular),(17,regular),
             (18,bold),(20,regular),(25,bold),(38,bold)]}
    frames = []
    for tick in ticks:
        img = Image.new('RGB',(1460,946),'#f4f7f8')
        draw = ImageDraw.Draw(img)
        def txt(x,y,text,size,color=INK,anchor='la'):
            draw.text((x,y),text,font=fonts[size],fill=color,anchor=anchor)
        txt(36,18,'Which tool results stay in cache?',38)
        txt(38,78,title,20)
        clock = ('Before first request' if tick < 0 else
                 f'Replay +{tick/1e6:.3f} s' if data['clock']=='microseconds' else f"Query {tick} of {data['calls']}")
        txt(1420,27,clock,25,anchor='ra')
        txt(1420,77,f"{data['calls']} tool calls   /   {data['budget']:,} B per cache   /   snapshots off",17,MUTED,'ra')
        for i,policy in enumerate(ORDER):
            state = states[policy]
            marks = state.advance(tick)
            left, top = 33 + (i%2)*705, 123 + (i//2)*355
            draw.rounded_rectangle((left,top,left+687,top+338),radius=16,fill='white',outline=LIGHT,width=2)
            name,color = POLICIES[policy]
            draw.rounded_rectangle((left+18,top+17,left+24,top+42),radius=3,fill=color)
            txt(left+36,top+13,name,25,color)
            txt(left+669,top+17,f"{state.size:,} B   ·   {len(state.values)} values",18,anchor='ra')
            txt(left+23,top+52,f"Stored {state.counts['store']}     Rejected {state.counts['reject']}     Evicted {state.evictions}     Hits {state.counts['hit']}",17)
            for task,(x,y) in roots.items():
                short = task.rsplit(':',1)[0].removeprefix('bird:')
                txt(left+max(105,min(580,x)),top+78,short[:32],15,MUTED,'ma')
                draw.rectangle((left+x-4,top+y-4,left+x+4,top+y+4),fill=MUTED)
            for n,(x,y) in pos.items():
                node = labels[n]
                a,b = pos[node['parent']] if node['parent'] else roots[node['task']]
                draw.line((left+a,top+b,left+x,top+y),fill='#8da3b1' if n in state.nodes else LIGHT,width=2)
            for n,(x,y) in pos.items():
                x,y = left+x,top+y
                def circle(r,fill=None,outline=None,width=1):
                    draw.ellipse((x-r,y-r,x+r,y+r),fill=fill,outline=outline,width=width)
                kept = n in state.values
                circle(10,KEPT if kept else 'white',KEPT if n in state.nodes else LIGHT,2)
                txt(x,y,str(n),12,'white' if kept else MUTED,'mm')
                for kind,col,r in [('store',STORED,13),('hit',HIT,16),('evicted',EVICTED,13)]:
                    if n in marks[kind]:
                        circle(r,outline=col,width=3)
                if n in marks['reject']:
                    draw.line((x+8,y-14,x+16,y-6),fill=REJECTED,width=3)
                    draw.line((x+16,y-14,x+8,y-6),fill=REJECTED,width=3)
            changes = []
            for action,verb in [('store','Stored'),('reject','Rejected'),('evicted','Evicted'),('hit','Hit')]:
                if marks[action]:
                    numbers = ', '.join(str(n) for n in sorted(marks[action])[:6])
                    if len(marks[action]) > 6:
                        numbers += '…'
                    changes.append(f"{verb} {numbers}")
            if not changes and marks['miss']:
                changes.append('Missed ' + ', '.join(str(n) for n in sorted(marks['miss'])[:6]))
            if changes:
                txt(left+22,top+306,'   /   '.join(changes),15)
        legend = [('●  Cached value',KEPT),('○  Prefix only',KEPT),('○  Absent','#81929f'),
                  ('○  Stored',STORED),('×  Rejected',REJECTED),('○  Evicted',EVICTED),('○  Cache hit',HIT)]
        for x,(label,color) in zip((36,245,440,620,790,997,1190),legend):
            txt(x,843,label,18,color)
        txt(36,884,f"Numbers identify the same tool-call prefixes in all panels. Showing {len(pos)} of {len(labels)} keys. Counters cover the whole workload.",17)
        txt(36,914,'Rings mark decisions at the displayed instant. Frames sample cache activity. Playback speed is illustrative.',15,MUTED)
        for name,t in stages.items():
            if tick == t:
                img.save(output/(name+'.png'))
        frames.append(img.quantize(colors=192))
    frames[0].save(output/'cache-graph.gif',save_all=True,append_images=frames[1:],loop=0,
                   duration=[1800 if t in stages.values() else 550 for t in ticks],disposal=2)
    for p,state in states.items():
        audit = data['audits'][p]
        assert state.evictions == audit['values_evicted'] and state.counts['store'] == audit['insertions']
    return len(ticks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--evaluation',type=Path)
    source.add_argument('--history',type=Path,help='Render a saved capture without running the server')
    parser.add_argument('--case',default='terminal',choices=['terminal','sql-mixed-pressure'])
    parser.add_argument('--title',help='Workload label displayed in the graphic')
    parser.add_argument('--output-dir',type=Path,required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    data = read(args.history) if args.history else capture(args.evaluation,args.case,args.output_dir/'history.json')
    title = args.title or f"{data['case']}  /  {data['run']}"
    print(f"{render(data,args.output_dir,title)} frames in {args.output_dir}")

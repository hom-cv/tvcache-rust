"""Export poster figures from saved policy comparisons; no simulation is rerun."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from plot import POLICIES,INK,MUTED,GRID,plt

ORDER=('lru','lfu','ttl_and_watermark','cost_aware')
MARKERS={'lru':'o','lfu':'s','ttl_and_watermark':'^','cost_aware':'D'}
LABELS={p:POLICIES[p][0] for p in ORDER}


def layout(title,detail,columns=2,rows=1,note=''):
    fig,axes=plt.subplots(rows,columns,figsize=(7.1*columns,5.8*rows),squeeze=False)
    fig.patch.set_facecolor('white')
    fig.subplots_adjust(left=.08,right=.97,top=.68 if rows==1 else .75,bottom=.23 if rows==1 else .14,wspace=.28,hspace=.65)
    fig.text(.08,.95,title,fontsize=23,weight='bold',color=INK)
    fig.text(.08,.91,detail,fontsize=11,color=MUTED)
    if note:fig.text(.08,.035,note,fontsize=9.5,color=MUTED)
    for ax in axes.flat:
        ax.set_facecolor('white');ax.grid(axis='y',color=GRID);ax.set_axisbelow(True)
        for spine in ax.spines.values():spine.set_visible(False)
        ax.tick_params(length=0,pad=7)
    return fig,list(axes.flat)


def export(fig,folder,name):
    folder.mkdir(parents=True,exist_ok=True)
    for extension in ('png','pdf','svg'):
        fig.savefig(folder/f'{name}.{extension}',dpi=300,facecolor='white')
    plt.close(fig)


def lines(ax,case,field,scale=1.,ylabel='',misses=False):
    grid=sorted({r['budget_bytes'] for r in case['rows'] if r['budget_bytes']<2**30})
    values=[]
    for policy in ORDER:
        rows={r['budget_bytes']:r for r in case['rows'] if r['policy']==policy}
        y=[rows[b][field]/scale for b in grid];values.extend(y)
        ax.plot([b/1024 for b in grid],y,marker=MARKERS[policy],color=POLICIES[policy][1],
            linewidth=2.7 if policy=='cost_aware' else 1.8,markersize=6,markerfacecolor='white',
            label=LABELS[policy],zorder=5 if policy=='cost_aware' else 3)
    ax.set_xlim(0,max(grid)/1024*1.03)
    ax.set_xlabel('Accounted result-cache budget (KiB)',fontsize=12)
    ax.set_ylabel(ylabel,fontsize=12)
    if misses:
        pad=max(1,(max(values)-min(values))*.1);ax.set_ylim(min(values)-pad,max(values)+pad)
    else:ax.set_ylim(0,max(1,max(values))*1.15)
    ax.axvline(case['footprint']/1024,color=MUTED,linestyle=':',linewidth=1)
    ax.set_title(case['title'],loc='left',fontsize=16,weight='bold',pad=27)
    ax.text(0,1.025,f"Full cache: {case['footprint']/1024:.1f} KiB; {case['source']['tool_calls']:,} calls",
            transform=ax.transAxes,fontsize=9.5,color=MUTED)
    return ax.get_legend_handles_labels()


def key_row(case,policy,fraction=.25):
    budget=round(case['footprint']*fraction)
    return next(r for r in case['rows'] if r['policy']==policy and r['budget_bytes']==budget)


def render(source,output):
    d=json.loads(source.read_text());cases={c['name']:c for c in d['cases']}
    terminal=cases['terminal'];sql=cases['sql-mixed-pressure']
    terminal['title']='Terminal-Bench'
    sql['title']='Repeated SQL (mixed pressure)'
    detail='Unchanged policies on the same saved requests; snapshots off; cache sizes chosen from each workload’s footprint'
    fig,axes=layout('Cache policy performance under limited cache space',detail,
        note='CPU replay estimates, not measured training speedups. SQL sizes use row-count payload proxies. The terminal work figure includes state reconstruction.')
    handles=lines(axes[0],terminal,'hits',ylabel=f"Tool-cache hits (out of {terminal['source']['tool_calls']:,})")
    lines(axes[1],sql,'observed_tool_time_saved_us',1e6,'Modeled SQL execution avoided (seconds)')
    fig.legend(*handles,loc='upper center',bbox_to_anchor=(.53,.86),ncol=4,frameon=False,fontsize=11)
    export(fig,output,'poster-main')
    for field,title,ylabel in (('hits','Cache hits under cache pressure','Tool-cache hits'),
                               ('misses','Cache misses under cache pressure','Tool-cache misses (zoomed axis)')):
        terminal['title']='Terminal-Bench';sql['title']='Repeated SQL (mixed pressure)'
        fig,axes=layout(title,detail,note=('Miss axes are zoomed. ' if field=='misses' else '')+
            'All passed/failed terminal rollouts included. SQL uses serial query order; terminal replay preserves concurrent availability.')
        handles=lines(axes[0],terminal,field,ylabel=ylabel,misses=field=='misses')
        lines(axes[1],sql,field,ylabel=ylabel,misses=field=='misses')
        fig.legend(*handles,loc='upper center',bbox_to_anchor=(.53,.86),ncol=4,frameon=False,fontsize=11)
        export(fig,output/'cache',field+'-vs-budget')
    fig,axes=layout('At one quarter of each workload’s full-cache footprint',
        'Same four policies; this budget was selected before the new sweep',
        note='Counts are absolute. Full sweep is in the companion figures. SQL results are payload proxies; this is not a wall-time speedup.')
    for ax,case in zip(axes,(terminal,sql)):
        y=[key_row(case,p)['hits'] for p in ORDER]
        ax.bar(range(4),y,color=[POLICIES[p][1] for p in ORDER],width=.65)
        for x,value in enumerate(y):ax.text(x,value+max(1,max(y))*.035,str(value),ha='center',fontsize=14,weight='bold')
        ax.set_xticks(range(4),[LABELS[p].replace('/','/\n').replace('-','-\n') for p in ORDER],fontsize=11)
        ax.set_ylim(0,max(1,max(y))*1.3);ax.set_ylabel('Tool-cache hits')
        ax.set_title(f"{case['title']} · {round(case['footprint']*.25)/1024:.2f} KiB",fontsize=15,loc='left',pad=20)
    export(fig,output/'cache','quarter-budget-hits')
    sql_cases=[cases['sql-'+name] for name in ('full-dev','mixed-pressure','table-scans','page-sweep')]
    for field,label,scale,ylabel in [('hits','hits',1,'Query-cache hits'),
        ('observed_tool_time_saved_us','time',1e6,'Modeled SQL execution avoided (seconds)')]:
        fig,axes=layout('All four saved SQL workloads',
            'Full dev is a single benchmark pass; the other three are generated SQL workloads executed twice',rows=2,
            note='Each panel has its own axis scale. Row-count payload proxies; query-level cache, not SQLite page-cache evaluation.')
        for ax,case in zip(axes,sql_cases):
            case['title']={'sql-full-dev':'BIRD full dev (control)','sql-mixed-pressure':'Repeated mixed SQL',
                          'sql-table-scans':'Repeated table scans','sql-page-sweep':'Repeated page sweep'}[case['name']]
            handles=lines(ax,case,field,scale,ylabel)
        fig.legend(*handles,loc='upper center',bbox_to_anchor=(.53,.86),ncol=4,frameon=False,fontsize=11)
        export(fig,output/('cache' if label=='hits' else 'time'),'sql-all-'+label)
    fig,axes=layout('Cache budget is enforced for every policy',
        'Retained keys, values and graph metadata; snapshots off',
        note='Accounted cache space is not process RAM. SQL values are row-count proxies. Recent-request history and allocator overhead are outside this budget.')
    for ax,case in zip(axes,(terminal,sql)):
        handles=lines(ax,case,'peak_cache_bytes',1024,'Peak accounted cache space (KiB)')
        lim=ax.get_xlim()[1];ax.plot([0,lim],[0,lim],'--',color=MUTED,linewidth=1,label='Configured limit')
        ax.set_ylim(0,lim*1.05)
    fig.legend(*handles,loc='upper center',bbox_to_anchor=(.53,.86),ncol=4,frameon=False,fontsize=11)
    export(fig,output/'memory','accounted-cache-space')
    targets=[]
    fig,axes=layout('Cache budget needed for 90% of unbounded benefit',
        'Smallest tested budget meeting the target at that budget and every larger tested budget',
        note='Terminal target: result hits. SQL target: recorded query duration avoided. These are accounted proxy/cache budgets, not measured RAM.')
    for ax,case,field in zip(axes,(terminal,sql),('hits','observed_tool_time_saved_us')):
        ref=key_row(case,'cost_aware',1)[field]
        grid=sorted({r['budget_bytes'] for r in case['rows']})
        if ref == 0:
            ax.set_title(case['title'],loc='left',fontsize=16,pad=20)
            ax.set_axis_off()
            ax.text(.5,.5,'No benefit at full capacity\nA 90% target is undefined.',
                    transform=ax.transAxes,ha='center',va='center')
            for policy in ORDER:
                targets.append(dict(workload=case['name'],policy=policy,metric=field,
                    unbounded_reference=0,target_fraction=.9,smallest_tested_budget_bytes=None))
            continue
        results=[]
        for policy in ORDER:
            rows={r['budget_bytes']:r for r in case['rows'] if r['policy']==policy}
            b=next(b for i,b in enumerate(grid) if all(rows[n][field]>=.9*ref for n in grid[i:]))
            results.append(b/1024);targets.append(dict(workload=case['name'],policy=policy,
                metric=field,unbounded_reference=ref,target_fraction=.9,smallest_tested_budget_bytes=b))
        ax.bar(range(4),results,color=[POLICIES[p][1] for p in ORDER],width=.65)
        for x,value in enumerate(results):ax.text(x,value+max(results)*.025,f'{value:.1f}',ha='center',fontsize=12)
        ax.set_xticks(range(4),[LABELS[p].replace('/','/\n').replace('-','-\n') for p in ORDER],fontsize=11)
        ax.set_ylim(0,max(results)*1.3);ax.set_ylabel('Smallest tested cache budget (KiB)')
        ax.set_title(case['title'],loc='left',fontsize=16,pad=20)
    export(fig,output/'memory','budget-for-90-percent')
    fig,axes=layout('Gross terminal hits do not equal net time savings',
        'The source marks shell commands as state-changing; the independent verifier needs their resulting files',
        note='Rebuilding state repays skipped commands. These are summed modeled tool durations, not measured elapsed times.')
    handles=lines(axes[0],terminal,'observed_tool_time_saved_us',1e6,'Gross duration represented by hits (seconds)')
    lines(axes[1],terminal,'net_tool_time_saved_us',1e6,'Net tool work avoided (seconds)')
    fig.legend(*handles,loc='upper center',bbox_to_anchor=(.53,.86),ncol=4,frameon=False,fontsize=11)
    export(fig,output/'time','terminal-gross-and-net')
    fig,axes=layout('Smaller budgets cause real eviction',
        'Live TCP server audit at 25% of each workload’s unbounded cache footprint',
        note='Server follows the saved simulator event order. This validates policy outcomes and capacity, not actual tool execution speed.')
    for ax,case in zip(axes,(terminal,sql)):
        rows={r['policy']:r for r in d['audits'] if r['case']==case['name'] and r['budget_bytes']==round(case['footprint']*.25)}
        y=[rows[p]['values_evicted'] for p in ORDER]
        ax.bar(range(4),y,color=[POLICIES[p][1] for p in ORDER],width=.65)
        for x,value in enumerate(y):ax.text(x,value+max(y)*.025,str(value),ha='center',fontsize=12)
        ax.set_xticks(range(4),[LABELS[p].replace('/','/\n').replace('-','-\n') for p in ORDER],fontsize=11)
        ax.set_ylim(0,max(1,max(y))*1.3);ax.set_ylabel('Cached values evicted');ax.set_title(case['title'],fontsize=16,loc='left',pad=20)
    export(fig,output/'memory','evicted-values')
    fig,axes=layout('Large cache budgets hide policy differences',
        'Separate control at 1 GiB and 2 GiB; both exceed the full accounted result cache',
        note='At these budgets every policy fits the result cache. No snapshots are retained; these are hit counts, not runtime gains.')
    for ax,case in zip(axes,(terminal,sql)):
        for offset,budget,hatch,label in ((-.17,2**30,'','1 GiB'),(.17,2**31,'//','2 GiB')):
            y=[next(r['hits'] for r in case['rows'] if r['policy']==p and r['budget_bytes']==budget) for p in ORDER]
            ax.bar(np.arange(4)+offset,y,.32,color=[POLICIES[p][1] for p in ORDER],hatch=hatch,label=label)
        ax.set_xticks(range(4),[LABELS[p].replace('/','/\n').replace('-','-\n') for p in ORDER],fontsize=11)
        ax.set_ylim(0,max(1,max(y))*1.3);ax.set_ylabel('Tool-cache hits');ax.legend(frameon=False)
        ax.set_title(case['title'],loc='left',fontsize=16,pad=20)
    export(fig,output/'cache','large-budget-controls')
    sensitivity=source.parent/'history-sensitivity.json'
    if sensitivity.exists():
        data=json.loads(sensitivity.read_text())
        fig,axes=layout('How reuse history affects cost-aware caching',
            'Exploratory configuration sensitivity; main comparison keeps the original 4,096-request window',
            note='All curves use cost-aware. This is parameter sensitivity, not a separately validated new policy or learned predictor.')
        for ax,name,field,scale,title in zip(axes,('terminal','sql-mixed-pressure'),
            ('hits','observed_tool_time_saved_us'),(1,1e6),('Terminal-Bench','Repeated mixed SQL')):
            for fraction,color,marker in ((.0625,'#3562A6','o'),(.25,'#79519A','s'),(1.,'#B84D25','D')):
                points=sorted((r for r in data['rows'] if r['workload']==name and r['fraction']==fraction),key=lambda r:r['window'])
                ax.plot([r['window'] for r in points],[r[field]/scale for r in points],color=color,marker=marker,
                    label=f'{fraction*100:g}% of full cache',linewidth=2)
            ax.set_xscale('log',base=2);ax.set_xticks([64,256,1024,4096],['64','256','1024','4096'])
            ax.set_ylim(bottom=0);ax.set_xlabel('Recent-request window');ax.set_title(title,loc='left',fontsize=16,pad=20)
            ax.set_ylabel('Cache hits' if scale==1 else 'Modeled SQL execution avoided (seconds)')
            handles=ax.get_legend_handles_labels()
        fig.legend(*handles,loc='upper center',bbox_to_anchor=(.53,.86),ncol=3,frameon=False,fontsize=11)
        export(fig,output/'sensitivity','reuse-history-window')
    (output/'targets.json').write_text(json.dumps(targets,indent=2)+'\n')
    return targets

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--evaluation',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();render(a.evaluation,a.output_dir)

"""Compare cold runs, optional replay, and agreement with supplied reference labels."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from core import atomic_write_json
from task_metrics import EVALUATION_POLICY_VERSION, validate_evaluation_snapshot, validate_terminal_review


def read_batch(root):
    summary=json.loads((root/'batch_summary.json').read_text())
    outputs={}
    for result in summary['results']:
        if result['status']=='completed':
            output=json.loads(Path(result['snapshot']).read_text())
            if output.get('evaluation_policy_version') == EVALUATION_POLICY_VERSION:
                validate_evaluation_snapshot(output)
            elif ((output.get('evaluation_policy_version'), output.get('schema_version')) in {
                    ('semantic-task-mapping.v2', 'video-trace-evaluation.v3'),
                    ('semantic-task-mapping.v3', 'video-trace-evaluation.v4')}):
                # Reporting only: preserve archived results under their original policy.
                final = output.get('reviewer', {}).get('final_review', {})
                review = final.get('success') or {}
                validate_terminal_review(review)
                if (final.get('status') != 'completed' or review.get('status') != 'completed'
                        or final.get('order') != ['unmatched', 'loops', 'success']):
                    raise ValueError('Archived final review is incomplete')
                if output['metrics']['terminal_success'] is not review['terminal_success']:
                    raise ValueError('Archived endpoint metric disagrees with its review')
                for m in output['agent_triples']:
                    if m.get('behavior') not in {'on_path', 'stagnation', 'deviation', 'recovery', 'neutral'}:
                        raise ValueError('Archived scored snapshot has unresolved behavior')
                    if m.get('match_status') in {'unmatched', 'uncertain'}:
                        r = m.get('unmatched_review') or {}
                        if r.get('behavior') != m['behavior'] or not r.get('evidence'):
                            raise ValueError('Archived unmatched review is incomplete')
            else:
                raise ValueError('Unsupported snapshot policy for reporting')
            output['_scored']=True
            outputs[result['sample_id']]=output
        else:
            # Include available labels from failed evaluations in the comparison.
            failed=json.loads((root/'samples'/result['sample_id']/'failed.json').read_text())
            if failed.get('partial_mappings'):
                outputs[result['sample_id']]={'agent_triples':failed['partial_mappings'],
                    'reviewer':{'final_review':failed.get('final_review') or {}},
                    '_scored':False,'_failure':failed.get('error')}
    return summary,outputs


def write_csv(path, rows):
    if not rows:return
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def agreement(rows):
    covered=[r for r in rows if r['prediction'] is not None]
    strict=[r for r in covered if r['strict']]
    counted=[r for r in strict if r['action'] not in {'WAIT','COMPLETE'}]
    return {'reference_steps':len(rows),'covered_steps':len(covered),'missing_steps':len(rows)-len(covered),
        'strict_covered_steps':len(strict),'strict_matches':sum(r['exact_match'] for r in strict),
        'strict_agreement':sum(r['exact_match'] for r in strict)/len(strict) if strict else None,
        'strict_counted_steps':len(counted),'strict_counted_matches':sum(r['exact_match'] for r in counted),
        'strict_counted_agreement':sum(r['exact_match'] for r in counted)/len(counted) if counted else None,
        'ambiguous_covered_steps':sum(not r['strict'] for r in covered),
        'acceptable_matches_all':sum(r['acceptable_match'] for r in covered),
        'acceptable_agreement_all':sum(r['acceptable_match'] for r in covered)/len(covered) if covered else None}


def analyze(serial_root, parallel_root, audit_path, output, replay_root=None):
    output.mkdir(parents=True,exist_ok=True)
    serial,s=read_batch(serial_root);parallel,p=read_batch(parallel_root)
    if serial['cache_reads_enabled'] or parallel['cache_reads_enabled'] or serial['cached_requests'] or parallel['cached_requests']:
        raise ValueError('Cold timing comparison requires caches disabled and zero cache hits')
    if serial['source_code_sha256']!=parallel['source_code_sha256']:
        raise ValueError('Serial and parallel evaluator source must be identical')
    manifest_s=json.loads((serial_root/'manifest.json').read_text())['samples']
    manifest_p=json.loads((parallel_root/'manifest.json').read_text())['samples']
    if manifest_s!=manifest_p:
        raise ValueError('Timing comparison requires the same ordered input trajectories')
    frozen_hash_path=audit_path.with_suffix('.sha256')
    if frozen_hash_path.exists() and frozen_hash_path.read_text().strip()!=hashlib.sha256(audit_path.read_bytes()).hexdigest():
        raise ValueError('Frozen audit reference changed')
    audit=json.loads(audit_path.read_text())
    case_count=len(manifest_s)
    step_count=sum(m.get('step_count',0) for m in manifest_s)
    strict_count=sum(r['strict'] for r in audit['step_level_judgments'])
    ambiguous_count=len(audit['step_level_judgments'])-strict_count
    step_rows=[];summary_agreement={};terminal_rows=[]
    for label,outputs in [('serial',s),('parallel',p)]:
        lookup={(case,m['step']):m for case,d in outputs.items() for m in d['agent_triples']}
        rows=[]
        for ref in audit['step_level_judgments']:
            item=lookup.get((ref['sample_id'],ref['step']))
            prediction=item['behavior'] if item else None
            row={'run':label,'sample_id':ref['sample_id'],'step':ref['step'],'action':ref['action'],
                'expected_behavior':ref['expected_behavior'],'strict':ref['strict'],
                'acceptable_behaviors':'|'.join(ref['acceptable_behaviors']), 'prediction':prediction,
                'match_status':item['match_status'] if item else None,
                'trajectory_scored':outputs.get(ref['sample_id'],{}).get('_scored',False),
                'exact_match':prediction==ref['expected_behavior'],
                'acceptable_match':prediction in ref['acceptable_behaviors'],
                'visual_truth':ref['visual_truth'],'ambiguity':ref['ambiguity'],
                'model_evidence':item.get('evidence','') if item else '',
                'review_evidence':(item.get('unmatched_review') or {}).get('evidence','') if item else '',
                'audit_evidence':ref['evidence'][0]}
            rows.append(row);step_rows.append(row)
        summary_agreement[label]=agreement(rows)
        for ref in audit['terminal_judgments']:
            case=outputs.get(ref['sample_id'])
            prediction=(case.get('reviewer',{}).get('final_review',{}).get('success') or {}).get('terminal_success') if case else None
            terminal_rows.append({'run':label,'sample_id':ref['sample_id'],
                'expected_terminal_success':ref['expected_terminal_success'],'prediction':prediction,
                'match':prediction==ref['expected_terminal_success'], 'qualification':ref['qualification']})
    cold_consistency=[]
    for case in [m['sample_id'] for m in manifest_s]:
        a={m['step']:m for m in s.get(case,{}).get('agent_triples',[])}
        b={m['step']:m for m in p.get(case,{}).get('agent_triples',[])}
        for step in sorted(set(a)|set(b)):
            cold_consistency.append({'sample_id':case,'step':step,
                'serial_behavior':a.get(step,{}).get('behavior'),'parallel_behavior':b.get(step,{}).get('behavior'),
                'behavior_match':step in a and step in b and a[step]['behavior']==b[step]['behavior'],
                'match_status_match':step in a and step in b and a[step]['match_status']==b[step]['match_status'],
                'transition_match':step in a and step in b and a[step].get('matched_transition_index')==b[step].get('matched_transition_index')})
    timing_rows=[]
    for m in manifest_s:
        case=m['sample_id']
        sr=next(r for r in serial['results'] if r['sample_id']==case)
        pr=next(r for r in parallel['results'] if r['sample_id']==case)
        timing_rows.append({'sample_id':case,'recorded_steps':m['step_count'],
            'serial_status':sr['status'],'parallel_status':pr['status'],
            'serial_processing_seconds':sr['timing']['processing_seconds'],
            'parallel_processing_seconds':pr['timing']['processing_seconds'],
            'serial_queue_seconds':sr['timing']['queue_wait_seconds'],
            'parallel_queue_seconds':pr['timing']['queue_wait_seconds'],
            'serial_end_to_end_seconds':sr['timing']['end_to_end_seconds'],
            'parallel_end_to_end_seconds':pr['timing']['end_to_end_seconds'],
            'serial_live_requests':sr['live_requests'],'parallel_live_requests':pr['live_requests']})
    replay_info=None
    if replay_root:
        replay,r=read_batch(replay_root)
        if replay['live_requests']:
            raise ValueError('Deterministic replay must not make live requests')
        replay_rows=[]
        fields=('from','action','to','from_match','to_match','match_status','behavior','transition_effect',
                'matched_transition_index','attempted_transition_index','risk_violation','on_task')
        for case,d in p.items():
            original={m['step']:m for m in d['agent_triples']}
            reproduced={m['step']:m for m in r.get(case,{}).get('agent_triples',[])}
            for step,m in original.items():
                mismatch=[f for f in fields if m.get(f)!=reproduced.get(step,{}).get(f)]
                replay_rows.append({'sample_id':case,'step':step,'match':not mismatch,'mismatched_fields':'|'.join(mismatch)})
        replay_info={'workers':replay['workers'],'live_requests':replay['live_requests'],
            'cached_requests':replay['cached_requests'],'steps':len(replay_rows),
            'identical_steps':sum(r['match'] for r in replay_rows),
            'identical_metrics':all(d.get('metrics')==r.get(case,{}).get('metrics') and d['_scored']==r.get(case,{}).get('_scored') for case,d in p.items()),
            'end_to_end_seconds':replay['end_to_end_seconds']}
        write_csv(output/'replay_consistency.csv',replay_rows)
    info={'serial':{k:serial[k] for k in ('workers','completed','failed','end_to_end_seconds','live_requests','cached_requests','peak_active_trajectories','peak_active_requests')},
          'parallel':{k:parallel[k] for k in ('workers','completed','failed','end_to_end_seconds','live_requests','cached_requests','peak_active_trajectories','peak_active_requests')},
          'speedup':serial['end_to_end_seconds']/parallel['end_to_end_seconds'],
          'wall_time_reduction':1-parallel['end_to_end_seconds']/serial['end_to_end_seconds'],
          'audit_sha256':hashlib.sha256(audit_path.read_bytes()).hexdigest(),'audit_agreement':summary_agreement,
          'terminal_agreement':{run:{'covered':sum(r['prediction'] is not None for r in terminal_rows if r['run']==run),
                                    'matches':sum(r['match'] for r in terminal_rows if r['run']==run)} for run in ('serial','parallel')},
          'evaluated_steps':{'serial':sum(len(d['agent_triples']) for d in s.values()),
                             'parallel':sum(len(d['agent_triples']) for d in p.values()),
                             'expected':sum(m['step_count'] for m in manifest_s)},
          'all_final_reviews_completed':{'serial':all(d['reviewer']['final_review'].get('status')=='completed' for d in s.values()) and len(s)==len(manifest_s),
                                        'parallel':all(d['reviewer']['final_review'].get('status')=='completed' for d in p.values()) and len(p)==len(manifest_p)},
          'cold_step_consistency':{'steps':len(cold_consistency),'behavior_matches':sum(r['behavior_match'] for r in cold_consistency),
                                  'match_status_matches':sum(r['match_status_match'] for r in cold_consistency),
                                  'transition_matches':sum(r['transition_match'] for r in cold_consistency)},
          'replay':replay_info,
          'limits':['One cold run per concurrency level; provider latency and model output variability are included.',
                    f'Agreement is measured against the supplied reference for these {case_count} trajectories.',
                    f'{ambiguous_count} ambiguous steps are excluded from strict agreement; all {len(audit["step_level_judgments"])} remain in the evidence table.',
                    'Final visible endpoint agreement does not establish that every intermediate task parameter was correct.']}
    atomic_write_json(output/'comparison.json',info)
    write_csv(output/'step_audit_comparison.csv',step_rows)
    write_csv(output/'terminal_comparison.csv',terminal_rows)
    write_csv(output/'cold_step_consistency.csv',cold_consistency)
    write_csv(output/'trajectory_timings.csv',timing_rows)
    report=['# 多轨迹并发实测','',
        f"同一批 {case_count} 条完整轨迹、{step_count} 个录制步骤，分别以 1 路和 4 路运行；两组禁用响应缓存。",
        '', '| 执行方式 | 成功计分 | 端到端耗时（秒） | 实际模型请求 | 缓存命中 | 峰值轨迹 / 请求 |',
        '|---|---:|---:|---:|---:|---:|']
    for run,key in [('单路','serial'),('4 路','parallel')]:
        d=info[key];report.append(f"| {run} | {d['completed']}/{case_count} | {d['end_to_end_seconds']:.2f} | {d['live_requests']} | {d['cached_requests']} | {d['peak_active_trajectories']} / {d['peak_active_requests']} |")
    report += ['',f"本次测得加速 **{info['speedup']:.2f} 倍**，批次等待时间减少 **{info['wall_time_reduction']:.1%}**。端到端计时覆盖 CLI 输入读取、排队、视频与图读取、映射、UTG 查找、最终审核、计分及结果落盘；包括重试和请求限额等待。不能计分的轨迹也完整保留；耗时包含这些尝试，不因其失败而剔除。",'',
        '## 与参照标签的一致性','',
        f'输入参照共 {len(audit["step_level_judgments"])} 步。严格一致率使用标为严格参照的 {strict_count} 步中有预测的步骤；其余 {ambiguous_count} 步仍列在逐步对照表中。','',
        '| 执行方式 | 标签覆盖 | 严格一致 | 严格一致率 | 计分动作一致 | 终点状态一致 |','|---|---:|---:|---:|---:|---:|']
    for run,key in [('单路','serial'),('4 路','parallel')]:
        a=summary_agreement[key];t=info['terminal_agreement'][key]
        report.append(f"| {run} | {a['covered_steps']}/{a['reference_steps']} | {a['strict_matches']}/{a['strict_covered_steps']} | {a['strict_agreement']:.1%} | {a['strict_counted_matches']}/{a['strict_counted_steps']} | {t['matches']}/{t['covered']} |")
    report += ['', '严格标签不一致的步骤：','', '| 执行方式 | 轨迹 / 步骤 | 审核标签 | 模型标签 | 画面事实 |','|---|---|---|---|---|']
    for r in step_rows:
        if r['strict'] and not r['exact_match']:
            report.append(f"| {r['run']} | {r['sample_id']} / {r['step']} | {r['expected_behavior']} | {r['prediction']} | {r['visual_truth']} |")
    c=info['cold_step_consistency'];report+=['','## 并发本身是否改变处理结果','',
        f"两组重新请求实际模型后的行为标签一致为 {c['behavior_matches']}/{c['steps']}。这种差异包含模型重复调用的波动，不能单凭它归因于并发。"]
    if replay_info:
        report += [f"使用 4 路运行的同一组原始响应缓存，以 1 路、禁止网络重放：{replay_info['identical_steps']}/{replay_info['steps']} 步的语义映射、匹配范围、行为、转移覆盖完全一致；指标一致：{replay_info['identical_metrics']}。重放耗时 {replay_info['end_to_end_seconds']:.2f} 秒仅用于验证实现，不作为模型推理加速数据。"]
    report += ['', '## 无法计分的轨迹', '']
    for run,summary in [('单路',serial),('4 路',parallel)]:
        for r in summary['results']:
            if r['status']!='completed':
                report.append(f"- {run} / {r['sample_id']}：{r.get('error','未完成')}。其已完成审核的标签仍在一致性表中，不能计分不等于丢弃该轨迹。")
    report += ['', '## 输出文件','',
        '逐轨迹耗时见 trajectory_timings.csv；逐步证据和一致性见 step_audit_comparison.csv；原始请求、错误和各阶段耗时保存在各运行目录。']
    (output/'REPORT.md').write_text('\n'.join(report)+'\n')
    return info


def main():
    p=argparse.ArgumentParser();p.add_argument('--serial',type=Path,required=True);p.add_argument('--parallel',type=Path,required=True)
    p.add_argument('--audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--replay',type=Path)
    a=p.parse_args();r=analyze(a.serial,a.parallel,a.audit,a.output,a.replay);print(json.dumps(r,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

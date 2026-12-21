"""Assemble the published evaluator templates; no model request is sent."""
from __future__ import annotations
import argparse
import base64
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parent
FILES={'step_mapping':'step_mapping.txt','semantic_lookup':'semantic_node_lookup.txt',
       'unmatched_review':'unmatched_review.txt','loop_review':'loop_review.txt',
       'terminal_review':'terminal_review.txt'}
ATTACHMENT='[VIDEO_URL attachment: data:video/mp4;base64,{MP4_BASE64}; fps=2.0]'


def prefix(stage):
    requested=json.loads((ROOT/'prefix_modules.json').read_text()).get(stage,[])
    blocks={};current=None;lines=[]
    for line in (ROOT/'shared_policy.txt').read_text().splitlines():
        if line.startswith(('## ','### ')):
            if current:blocks[current]='\n'.join(lines).strip()
            current=line.lstrip('#').strip();lines=[line]
        elif current:lines.append(line)
    if current:blocks[current]='\n'.join(lines).strip()
    return '\n\n'.join(blocks[k] for k in requested)


def assemble(stage,values,video=None,model='doubao-seed-2-0-lite-260428'):
    text=(ROOT/FILES[stage]).read_text().removesuffix('\n')
    text=text.replace('{SHARED_POLICY_PREFIX}',prefix(stage))
    def substitute(match):
        key=match.group(1)
        if key not in values:raise ValueError('Missing runtime input: '+key)
        value=values[key]
        return json.dumps(value,ensure_ascii=False) if key.endswith('_JSON') and not isinstance(value,str) else str(value)
    content=[]
    if ATTACHMENT in text:
        if not video:raise ValueError('This stage requires a step MP4')
        before,after=text.split(ATTACHMENT)
        before=before.removesuffix('\n\n');after=after.removeprefix('\n\n')
        content=[{'type':'text','text':re.sub(r'\{([A-Z_]+)\}',substitute,before)},
                 {'type':'video_url','video_url':{'url':'data:video/mp4;base64,'+base64.b64encode(Path(video).read_bytes()).decode(),'fps':2.0}},
                 {'type':'text','text':re.sub(r'\{([A-Z_]+)\}',substitute,after)}]
    else:content=[{'type':'text','text':re.sub(r'\{([A-Z_]+)\}',substitute,text)}]
    cap={'step_mapping':1800,'semantic_lookup':1200,'loop_review':1800,'terminal_review':1200}.get(stage)
    if stage=='unmatched_review':
        indices=values['UNMATCHED_STEP_INDICES_JSON']
        if isinstance(indices,str):indices=json.loads(indices)
        candidates=values['REENTRY_CANDIDATES_JSON']
        if isinstance(candidates,str):candidates=json.loads(candidates)
        cap=min(8000,800+350*len(indices)+650*len(candidates))
    return {'model':model,'messages':[{'role':'user','content':content}],
            'temperature':0,'max_tokens':cap,'response_format':{'type':'json_object'}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=FILES,required=True)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--video',type=Path)
    parser.add_argument('--model',default='doubao-seed-2-0-lite-260428')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    payload=assemble(args.stage,json.loads(args.inputs.read_text()),args.video,args.model)
    args.output.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()

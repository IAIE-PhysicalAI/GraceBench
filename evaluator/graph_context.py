"""Semantic task-subgraph nodes and app UTG connections; no model-facing IDs."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any


def semantic_node(node: dict[str, Any]) -> dict[str, Any]:
    result = {key: copy.deepcopy(node[key]) for key in
              ('name', 'app', 'description', 'context', 'observed_texts') if node.get(key)}
    if not result.get('name'):
        raise ValueError('A semantic state requires a nonempty name')
    if 'description' not in result and node.get('notes'):
        result['description'] = str(node['notes'])
    return result


def _key(node: dict[str, Any]) -> str:
    return json.dumps(semantic_node(node), ensure_ascii=False, sort_keys=True)


def unique_nodes(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return list({_key(n): semantic_node(n) for n in nodes}.values())


def resolve_node(value: Any, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Resolve a semantic definition; same-name variants need enough context."""
    if isinstance(value, str):
        value = {'name': value}
    if not isinstance(value, dict) or not value.get('name'):
        raise ValueError('Matched node must contain its semantic name')
    if any(key not in {'name', 'app', 'description', 'context', 'observed_texts'} for key in value):
        raise ValueError('Return semantic node fields, not node IDs')
    matches = unique_nodes([n for n in candidates if all(n.get(k) == v for k, v in value.items())])
    if len(matches) != 1:
        raise ValueError(f'Semantic node {value!r} matches {len(matches)} candidates; supply its context')
    return copy.deepcopy(matches[0])


def _records(graph: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], list[tuple[str, str, str]]]:
    """Source-file IDs are used only while reading graph connections."""
    records: dict[str, dict[str, Any]] = {}
    links: list[tuple[str, str, str]] = []
    flat = graph.get('page_nodes', graph.get('nodes'))
    if isinstance(flat, list):
        for index, raw in enumerate(flat):
            node = copy.deepcopy(raw)
            node['role'] = 'state' if 'page_nodes' in graph else node.get('role', node.get('type', 'state'))
            ref = str(node.get('id') or f'position:{index}')
            if ref in records:
                raise ValueError('Duplicate source graph reference')
            records[ref] = node
        def references(value: Any) -> list[str]:
            if isinstance(value, (str, int)) and str(value) in records:
                return [str(value)]
            if isinstance(value, dict) and str(value.get('id')) in records:
                return [str(value['id'])]
            # New semantic graphs can connect names/definitions directly without any IDs.
            candidates = [semantic_node(n) for n in records.values() if n.get('name')]
            try:
                selected = resolve_node(value, candidates)
            except ValueError as error:
                if '0 candidates' in str(error):
                    return []  # Some legacy graphs have external entry references.
                raise
            return [ref for ref, node in records.items() if node.get('name') and _key(node) == _key(selected)]
        for edge in graph.get('edges', graph.get('page_edges', graph.get('transitions', []))):
            source = edge.get('source', edge.get('from', edge.get('source_id')))
            target = edge.get('target', edge.get('to', edge.get('target_id')))
            if source is not None and target is not None:
                for source_ref in references(source):
                    for target_ref in references(target):
                        links.append((source_ref, target_ref, str(edge.get('action', edge.get('label', '')))))
    else:
        def visit(raw: Any, path: str, parents: list[str], parent: str | None) -> None:
            if not isinstance(raw, dict):
                return
            node = {k: copy.deepcopy(v) for k, v in raw.items() if k != 'children'}
            node['role'] = node.get('type', node.get('role'))
            node['context'] = node.get('context') or parents
            ref = str(node.get('id') or path)
            if ref in records:
                raise ValueError('Duplicate source graph reference')
            records[ref] = node
            if parent is not None:
                links.append((parent, ref, ''))
            for index, child in enumerate(raw.get('children') or []):
                visit(child, f'{path}.{index}', [*parents, str(node.get('name') or '')], ref)
        visit(graph, 'tree:0', [], None)
    return records, links


def state_catalog(graph: dict[str, Any]) -> list[dict[str, Any]]:
    records, _ = _records(graph)
    states = unique_nodes([n for n in records.values() if n.get('role') == 'state'])
    if not states:
        raise ValueError('UTG has no explicit state nodes')
    return states


def build_graph_context(utg_path: Path, triples: list[dict[str, Any]], *,
                        subgraph_path: Path | None = None, app: str | None = None,
                        completion_paths: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    graph = json.loads(utg_path.read_text())
    records, links = _records(graph)
    subgraph = json.loads(subgraph_path.read_text()) if subgraph_path else None
    raw_paths = subgraph.get('completion_paths', completion_paths) if subgraph else completion_paths
    paths = normalize_completion_paths(raw_paths) if raw_paths is not None else None
    selected_app = app or graph.get('app')
    if not selected_app and subgraph:
        sub_apps = {n.get('app') for n in subgraph.get('nodes', []) if n.get('app')}
        selected_app = next(iter(sub_apps)) if len(sub_apps) == 1 else None
    apps = {n.get('app') for n in records.values() if n.get('role') == 'state' and n.get('app')}
    if not selected_app and len(apps) > 1:
        raise ValueError('Multi-app UTG requires --app or an app-specific task subgraph')
    states = {ref: semantic_node(n) for ref, n in records.items()
              if n.get('role') == 'state' and (not selected_app or n.get('app') in (None, selected_app))}
    catalog = unique_nodes(list(states.values()))
    if not catalog:
        raise ValueError(f'UTG contains no states for app {selected_app!r}')
    aliases = {ref: ref for ref in states}
    for ref in states:
        for alias in (*records[ref].get('members', []), *records[ref].get('raw_occurrences', []),
                      *records[ref].get('state_observation_ids', [])):
            aliases[str(alias)] = ref
    for alias, ref in graph.get('state_to_page', {}).items():
        if str(ref) in states:
            aliases[str(alias)] = str(ref)
    if subgraph is None:
        task_nodes = (unique_nodes([t[k] for p in paths for t in p['transitions'] for k in ('from', 'to')])
                      if paths else unique_nodes([{'name': t[k]} for t in triples for k in ('from', 'to')]))
        source = 'explicit_completion_paths' if paths else 'demonstration_states'
    elif 'state_ids' in subgraph:
        task_nodes = []
        for ref in subgraph['state_ids']:
            if str(ref) not in aliases:
                raise ValueError(f'Task-subgraph state {ref!r} is absent from this UTG')
            task_nodes.append(states[aliases[str(ref)]])
        task_nodes = unique_nodes(task_nodes)
        source = 'explicit_task_subgraph'
    else:
        task_nodes = unique_nodes([n for n in subgraph.get('nodes', [])
                                  if n.get('role', n.get('type', 'state')) == 'state'])
        source = 'explicit_task_subgraph'
    if not task_nodes:
        raise ValueError('Task subgraph contains no semantic states')
    if paths:
        for path in paths:
            for transition in path['transitions']:
                for endpoint in ('from', 'to'):
                    transition[endpoint] = resolve_node(transition[endpoint], task_nodes)
    adjacency: dict[str, list[tuple[str, str]]] = {}
    for source_ref, target_ref, action in links:
        adjacency.setdefault(source_ref, []).append((target_ref, action))
    connections: list[dict[str, Any]] = []
    for source_ref, source_node in states.items():
        pending = [(source_ref, '')]
        seen = {source_ref}
        while pending:
            ref, action = pending.pop()
            for target_ref, edge_action in adjacency.get(ref, []):
                target = records.get(target_ref)
                if target is None:
                    continue
                next_action = ' / '.join(x for x in (action, edge_action,
                                    str(target.get('name') or '') if target.get('role') == 'action' else '') if x)
                if target_ref in states:
                    connections.append({'from': source_node, 'action': next_action, 'to': states[target_ref]})
                elif target.get('role') != 'state' and target_ref not in seen:
                    seen.add(target_ref)
                    pending.append((target_ref, next_action))
    for action in graph.get('guarded_actions', []):
        source_ref = aliases.get(str(action.get('page_id')))
        for target_ref in action.get('next_observation_nodes', []):
            target_ref = aliases.get(str(target_ref))
            if source_ref in states and target_ref in states:
                connections.append({'from': states[source_ref], 'action': str(action.get('label') or ''),
                                    'to': states[target_ref]})
    for edge in graph.get('in_page_updates', []):
        source_ref = aliases.get(str(edge.get('source_state_id', edge.get('observation_before'))))
        target_ref = aliases.get(str(edge.get('target_state_id', edge.get('observation_after'))))
        if source_ref in states and target_ref in states:
            connections.append({'from': states[source_ref], 'action': str(edge.get('action') or ''),
                                'to': states[target_ref]})
    connections = list({json.dumps(e, ensure_ascii=False, sort_keys=True): e for e in connections}.values())
    result = {'utg_path': str(utg_path.resolve()), 'utg_sha256': hashlib.sha256(utg_path.read_bytes()).hexdigest(),
            'app': selected_app, 'state_catalog': catalog, 'connections': connections,
            'task_nodes': task_nodes, 'task_subgraph_source': source,
            'task_subgraph_path': str(subgraph_path.resolve()) if subgraph_path else None,
            'task_subgraph_sha256': hashlib.sha256(subgraph_path.read_bytes()).hexdigest() if subgraph_path else None}
    if paths is not None:
        result['completion_paths'] = paths
    return result


def normalize_completion_paths(value: Any) -> list[dict[str, Any]]:
    """Read authored complete legal routes; never infer legality from UTG reachability."""
    if not isinstance(value, list) or not value:
        raise ValueError('completion_paths requires a nonempty list of complete legal paths')
    paths, keys, routes, endpoints = [], set(), set(), None
    for raw in value:
        if not isinstance(raw, dict):
            raise ValueError('Each completion path must be an object')
        key, transitions = raw.get('path_key'), raw.get('transitions')
        if not isinstance(key, str) or not key.strip() or key in keys:
            raise ValueError('Completion paths require unique nonempty path_key values')
        if not isinstance(transitions, list) or not transitions:
            raise ValueError('Each completion path requires ordered transitions')
        keys.add(key)
        normalized = []
        for triple in transitions:
            if not isinstance(triple, dict) or type(triple.get('required', True)) is not bool:
                raise ValueError('Completion transition required must be boolean')
            action = triple.get('action')
            aliases = triple.get('action_aliases', [])
            if (not isinstance(action, str) or not action.strip() or not isinstance(aliases, list)
                    or any(not isinstance(a, str) or not a.strip() for a in aliases)):
                raise ValueError('Completion transitions require actions and optional string action_aliases')
            item = copy.deepcopy(triple)
            for endpoint in ('from', 'to'):
                node = triple.get(endpoint)
                if isinstance(node, str):
                    node = {'name': node}
                if not isinstance(node, dict):
                    raise ValueError('Completion transition endpoints require semantic states')
                item[endpoint] = semantic_node(node)
            item.update(action=action.strip(), required=triple.get('required', True),
                        action_aliases=[a.strip() for a in aliases])
            if normalized and normalized[-1]['to'] != item['from']:
                raise ValueError('Completion path transitions must be continuous and ordered')
            normalized.append(item)
        required = [t for t in normalized if t['required']]
        if not required:
            raise ValueError('Completion paths require at least one required transition')
        boundary = (required[0]['from'], required[-1]['to'])
        if endpoints is not None and boundary != endpoints:
            raise ValueError('Completion paths must share the task start and goal states')
        endpoints = boundary
        identity = json.dumps([{k: t[k] for k in ('from', 'action', 'to', 'required')}
                               for t in normalized], sort_keys=True, ensure_ascii=False)
        if identity in routes:
            raise ValueError('Duplicate complete routes cannot weight the mean denominator')
        routes.add(identity)
        paths.append({'path_key': key, 'transitions': normalized})
    return paths


def matching_utg_nodes(anchor: dict[str, Any], context: dict[str, Any]) -> list[dict[str, Any]]:
    exact = [n for n in context['state_catalog'] if _key(n) == _key(anchor)]
    return exact or [n for n in context['state_catalog'] if n['name'] == anchor['name']]


def connected_candidates(anchors: list[dict[str, Any]], context: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    keys = {_key(n) for n in anchors}
    edges = [e for e in context['connections'] if _key(e['from']) in keys or _key(e['to']) in keys]
    nodes = unique_nodes([*anchors, *[e[k] for e in edges for k in ('from', 'to')]])
    return nodes, edges

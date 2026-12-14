// Display-only helpers. Never alter runtime beliefs.
import {graphObjectIsDeleted} from './object_state.mjs';
export const edgeKey = e => JSON.stringify([String(e.child), e.relation, String(e.parent)]);
export function detectionThresholds(frame) {
  const source=frame?.detection_thresholds || {};
  const threshold=value=>typeof value==='number' && Number.isFinite(value) && value>=0 && value<=1 ? value : null;
  return {
    detector:threshold(source.detector_box_threshold),
    registration:threshold(source.registration_new_object_score),
  };
}
export const isStructure = o => o.fixed_identity || ["structural", "stateful_structural"].includes(o.role);
export function existenceProbability(object) {
  if(isStructure(object) || object.virtual) return null;
  const p=object.existence_probability;
  return typeof p==='number' && Number.isFinite(p) && p>=0 && p<=1 ? p : null;
}
// Read-only UI history. Inactive rows expire even if the server keeps reporting
// them; reactivation removes the row immediately. Clear on mapping-session change.
export class ExistenceHistory {
  constructor(ttlMs=30000) {this.ttlMs=ttlMs;this.previous=new Map();this.inactive=new Map();}
  update(objects,now) {
    const current=new Map(objects.filter(o=>!isStructure(o) && !o.virtual).map(o=>[String(o.id),o]));
    for(const [id,old] of this.previous) {
      const next=current.get(id);
      if(!graphObjectIsDeleted(old) && (!next || graphObjectIsDeleted(next)))
        this.inactive.set(id,{object:next || old,since:now,lastKnown:!next});
    }
    for(const [id,row] of this.inactive) {
      const next=current.get(id);
      if((next && !graphObjectIsDeleted(next)) || now-row.since>=this.ttlMs) this.inactive.delete(id);
      else if(next) {row.object=next;row.lastKnown=false;}
      else row.lastKnown=true;
    }
    this.previous=current;
    return [...this.inactive.values()].sort((a,b)=>b.since-a.since).slice(0,6);
  }
}
export function shortNodeId(id) {
  const suffix=String(id).match(/(?:^|_)(\d+)$/);
  return suffix ? `#${suffix[1].replace(/^0+(?=\d)/,"")}` : "";
}
// Display projection only: held_by becomes a node attribute; source edges are unchanged.
export function attributeGraph(graph) {
  const held=new Map();
  for(const edge of graph.edges) if(edge.relation==='held_by') {
    const id=String(edge.child);
    if(!held.has(id)) held.set(id,[]);
    held.get(id).push({parent:String(edge.parent)});
  }
  const edges=graph.edges.filter(e=>e.relation!=='held_by' &&
    !(held.has(String(e.child)) && ['in','on'].includes(e.relation)));
  const endpoints=new Set(edges.flatMap(e=>[String(e.child),String(e.parent)]));
  const objects=graph.objects.filter(o=>!(o.virtual && !endpoints.has(String(o.id))))
    .map(o=>({...o,displayHolds:held.get(String(o.id)) || []}));
  return {objects,edges};
}
export function overlayAvailability(frame, width, height) {
  const matched=frame?.frame_coherent===true && width>0 && height>0 &&
    width===Number(frame.camera?.width) && height===Number(frame.camera?.height);
  return {voxels:!!(matched && frame.camera?.aligned),
    detections2d:!!(matched && frame.detections_2d_ready===true),
    boxes:!!(matched && frame.bbox_projection_ready===true)};
}
export function visibleBoxes(frame) {
  const ids=new Set(visibleGraph(frame).objects.map(o=>String(o.id)));
  return (frame.bbox_projection || []).filter(box=>ids.has(String(box.id)));
}

// Freeze existing positions while held or detached, and across edge/node loss.
// Reconnection can restore the hierarchy; missing edges never promote a node.
// New nodes use vacant slots. Caller clears the cache on scene reset.
export function preserveHeldPositions(layout, graph, previous) {
  if(!previous) return layout;
  const detachedIds=new Set(graph.objects.map(o=>String(o.id)).filter(id=>
    !layout.parentedIds.has(id) && (previous.parentedIds?.has(id) || previous.detachedIds?.has(id))));
  const newEdge=[...layout.edgeKeys].some(key=>!previous.edgeKeys?.has(key));
  if(!graph.objects.some(o=>o.displayHolds?.length) && !detachedIds.size && newEdge) return layout;
  const points=new Map(),width=Math.max(layout.width,previous.width);
  for(const o of graph.objects) {
    const id=String(o.id),point=previous.points.get(id);
    if(point) points.set(id,{...point});
  }
  const overlaps=p=>[...points.values()].some(q=>
    Math.abs(p.x-q.x)<layout.nodeWidth+24 && Math.abs(p.y-q.y)<layout.nodeHeight+24);
  for(const o of graph.objects) {
    const id=String(o.id);if(points.has(id)) continue;
    let point=layout.points.get(id);
    if(overlaps(point)) {
      let placed=false;
      for(let y=24;!placed;y+=112) for(let x=24;x+layout.nodeWidth<=width-24;x+=layout.nodeWidth+24) {
        if(!overlaps({x,y})) {point={x,y};placed=true;break;}
      }
    }
    points.set(id,{...point});
  }
  return {...layout,points,width,detachedIds,height:Math.max(260,...[...points.values()].map(p=>p.y+layout.nodeHeight+24))};
}
export function hierarchicalLayout(graph, viewportWidth=560, stableOrder=new Map(), showBelief=false) {
  const nodeWidth=160,nodeHeight=showBelief?84:62,gap=24,levelGap=112,padding=24;
  const ids=[...new Set(graph.objects.map(o=>String(o.id)))].sort();
  for(const id of ids) if(!stableOrder.has(id)) stableOrder.set(id,stableOrder.size);
  const compare=(a,b)=>(stableOrder.get(a)-stableOrder.get(b)) || a.localeCompare(b);
  const countertop=graph.objects.filter(o=>String(o.category || o.label || "").trim().toLowerCase()==="countertop")
    .map(o=>String(o.id)).sort(compare)[0] || null;
  const children=new Map(ids.map(id=>[id,new Set()])),parents=new Map(ids.map(id=>[id,new Set()]));
  for(const e of graph.edges) {
    const p=String(e.parent),c=String(e.child);
    if(children.has(p) && children.has(c)) {children.get(p).add(c);parents.get(c).add(p);}
  }
  const connected=new Set(),queue=countertop?[countertop]:[];
  for(let i=0;i<queue.length;i++) {
    const id=queue[i]; if(connected.has(id)) continue;connected.add(id);
    for(const child of children.get(id)) if(!connected.has(child)) queue.push(child);
  }
  const cyclicIds=new Set();
  function levels(group,root=null) {
    const set=new Set(group),depth=new Map(group.map(id=>[id,0]));
    const incoming=new Map(group.map(id=>[id,id===root?0:[...parents.get(id)].filter(p=>set.has(p)).length]));
    const ready=group.filter(id=>incoming.get(id)===0).sort(compare),done=new Set();
    while(ready.length) {
      const id=ready.shift();done.add(id);
      for(const child of children.get(id)) {
        if(!set.has(child) || child===root) continue;
        depth.set(child,Math.max(depth.get(child),depth.get(id)+1));
        incoming.set(child,incoming.get(child)-1);
        if(incoming.get(child)===0) {ready.push(child);ready.sort(compare);}
      }
    }
    // Cycles cannot be a strict hierarchy: keep them visible in a separate final row.
    const unresolved=group.filter(id=>!done.has(id));
    const last=Math.max(-1,...[...done].map(id=>depth.get(id)))+1;
    for(const id of unresolved) {depth.set(id,last);cyclicIds.add(id);}
    const rows=[];
    for(const id of group) {const d=depth.get(id);(rows[d] ||= []).push(id);}
    const rank=new Map();
    for(const row of rows) {
      const parentRank=id=>{
        const positions=[...parents.get(id)].filter(p=>rank.has(p)).map(p=>rank.get(p));
        return positions.length ? positions.reduce((a,b)=>a+b,0)/positions.length : Infinity;
      };
      row.sort((a,b)=>(parentRank(a)-parentRank(b)) || compare(a,b));
      row.forEach((id,i)=>rank.set(id,i));
    }
    return rows;
  }
  const mainRows=levels(ids.filter(id=>connected.has(id)),countertop);
  const detachedRows=levels(ids.filter(id=>!connected.has(id)));
  const largest=Math.max(1,...mainRows.map(row=>row.length));
  const width=Math.max(560,viewportWidth,largest*(nodeWidth+gap)-gap+2*padding);
  const points=new Map();
  function place(rows,startY) {
    rows.forEach((row,level)=>{
      const left=(width-(row.length*(nodeWidth+gap)-gap))/2;
      row.forEach((id,i)=>points.set(id,{x:left+i*(nodeWidth+gap),y:startY+level*levelGap}));
    });
    return rows.length ? startY+(rows.length-1)*levelGap+nodeHeight : startY;
  }
  place(mainRows,padding);
  // Fill vacant slots in the same canvas; never invent an edge to the countertop.
  const columns=Math.max(1,Math.floor((width-2*padding+gap)/(nodeWidth+gap)));
  const left=(width-(columns*(nodeWidth+gap)-gap))/2;
  for(const row of detachedRows) for(const id of row) {
    let level=0;
    for(const parent of parents.get(id)) if(points.has(parent))
      level=Math.max(level,Math.round((points.get(parent).y-padding)/levelGap)+1);
    let placed=false;
    while(!placed) {
      const y=padding+level*levelGap;
      for(let col=0;col<columns;col++) {
        const x=left+col*(nodeWidth+gap);
        const occupied=[...points.values()].some(p=>p.y===y && Math.abs(p.x-x)<nodeWidth+gap);
        if(!occupied) {points.set(id,{x,y});placed=true;break;}
      }
      level++;
    }
  }
  const bottom=Math.max(padding,...[...points.values()].map(p=>p.y+nodeHeight));
  return {points,width,height:Math.max(260,bottom+padding),nodeWidth,nodeHeight,countertop,
    cyclicIds,parentedIds:new Set(graph.edges.map(e=>String(e.child))),edgeKeys:new Set(graph.edges.map(edgeKey))};
}
export function visibleGraph(payload) {
  const objects = (payload.objects || []).filter(o => !graphObjectIsDeleted(o));
  const ids = new Set(objects.map(o => String(o.id)));
  const edges = (payload.edges || []).filter(e => ids.has(String(e.child)) && ids.has(String(e.parent)));
  return {objects, edges};
}
export function startupCalibrationView(frame) {
  const workspace=frame?.workspace_calibration;
  const objects=frame?.object_calibration;
  const readiness=frame?.task_readiness;
  const structure=workspace?.state==='READY' ? '✓ 완료' : workspace?.state==='CALIBRATING' ? '◷ 보정 중' : workspace?.state==='DISABLED' ? '옵션 꺼짐' : '확인 대기';
  const labels={WAITING_STRUCTURE:'◷ 기준 수집 중',COLLECTING:'◷ 관측 수집 중',FITTING:'◷ 추정 중',BINDING:'◷ ID 연결 중',READY:'✓ 완료',ERROR:'오류',OFF:'옵션 꺼짐'};
  const objectState=objects ? labels[objects.state] || '확인 대기' : '확인 대기';
  const sameSession=readiness?.mapping_session_id===frame?.mapping_session_id;
  const ready=readiness?.ready===true && sameSession;
  const required=readiness?.required===true;
  const result=required ? ready ? '준비 완료' : '준비 대기' : readiness ? '기존 모드' : '준비 대기';
  return {summary:`구조물 ${structure} · 물체 ${objectState} → ${result}`,
    ready,reason:objects?.reason || '',
    rows:(objects?.objects || []).map(o=>{
      const mapped=(frame?.objects || []).find(item=>(item.id || item.object_id)===o.object_id);
      const label=o.label || mapped?.label || '초기 후보';
      const state=o.anchor_calibrated ? '✓ 레퍼런스 준비 완료' : '레퍼런스 확보 중';
      return `${label}${o.object_id ? ` (${o.object_id})` : ''} · 공통 Gaussian · 물체별 보정 없음 · ${state}`;
    })
      .concat((objects?.missing_labels || []).map(label=>`${label} · 기준 관측 없음`))};
}

export function graphChanges(before, after) {
  if (!before) return [];
  const oldObjects = new Map(before.objects.map(o => [String(o.id),o]));
  const newObjects = new Map(after.objects.map(o => [String(o.id),o]));
  const records = [];
  const name = id => (newObjects.get(id) || oldObjects.get(id))?.category || id;
  for (const [id, o] of newObjects) if (!oldObjects.has(id)) records.push({id, text:`${o.category || id} · Object Added`});
  for (const [id, o] of oldObjects) if (!newObjects.has(id)) records.push({id, text:`${o.category || id} · Object Removed`});
  const oldEdges = new Map(before.edges.map(e=>[edgeKey(e),e])), newEdges = new Map(after.edges.map(e=>[edgeKey(e),e]));
  for (const [key,e] of newEdges) if (!oldEdges.has(key)) records.push({id:String(e.child),edge:key,text:`${name(String(e.child))} ${e.relation} ${name(String(e.parent))} · Relation Added`});
  for (const [key,e] of oldEdges) if (!newEdges.has(key)) records.push({id:String(e.child),edge:key,text:`${name(String(e.child))} ${e.relation} ${name(String(e.parent))} · Relation Removed`});
  return records;
}

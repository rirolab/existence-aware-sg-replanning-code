import test from 'node:test';
import assert from 'node:assert/strict';
import {attributeGraph,detectionThresholds,graphChanges,hierarchicalLayout,overlayAvailability,preserveHeldPositions,shortNodeId,startupCalibrationView,visibleBoxes,visibleGraph} from '../../web_visualization/web/scene_graph_model.mjs';

test('threshold display uses reported runtime values, not guessed defaults',()=>{
  assert.deepEqual(detectionThresholds(null),{detector:null,registration:null});
  assert.deepEqual(detectionThresholds({detection_thresholds:{}}),{detector:null,registration:null});
  assert.deepEqual(detectionThresholds({detection_thresholds:{detector_box_threshold:.4,registration_new_object_score:.38}}),{detector:.4,registration:.38});
  assert.deepEqual(detectionThresholds({detection_thresholds:{detector_box_threshold:.53,registration_new_object_score:.61}}),{detector:.53,registration:.61});
  for(const value of [null,undefined,'',false,'0.4',NaN,Infinity,-1,1.1]) {
    assert.deepEqual(detectionThresholds({detection_thresholds:{detector_box_threshold:value,registration_new_object_score:value}}),{detector:null,registration:null});
  }
  assert.deepEqual(detectionThresholds({detection_thresholds:{detector_box_threshold:0,registration_new_object_score:1}}),{detector:0,registration:1});
});

test('lost parent pins banana until removal; unchanged polls and new nodes do not move it',()=>{
  const before=attributeGraph({objects:[{id:'counter',category:'countertop'},{id:'tray'},{id:'banana'},{id:'apple'}],
    edges:[{child:'tray',parent:'counter',relation:'on'},{child:'banana',parent:'tray',relation:'in'},
      {child:'apple',parent:'counter',relation:'on'}]});
  const initial=hierarchicalLayout(before,720),original=structuredClone(initial);
  const detached={...before,edges:before.edges.filter(e=>e.child!=='banana')};
  let previous=initial;
  for(let i=0;i<3;i++) {
    previous=preserveHeldPositions(hierarchicalLayout(detached,720),detached,previous);
    assert.deepEqual(previous.points.get('banana'),initial.points.get('banana'));
    assert.deepEqual(previous.points,initial.points);
    assert.ok(previous.detachedIds.has('banana'));
  }
  assert.deepEqual(initial,original,'No mutation of earlier layout');
  const added={...detached,objects:[...detached.objects,{id:'new'}]};
  const expanded=preserveHeldPositions(hierarchicalLayout(added,720),added,previous);
  assert.deepEqual(expanded.points.get('banana'),initial.points.get('banana'));
  const fresh=expanded.points.get('new');
  for(const [id,p] of expanded.points) if(id!=='new')
    assert.ok(Math.abs(fresh.x-p.x)>=184 || Math.abs(fresh.y-p.y)>=86);
  const removed={...added,objects:added.objects.filter(o=>o.id!=='banana')};
  let gone=preserveHeldPositions(hierarchicalLayout(removed,720),removed,expanded);
  for(let i=0;i<3;i++) {
    gone=preserveHeldPositions(hierarchicalLayout(removed,720),removed,gone);
    assert.equal(gone.points.has('banana'),false);
    for(const o of removed.objects) assert.deepEqual(gone.points.get(o.id),expanded.points.get(o.id));
  }
  const reconnected={...detached,edges:[...detached.edges,{child:'banana',parent:'counter',relation:'on'}]};
  const next=hierarchicalLayout(reconnected,720);
  assert.equal(preserveHeldPositions(next,reconnected,previous),next,'New parent resumes hierarchy');
  assert.equal(preserveHeldPositions(next,reconnected,null),next,'Scene reset forgets positions');
});

test('debug overlays require same-image dimensions and explicit bbox projection readiness',()=>{
  const frame={frame_coherent:true,camera:{width:1280,height:720,aligned:true},bbox_projection_ready:true};
  assert.deepEqual(overlayAvailability(frame,1280,720),{voxels:true,detections2d:false,boxes:true});
  for(const f of [null,{...frame,frame_coherent:false}])
    assert.deepEqual(overlayAvailability(f,1280,720),{voxels:false,detections2d:false,boxes:false});
  assert.deepEqual(overlayAvailability(frame,640,360),{voxels:false,detections2d:false,boxes:false});
  assert.equal(overlayAvailability({...frame,bbox_projection_ready:undefined},1280,720).boxes,false);
});
test('bbox overlay uses only visible graph nodes, including fixed structures',()=>{
  const frame={objects:[{id:'a',existence_log_odds:-3},{id:'b',fixed_identity:true},{id:'c'}],
    bbox_projection:[{id:'a'},{id:'b'},{id:'c'},{id:'missing'}]};
  assert.deepEqual(visibleBoxes(frame).map(b=>b.id),['b','c']);
});

test('hierarchy pins countertop above observed supports regardless of node role',()=>{
  const graph={objects:[{id:'counter_1',category:'countertop'},{id:'pot_1'},
    {id:'tomato_0001',fixed_identity:true},{id:'shelf_1',role:'structural'},{id:'isolated_1'}],
    edges:[{parent:'counter_1',child:'pot_1'},{parent:'pot_1',child:'tomato_0001'},
      {parent:'counter_1',child:'shelf_1'},{parent:'shelf_1',child:'tomato_0001'}]};
  const original=JSON.stringify(graph),order=new Map();
  const layout=hierarchicalLayout(graph,800,order),p=layout.points;
  assert.equal(p.get('counter_1').x+layout.nodeWidth/2,layout.width/2);
  assert.ok(p.get('counter_1').y<p.get('pot_1').y);
  assert.equal(p.get('pot_1').y,p.get('shelf_1').y);
  assert.ok(p.get('tomato_0001').y>p.get('pot_1').y);
  assert.ok(p.get('isolated_1').y<=p.get('tomato_0001').y);
  assert.equal(p.size,graph.objects.length);
  assert.equal(JSON.stringify(graph),original);
  const reversed={objects:[...graph.objects].reverse(),edges:[...graph.edges].reverse()};
  assert.deepEqual(hierarchicalLayout(reversed,800,order).points,p);
});
test('missing root, cycles, empty graph and many siblings remain finite and visible',()=>{
  const graph={objects:[{id:'a'},{id:'b'},{id:'c'}],
    edges:[{parent:'a',child:'b'},{parent:'b',child:'a'},{parent:'b',child:'c'}]};
  const result=hierarchicalLayout(graph);
  assert.equal(result.countertop,null);
  assert.equal(result.points.size,3);
  for(const p of result.points.values()) assert.ok(Number.isFinite(p.x) && Number.isFinite(p.y));
  assert.equal(result.cyclicIds.size,3);
  assert.equal(hierarchicalLayout({objects:[],edges:[]}).points.size,0);
  const wide=hierarchicalLayout({objects:Array.from({length:20},(_,i)=>({id:String(i)})),edges:[]});
  const ps=[...wide.points.values()];
  assert.equal(wide.width,560);
  for(let i=0;i<ps.length;i++) for(let j=i+1;j<ps.length;j++)
    assert.ok(ps[i].y!==ps[j].y || Math.abs(ps[i].x-ps[j].x)>wide.nodeWidth);
});
test('detached subgraph fills vacant rows and retains its own parent order',()=>{
  const graph={objects:[{id:'c',category:'countertop'},{id:'a'},{id:'b'},{id:'x'},{id:'y'}],
    edges:[{parent:'c',child:'a'},{parent:'a',child:'b'},{parent:'x',child:'y'}]};
  const original=JSON.stringify(graph),p=hierarchicalLayout(graph,900).points;
  assert.equal(p.get('x').y,p.get('c').y);
  assert.ok(p.get('y').y>p.get('x').y);
  assert.equal(JSON.stringify(graph),original);
});
test('back-edge does not displace pinned root and numeric IDs retain identity',()=>{
  const result=hierarchicalLayout({objects:[{id:'c',category:'countertop'},{id:'p'}],
    edges:[{parent:'c',child:'p'},{parent:'p',child:'c'}]});
  assert.ok(result.points.get('c').y<result.points.get('p').y);
  assert.equal(shortNodeId('tomato_0001'),'#1');
  assert.equal(shortNodeId('pot_0024'),'#24');
  assert.equal(shortNodeId('0'),'#0');
  assert.equal(shortNodeId('unknown'),'');
});

test('deleted graph nodes and incident edges hidden without changing payload',()=>{
  const p={objects:[{id:'a',existence_log_odds:-3},{id:'b',fixed_identity:true,existence_log_odds:-4},{id:'c'}],
    edges:[{child:'a',parent:'b',relation:'on'},{child:'c',parent:'b',relation:'in'}]};
  assert.deepEqual(visibleGraph(p).objects.map(o=>o.id),['b','c']);
  assert.equal(visibleGraph(p).edges.length,1); assert.equal(p.objects.length,3);
});
test('2D observation boxes require a synchronized RGB frame but no 3D transform',()=>{
  const frame={frame_coherent:true,camera:{width:1280,height:720,aligned:false},
    detections_2d_ready:true,bbox_projection_ready:false};
  assert.deepEqual(overlayAvailability(frame,1280,720),
    {voxels:false,detections2d:true,boxes:false});
  assert.equal(overlayAvailability(frame,640,360).detections2d,false);
  assert.equal(overlayAvailability({...frame,frame_coherent:false},1280,720).detections2d,false);
});
test('first graph is a baseline; later changes describe observations only',()=>{
  const first={objects:[{id:'a',category:'tomato'},{id:'b',category:'pot'}],edges:[]};
  const next={...first,edges:[{child:'a',parent:'b',relation:'in'}]};
  assert.deepEqual(graphChanges(null,first),[]);
  assert.match(graphChanges(first,next)[0].text,/tomato in pot/);
  assert.deepEqual(graphChanges(next,next),[]);
  assert.equal(graphChanges(first,{objects:[first.objects[1]],edges:[]})[0].text,'tomato · Object Removed');
});
test('calibration summary shows readiness only for the current session',()=>{
  const frame={mapping_session_id:'now',workspace_calibration:{state:'READY'},
    object_calibration:{state:'COLLECTING',reason:'관측 부족',
      objects:[{label:'apple',anchor_calibrated:false}]},
    task_readiness:{required:true,ready:false,mapping_session_id:'now'}};
  const view=startupCalibrationView(frame);
  assert.match(view.summary,/구조물 ✓ 완료/);assert.match(view.summary,/준비 대기/);
  assert.match(view.rows[0],/apple.*레퍼런스 확보 중/);
  frame.object_calibration.state='READY';frame.task_readiness.ready=true;
  assert.match(startupCalibrationView(frame).summary,/준비 완료/);
  frame.task_readiness.mapping_session_id='old';
  assert.equal(startupCalibrationView(frame).ready,false);
});

test('common Gaussian shows reference readiness without per-object fitting',()=>{
  const frame={mapping_session_id:'s',workspace_calibration:{state:'READY'},
    objects:[{id:'pot',label:'big aluminum pot'}],
    object_calibration:{model:'depth_gaussian_common_uniform_v1',state:'BINDING',
      objects:[{object_id:'pot',anchor_calibrated:false,reference_timestamp_s:1},
        {object_id:'initial:8',reference_timestamp_s:null},
        {object_id:'bowl',label:'yellow bowl',anchor_calibrated:true}]},
    task_readiness:{required:true,ready:false,mapping_session_id:'s'}};
  const view=startupCalibrationView(frame);
  assert.match(view.summary,/물체 ◷ ID 연결 중/);
  assert.match(view.rows[0],/big aluminum pot.*공통 Gaussian.*물체별 보정 없음.*레퍼런스 확보 중/);
  assert.match(view.rows[1],/초기 후보.*레퍼런스 확보 중/);
  assert.match(view.rows[2],/yellow bowl.*레퍼런스 준비 완료/);
  assert.equal(JSON.stringify(view).includes('undefined'),false);
  assert.equal(JSON.stringify(view).includes('검증 D'),false);
});



test('holding preserves all existing coordinates, reserves new nodes, and release resumes hierarchy',()=>{
  const before={objects:[{id:'c',category:'countertop'},{id:'pot'},{id:'cloth'}],
    edges:[{child:'pot',parent:'c',relation:'on'},{child:'cloth',parent:'pot',relation:'in'}]};
  const previous=hierarchicalLayout(before,720);
  const held=attributeGraph({...before,objects:[...before.objects,{id:'gripper',virtual:true}],
    edges:[before.edges[0],{child:'cloth',parent:'gripper',relation:'held_by'}]});
  const initial=hierarchicalLayout(held,720),original=structuredClone(previous);
  const pinned=preserveHeldPositions(initial,held,previous);
  for(const [id,p] of previous.points) assert.deepEqual(pinned.points.get(id),p);
  assert.deepEqual(previous,original);
  const expanded={...held,objects:[...held.objects,{id:'new'}]};
  const next=preserveHeldPositions(hierarchicalLayout(expanded,720),expanded,pinned);
  for(const [id,p] of pinned.points) assert.deepEqual(next.points.get(id),p);
  const added=next.points.get('new');
  for(const [id,p] of next.points) if(id!=='new')
    assert.ok(Math.abs(added.x-p.x)>=184 || Math.abs(added.y-p.y)>=86);
  const released=attributeGraph(before),layout=hierarchicalLayout(released,720);
  assert.equal(preserveHeldPositions(layout,released,next),layout);
  assert.equal(preserveHeldPositions(initial,held,null),initial);
});

test('held relation becomes a node attribute only in the display projection',()=>{
  const graph={objects:[{id:'potato'},{id:'table'},{id:'gripper',virtual:true}],
    edges:[{child:'potato',parent:'table',relation:'on'},{child:'potato',parent:'gripper',relation:'held_by'}]};
  const original=structuredClone(graph),display=attributeGraph(graph);
  assert.deepEqual(graph,original);
  assert.deepEqual(display.edges,[]);
  assert.deepEqual(display.objects[0].displayHolds,[{parent:'gripper'}]);
  assert.equal(display.objects.some(o=>o.id==='gripper'),false);
  const released=attributeGraph({...graph,edges:graph.edges.slice(0,1)});
  assert.deepEqual(released.objects[0].displayHolds,[]);
  assert.equal(released.edges[0].relation,'on');
});

test('observed held_by stays visible as a node attribute',()=>{
  const frame={objects:[{id:'potato'},{id:'right_gripper',virtual:true}],edges:[{child:'potato',parent:'right_gripper',relation:'held_by'}]};
  assert.deepEqual(visibleGraph(frame).edges,frame.edges);
  const display=attributeGraph(visibleGraph(frame));
  assert.deepEqual(display.objects.map(o=>o.id),['potato']);
  assert.deepEqual(display.objects[0].displayHolds,[{parent:'right_gripper'}]);
  assert.deepEqual(display.edges,[]);
});

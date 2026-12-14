"use strict";
// Read-only scene graph view: polls /api/state and draws the RGB image and graph.
import {visibleGraph, attributeGraph, preserveHeldPositions, isStructure, edgeKey, graphChanges, hierarchicalLayout, shortNodeId, overlayAvailability, visibleBoxes, detectionThresholds} from "/scene_graph_model.mjs";
import {existenceProbability, ExistenceHistory, startupCalibrationView} from "/scene_graph_model.mjs";
const $ = id => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
let payload = null, connected = false, selected = null, session = null;
let previousGraph = null, changes = [], changedAt = 0, changedIds = new Set(), changedEdges = new Set();
let imagePending = false, imageKey = null, imageRequest = 0, displayedFrame = null, lastFrameKey = null, lastFrameAt = 0;
let lastImageAt = 0;
const graphOrder = new Map();
let graphLayout=null;
let existenceHistory=new ExistenceHistory(),inactiveBeliefs=[];
const previousBeliefs=new Map();
try {$("existence-belief").checked=localStorage.getItem("pvsg-existence-belief")==="true";} catch (_) {}
let detectionPreviewCutoff=null;
function el(tag, text, className) {
  const node = document.createElement(tag); if (text != null) node.textContent = text;
  if (className) node.className = className; return node;
}
function svg(tag, attrs, text) {
  const node = document.createElementNS(NS,tag); Object.entries(attrs).forEach(([key,value])=>node.setAttribute(key,String(value)));
  if (text != null) node.textContent = text; return node;
}
function pill(id,text,kind="") { $(id).textContent=text; $(id).className=`pill ${kind}`; }
function connectionState() {
  const fresh=connected && typeof payload?.observation_age_s==="number" && payload.observation_age_s<=5 &&
    performance.now()-lastFrameAt<=5000;
  pill("connection", !connected ? "Disconnected" : fresh ? "● Live" : "Awaiting Observation", fresh ? "" : "warn");
  if(lastImageAt && performance.now()-lastImageAt>5000) $("camera-state").textContent="Stale RGB · Previous Image";
}
function renderVocabulary() {
  const names=payload.perception_config_verified ? payload.perception_vocabulary || [] : [];
  $("vocabulary-count").textContent=names.length ? `(${names.length})` : "Pending";
  $("vocabulary-list").textContent=names.length ? names.join(" · ") : "Detection prompts not verified.";
}
function detectionRows(frame) {
  return (frame?.detections_2d || []).filter(item=>Number.isFinite(item?.detector_score))
    .slice().sort((a,b)=>b.detector_score-a.detector_score);
}
function renderDetectionMonitor(frame) {
  const monitor=$("detection-monitor");
  monitor.hidden=!$("bbox-2d-overlay").checked;
  if(monitor.hidden) return;
  const thresholds=detectionThresholds(frame),slider=$("detection-preview-cutoff");
  if(detectionPreviewCutoff===null) detectionPreviewCutoff=thresholds.registration;
  slider.disabled=thresholds.registration===null;
  if(detectionPreviewCutoff!==null) slider.value=detectionPreviewCutoff.toFixed(2);
  const label=value=>value===null ? '—' : value.toFixed(2);
  $("detection-preview-value").textContent=label(detectionPreviewCutoff);
  $("detection-thresholds").textContent=`DINO ≥ ${label(thresholds.detector)} · Current register ≥ ${label(thresholds.registration)}`;
  const rows=detectionRows(frame),root=$("detection-list");root.replaceChildren();
  if(!rows.length) {root.append(el("li","No Detections","placeholder"));return;}
  for(const item of rows) {
    const row=el("li",null,`detection-row${detectionPreviewCutoff!==null && item.detector_score<detectionPreviewCutoff?" preview-hidden":""}`);
    row.append(el("i",null,`detection-dot${thresholds.registration!==null && item.detector_score>=thresholds.registration?" registered":""}`));
    row.append(el("span",item.label || "object"));row.append(el("span",item.detector_score.toFixed(2),"score"));root.append(row);
  }
}
function labelLines(label) {
  const words=String(label).split(" "), lines=[""];
  for (const word of words) { const i=lines.length-1; if ((lines[i]+" "+word).length>20 && lines[i]) lines.push(word); else lines[i]+=(lines[i]?" ":"")+word; }
  return lines.slice(0,2).map((line,i)=>line.length>21 ? line.slice(0,19)+"…" : i===1 && lines.length>2 ? line+"…" : line);
}
function renderGraph(sourceGraph) {
  const graph=attributeGraph(sourceGraph);
  const root=$("graph"); root.replaceChildren();
  const showBelief=$("existence-belief").checked;
  const layout=preserveHeldPositions(hierarchicalLayout(graph,root.parentElement.clientWidth,graphOrder,showBelief),graph,graphLayout);
  graphLayout=layout;
  const {width,height,nodeWidth,nodeHeight,points}=layout;
  const defs=svg("defs",{}), marker=svg("marker",{id:"arrow",viewBox:"0 0 10 10",refX:9,refY:5,markerWidth:5,markerHeight:5,orient:"auto-start-reverse"});
  marker.append(svg("path",{d:"M 0 0 L 10 5 L 0 10 z",fill:"#95aaa9"})); defs.append(marker); root.append(defs);
  root.setAttribute("viewBox",`0 0 ${width} ${height}`);
  root.style.width=`${width}px`;
  const highlight=performance.now()-changedAt<8000;
  const edgeLabels=[];
  for (const [index,e] of graph.edges.entries()) {
    const c=points.get(String(e.child)),p=points.get(String(e.parent)); if (!c || !p) continue;
    const down=c.y>p.y,x1=p.x+nodeWidth/2,x2=c.x+nodeWidth/2,y1=p.y+nodeHeight,y2=c.y;
    const mid=(y1+y2)/2;
    const d=down?`M ${x1} ${y1} C ${x1} ${mid}, ${x2} ${mid}, ${x2} ${y2}`:
      `M ${p.x+nodeWidth} ${p.y+20} C ${p.x+nodeWidth+20} ${p.y-22}, ${c.x+nodeWidth+20} ${c.y-22}, ${c.x+nodeWidth} ${c.y+20}`;
    const path=svg("path",{d,id:`edge-${index}`,class:`graph-edge ${e.relation==='held_by'?'held':''} ${highlight && changedEdges.has(edgeKey(e))?"changed":""}`,"marker-end":"url(#arrow)",...(down?{}:{"stroke-dasharray":"4 3"})});
    path.append(svg("title",{},`${e.child} ${e.relation} ${e.parent}`));
    root.append(path);
    const center=path.getPointAtLength(path.getTotalLength()/2);
    edgeLabels.push({center,relation:e.relation});
  }
  // Paint labels after every edge so crossing lines cannot run through the text.
  for(const {center,relation} of edgeLabels) {
    const group=svg("g",{class:"edge-caption",transform:`translate(${center.x},${center.y})`});
    const text=svg("text",{class:"edge-label","text-anchor":"middle","dominant-baseline":"central"},relation);
    group.append(text);root.append(group);
    const box=text.getBBox();
    group.insertBefore(svg("rect",{class:"edge-label-background",x:box.x-5,y:box.y-2,
      width:box.width+10,height:box.height+4,rx:2}),text);
  }
  for (const o of graph.objects) {
    const id=String(o.id),p=points.get(id),lines=labelLines(o.category || id);
    const group=svg("g",{class:`graph-node ${isStructure(o)?"structure":""} ${selected===id?"selected":""} ${highlight && changedIds.has(id)?"changed":""}`,transform:`translate(${p.x},${p.y})`,tabindex:0,role:"button","aria-label":`${o.category || id}, ${id}`});
    const holds=o.displayHolds;
    const heldDetail=holds.map(h=>` · held_by: ${h.parent}`).join('');
    group.append(svg("title",{},`${o.category || id} (${id})${heldDetail}`),svg("rect",{width:nodeWidth,height:nodeHeight,rx:8}));
    lines.forEach((line,i)=>group.append(svg("text",{x:12,y:19+i*15},line)));
    const state=holds.length>1?'held_by: conflict':holds.length?'held_by: gripper':'';
    const metadata=svg("text",{x:12,y:51,class:"sub"});
    metadata.append(svg("tspan",{},shortNodeId(id)));
    if(state) {
      if(shortNodeId(id)) metadata.append(svg("tspan",{}," · "));
      metadata.append(svg("tspan",{class:"node-state held-state"},state));
    }
    group.append(metadata);
    if(showBelief && !isStructure(o) && !o.virtual) {
      const probability=existenceProbability(o);
      group.append(svg("text",{x:12,y:67,class:"belief-value"},`P: ${probability===null?'—':probability.toFixed(2)}`));
      const track=svg("rect",{x:12,y:73,width:nodeWidth-24,height:4,rx:2,class:"belief-track"});
      const fill=svg("rect",{x:12,y:73,height:4,rx:2,class:"belief-fill"});
      if(probability===null) fill.style.display="none";
      const prior=previousBeliefs.get(id) ?? probability ?? 0;
      fill.style.width=`${(nodeWidth-24)*prior}px`;
      const meter=svg("g",{role:"meter","aria-label":`${o.category || id} existence probability`,
        "aria-valuemin":0,"aria-valuemax":1,"aria-valuetext":probability===null?'Unknown':probability.toFixed(2)});
      if(probability!==null) meter.setAttribute("aria-valuenow",probability);
      meter.append(track,fill);group.append(meter);
      requestAnimationFrame(()=>{if(fill.isConnected) fill.style.width=`${(nodeWidth-24)*(probability ?? 0)}px`;});
      if(probability!==null) previousBeliefs.set(id,probability);
      else previousBeliefs.delete(id);
    }
    const choose=()=>{selected=id; renderGraph(sourceGraph); drawOverlay();};
    group.addEventListener("click",choose); group.addEventListener("keydown",e=>{if(e.key==="Enter" || e.key===" "){e.preventDefault();choose();}}); root.append(group);
    if(metadata.getComputedTextLength()>nodeWidth-24) {
      metadata.setAttribute("textLength",nodeWidth-24);
      metadata.setAttribute("lengthAdjust","spacingAndGlyphs");
    }
  }
  $("graph-empty").hidden=graph.objects.length>0; $("graph-count").textContent=`${graph.objects.length} nodes · ${graph.edges.length} edges`;
  for(const id of previousBeliefs.keys()) if(!graph.objects.some(o=>String(o.id)===id)) previousBeliefs.delete(id);
  $("recent-inactive").hidden=!showBelief || !inactiveBeliefs.length;
  $("inactive-beliefs").replaceChildren(...inactiveBeliefs.map(({object,lastKnown})=>{
    const p=existenceProbability(object),row=el("li");
    row.append(el("span",`${object.category || object.id} ${shortNodeId(object.id)}`),
      el("span",`${lastKnown?'Last known · ':''}${p===null?'—':p.toFixed(2)}`,"meta"));
    const meter=el("meter");meter.min=0;meter.max=1;meter.value=p ?? 0;meter.hidden=p===null;
    meter.setAttribute("aria-label",`${object.category || object.id} ${lastKnown?'last known ':''}existence probability`);
    row.append(meter);return row;
  }));
}
function drawOverlay() {
  const canvas=$("overlay-canvas"),ctx=canvas.getContext("2d"),frame=displayedFrame,img=$("rgb"); ctx.clearRect(0,0,canvas.width,canvas.height);
  const ready=overlayAvailability(frame,img.naturalWidth,img.naturalHeight);
  const voxels=$("overlay").checked,detections2d=$("bbox-2d-overlay").checked,boxes=$("bbox-overlay").checked;
  const previewCutoff=detectionPreviewCutoff ?? detectionThresholds(frame).detector;
  const labels=[frame ? "MAPPER RGB" : "LIVE RGB"];
  if(voxels) labels.push(ready.voxels?"Voxels":"Voxels Pending");
  const visibleDetections=detectionRows(frame).filter(item=>previewCutoff===null || item.detector_score>=previewCutoff);
  if(detections2d) labels.push(ready.detections2d?`2D BBox ${visibleDetections.length}/${(frame.detections_2d || []).length}`:"2D BBox Pending · Sync Required");
  if(boxes) labels.push(ready.boxes?`3D BBox ${visibleBoxes(frame).length}`:"BBox Pending · Sync/TF Required");
  $("camera-state").textContent=labels.join(" · ");
  if (!(voxels && ready.voxels) && !(detections2d && ready.detections2d) && !(boxes && ready.boxes)) return;
  canvas.width=img.naturalWidth; canvas.height=img.naturalHeight;
  const box=canvas.parentElement, scale=Math.min(box.clientWidth/canvas.width,box.clientHeight/canvas.height);
  if(!Number.isFinite(scale) || scale<=0) return;
  Object.assign(canvas.style,{width:`${canvas.width*scale}px`,height:`${canvas.height*scale}px`,left:`${(box.clientWidth-canvas.width*scale)/2}px`,top:`${(box.clientHeight-canvas.height*scale)/2}px`});
  if(voxels && ready.voxels) for (const cloud of Object.values(frame.clouds || {})) for (const [i,p] of (cloud.projection || []).entries()) {
    if (!Number.isFinite(p[0]) || !Number.isFinite(p[1])) continue;
    const rgb=(cloud.colors?.[i] || [0,180,155]).slice(0,3).map(v=>Math.max(0,Math.min(255,Number(v)||0)));
    ctx.fillStyle=`rgba(${rgb.join(",")},0.8)`; ctx.fillRect(p[0]-2,p[1]-2,4,4);
  }
  if(detections2d && ready.detections2d) {
    ctx.strokeStyle='#ed35bf';ctx.lineWidth=2/scale;ctx.setLineDash([6/scale,4/scale]);
    for(const detection of frame.detections_2d || []) {
      if(!Number.isFinite(detection.detector_score) || detection.detector_score<previewCutoff) continue;
      const b=detection.bbox_xyxy;
      if(!Array.isArray(b) || b.length!==4 || !b.every(Number.isFinite) || b[2]<=b[0] || b[3]<=b[1]) continue;
      ctx.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1]);
      const label=String(detection.label || "object");
      const fontSize=12/scale,paddingX=4/scale,paddingY=2/scale;
      ctx.font=`600 ${fontSize}px system-ui, sans-serif`;
      const textWidth=ctx.measureText(label).width;
      const labelHeight=fontSize+paddingY*2;
      const labelY=Math.max(0,b[1]-labelHeight);
      ctx.fillStyle='rgba(35, 20, 34, .86)';
      ctx.fillRect(b[0],labelY,textWidth+paddingX*2,labelHeight);
      ctx.fillStyle='#ffffff';ctx.textBaseline='middle';
      ctx.fillText(label,b[0]+paddingX,labelY+labelHeight/2);
    }
    ctx.setLineDash([]);
  }
  if(boxes && ready.boxes) {
    for(const box of visibleBoxes(frame)) {
      const segments=(box.segments || []).filter(s=>s.length===2 && s.every(p=>p.length===2 && p.every(Number.isFinite)));
      if(!segments.length) continue;
      const color=(box.color || [0,210,190]).slice(0,3).map(v=>Math.max(0,Math.min(255,Number(v)||0)));
      ctx.strokeStyle=`rgb(${color.join(",")})`;ctx.lineWidth=(selected===String(box.id)?3:2)/scale;
      ctx.beginPath();for(const [a,b] of segments) {ctx.moveTo(...a);ctx.lineTo(...b);}ctx.stroke();
    }
  }
}
async function updateImage(frame) {
  const synchronizedOverlay=$("overlay").checked || $("bbox-2d-overlay").checked || $("bbox-overlay").checked;
  if (!synchronizedOverlay) {
    const key="live-oak-rgb-stream";
    displayedFrame=null;
    if (frame.live_rgb_revision) lastImageAt=performance.now();
    if (key===imageKey) { drawOverlay(); return; }
    imageRequest+=1;
    imagePending=false;
    imageKey=key;
    const image=$("rgb");
    image.onload=drawOverlay;
    image.src="/stream/live-rgb.mjpg";
    image.hidden=false; $("camera-empty").hidden=true;
    $("frame-label").textContent="LIVE · RGB";
    drawOverlay();
    return;
  }
  const key=frame.frame_coherent ? frame.rgb_url : `latest:${frame.rgb_revision}`;
  if (!key || key===imageKey || imagePending) return;
  const request=++imageRequest;
  imagePending=true;
  try {
    const image=new Image();
    await new Promise((resolve,reject)=>{
      const timer=setTimeout(()=>reject(new Error("image timeout")),4000);
      image.onload=()=>{clearTimeout(timer);resolve();}; image.onerror=()=>{clearTimeout(timer);reject(new Error("image unavailable"));};
      image.src=frame.frame_coherent ? frame.rgb_url : `/image/rgb.jpg?revision=${frame.rgb_revision}`;
    });
    if (request!==imageRequest || frame.mapping_session_id!==payload?.mapping_session_id) return;
    $("rgb").src=image.src; $("rgb").hidden=false; $("camera-empty").hidden=true; displayedFrame=frame; imageKey=key;
    lastImageAt=performance.now();
    $("rgb").onload=drawOverlay;
    $("frame-label").textContent=`FRAME ${frame.frame_index ?? "—"}${frame.frame_coherent?" · SYNC":" · Latest RGB"}`;
    drawOverlay();
  } catch (_) { $("camera-state").textContent="Awaiting RGB · Image May Be Stale"; }
  finally { imagePending=false; }
}
function render(frame) {
  const calibration=startupCalibrationView(frame);
  $("startup-calibration-summary").textContent=calibration.summary;
  $("startup-calibration").classList.toggle('ready',calibration.ready);
  $("startup-calibration-reason").textContent=calibration.reason;
  $("startup-calibration-objects").replaceChildren(...calibration.rows.map(row=>el('li',row)));
  const epoch=frame.mapping_session_id || "legacy";
  if (session!==epoch) {session=epoch;previousGraph=null;changes=[];changedIds.clear();changedEdges.clear();selected=null;graphOrder.clear();graphLayout=null;imageKey=null;displayedFrame=null;detectionPreviewCutoff=null;existenceHistory=new ExistenceHistory();inactiveBeliefs=[];previousBeliefs.clear();drawOverlay();}
  inactiveBeliefs=existenceHistory.update(frame.objects || [],performance.now());
  const key=`${epoch}:${frame.source_frame_stamp_ns ?? frame.frame_index}`;
  if (key!==lastFrameKey) {lastFrameKey=key;lastFrameAt=performance.now();}
  const graph=visibleGraph(frame),delta=graphChanges(previousGraph,graph);
  if(delta.length){changes=[...delta,...changes].slice(0,6);changedAt=performance.now();changedIds=new Set(delta.map(c=>c.id));changedEdges=new Set(delta.map(c=>c.edge));}
  previousGraph=graph;
  $("scene-changes").replaceChildren(...(changes.length?changes.map(c=>el("li",c.text)):[el("li","No Changes","placeholder")]));
  renderDetectionMonitor(frame);
  renderVocabulary(); renderGraph(graph); connectionState(); updateImage(frame);
}
$("overlay").onchange=()=>updateImage(payload); $("bbox-2d-overlay").onchange=()=>{renderDetectionMonitor(payload);updateImage(payload);}; $("bbox-overlay").onchange=()=>updateImage(payload);
$("existence-belief").onchange=()=>{
  try {localStorage.setItem("pvsg-existence-belief",String($("existence-belief").checked));} catch (_) {}
  previousBeliefs.clear();
  if(payload) renderGraph(visibleGraph(payload));
};
$("detection-preview-cutoff").oninput=event=>{detectionPreviewCutoff=Number(event.target.value);renderDetectionMonitor(payload);drawOverlay();}; window.addEventListener("resize",drawOverlay);
new ResizeObserver(drawOverlay).observe($("rgb").parentElement);
async function poll() {
  try {
    const response=await fetch("/api/state",{cache:"no-store",signal:AbortSignal.timeout(4000)});
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    payload=await response.json(); connected=true; render(payload);
  } catch (_) {connected=false;connectionState();}
  setTimeout(poll,500);
}
poll();
document.getElementById("fullscreen").addEventListener("click", async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch (_) { document.getElementById("request-error").textContent = "브라우저 전체 화면을 사용할 수 없습니다."; }
});

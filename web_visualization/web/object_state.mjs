// API scene_graph_active is authoritative. Fallback supports older recordings.
export function graphObjectIsDeleted(object) {
  if (object.fixed_identity || ['structural','stateful_structural'].includes(object.role)) return false;
  if (object.geometry_lifecycle === 'retired' || object.archived) return true;
  if (typeof object.scene_graph_active === 'boolean') return !object.scene_graph_active;
  if (object.existence_probability != null) return !(Number(object.existence_probability) >= .7);
  if (object.existence_log_odds != null) return !(Number(object.existence_log_odds) >= Math.log(.7/.3));
  return false;
}

export function beliefState(object) {
  if (object.role === 'structural') return {className:'structural',label:'구조물 · 고정 기준',color:'#94a3b8'};
  if (object.role === 'stateful_structural') return {className:'stateful',label:'구조물 · 상태 갱신',color:'#38bdf8'};
  if (graphObjectIsDeleted(object)) return {className:'inactive',label:'INACTIVE · 신그래프 제외',color:'#ef4444'};
  return {className:'active',label:'ACTIVE · 현재 사용',color:'#22c55e'};
}

// Only current-frame posterior update results are deletion evidence. Coarse
// depth classification counts and cached last-measurement fields are not votes.
export function absenceEvidence(object) {
  const update = object.empirical_voxel_update;
  if (!update) return {available:false, absent:null, reference:null, fraction:null, delta:null, gated:false};
  return {
    available:true,
    absent:Number(update.absent_voxel_count),
    reference:Number(update.reference_voxel_count),
    fraction:Number(update.absent_fraction),
    delta:Number(update.object_log_odds_evidence),
    gated:Boolean(update.object_evidence_gated),
  };
}

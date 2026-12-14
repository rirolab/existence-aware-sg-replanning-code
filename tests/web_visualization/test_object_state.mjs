import test from 'node:test';
import assert from 'node:assert/strict';
import {graphObjectIsDeleted,beliefState,absenceEvidence} from '../../web_visualization/web/object_state.mjs';
import {visibleGraph,visibleBoxes} from '../../web_visualization/web/scene_graph_model.mjs';

test('retired state blocks stale high probability and box',()=>{
  const object={id:'onion',geometry_lifecycle:'retired',scene_graph_active:true,existence_probability:.99};
  const payload={objects:[object],bbox_projection:[{id:'onion'}]};
  assert.equal(graphObjectIsDeleted(object),true);
  assert.equal(beliefState(object).className,'inactive');
  assert.deepEqual(visibleGraph(payload),{objects:[],edges:[]});
  assert.deepEqual(visibleBoxes(payload),[]);
});

test('missing current evaluation never uses stale evidence or coarse depth counts',()=>{
  const object={empirical_object_log_odds_evidence:-.8,
    unassociated_voxel_evaluation:{absent_voxel_count:20,evidence_eligible_voxel_count:20}};
  assert.equal(absenceEvidence(object).available,false);
  assert.equal(absenceEvidence(object).fraction,null);
  for(const delta of [0,-.5]) {
    object.empirical_voxel_update={absent_voxel_count:13,reference_voxel_count:32,
      absent_fraction:13/32,object_log_odds_evidence:delta,object_evidence_gated:delta===0};
    assert.equal(absenceEvidence(object).fraction,13/32);
    assert.equal(absenceEvidence(object).delta,delta);
  }
});

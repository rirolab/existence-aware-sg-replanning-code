import test from 'node:test';
import assert from 'node:assert/strict';
import {ExistenceHistory,existenceProbability,hierarchicalLayout,visibleGraph} from '../../web_visualization/web/scene_graph_model.mjs';
const object=(p,active=true)=>({id:'potato_1',category:'yellow potato',existence_probability:p,scene_graph_active:active});

test('belief is read-only, rejects missing/invalid values, excludes fixed and virtual nodes',()=>{
  assert.equal(existenceProbability(object(.98)),.98);
  assert.equal(existenceProbability(object(0)),0);
  for(const p of [null,undefined,NaN,Infinity,-.1,1.1,'0.5']) assert.equal(existenceProbability(object(p)),null);
  for(const extra of [{fixed_identity:true},{role:'structural'},{role:'stateful_structural'},{virtual:true}])
    assert.equal(existenceProbability({...object(1),...extra}),null);
});
test('inactive history expires without renewal; reactivation and missing rows use actual probabilities',()=>{
  const history=new ExistenceHistory(30000);
  assert.deepEqual(history.update([object(.98)],0),[]);
  let rows=history.update([object(.62,false)],1000);
  assert.equal(rows.length,1);assert.equal(rows[0].object.existence_probability,.62);
  rows=history.update([object(.4,false)],2000);
  assert.equal(rows[0].since,1000);assert.equal(rows[0].object.existence_probability,.4);
  assert.deepEqual(history.update([object(.4,false)],31000),[]);
  assert.deepEqual(history.update([object(.4,false)],32000),[]);
  history.update([object(.9)],33000);
  rows=history.update([],34000);
  assert.equal(rows[0].lastKnown,true);assert.equal(rows[0].object.existence_probability,.9);
  assert.deepEqual(history.update([object(.95)],35000),[]);
  assert.deepEqual(new ExistenceHistory().update([object(.4,false)],0),[]);
});
test('toggle layout retains original compact height when off and does not change source/edges',()=>{
  const frame={objects:[object(.98),{id:'counter_1',category:'countertop',fixed_identity:true}],
    edges:[{child:'potato_1',parent:'counter_1',relation:'on'}]};
  const before=structuredClone(frame),graph=visibleGraph(frame);
  assert.equal(hierarchicalLayout(graph,560,new Map(),false).nodeHeight,62);
  const layout=hierarchicalLayout(graph,560,new Map(),true);
  assert.equal(layout.nodeHeight,84);
  assert.ok(layout.points.get('potato_1').y-layout.points.get('counter_1').y>84);
  assert.deepEqual(frame,before);
});

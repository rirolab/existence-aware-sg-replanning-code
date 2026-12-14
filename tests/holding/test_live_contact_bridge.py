from probabilistic_voxel_sg.holding.live_bridge import LiveContactBridge, apply_held_relation
from probabilistic_voxel_sg.holding.accumulating_belief import AccumulatingConfig


def test_accumulated_belief_opens_pose_gate_locks_and_releases():
    bridge = LiveContactBridge(accumulating_config=AccumulatingConfig(carry_rate=2.5))
    for i in range(12):
        stamp = int((i+1)*.5e9)
        bridge.observe_motion(stamp, {'active_event_id':'a', 'motion_state':'SETTLED'})
        candidate = dict(object_id='bowl', label='green bowl', grasp_geometry=dict(
            available=True, object_world_m=[i*.02,0,0], wrist_world_m=[i*.02,0,0],
            object_wrist_m=[0,0,.1], jaw_overlap_ratio=0))
        r = bridge.observe_candidates(stamp, [candidate])
    assert r['held_object_id'] == r['confirmed_object_id'] == 'bowl'
    assert r['pose_update_gate_open'] and r['held_object_label'] == 'green bowl'
    assert r['held_probability'] >= .8
    # Missing images are not release; low belief does not switch the locked ID.
    r = bridge.observe_candidates(stamp+int(10e9), [])
    assert r['held_object_id'] == 'bowl' and r['pose_update_gate_open']
    stamp += int(11e9)
    bridge.observe_motion(stamp, {'active_event_id':None, 'motion_state':'IDLE'})
    r = bridge.observe_candidates(stamp, [])
    assert r['release_settled_object_id'] == 'bowl'
    assert r['held_object_id'] is None and not r['pose_update_gate_open']
    assert bridge.observe_candidates(stamp+1, [])['release_settled_object_id'] is None


def test_future_joint_state_is_not_used_for_an_older_frame():
    bridge=LiveContactBridge()
    bridge.observe_motion(100, {'active_event_id':'a','motion_state':'CLOSING'})
    bridge.observe_motion(300, {'active_event_id':None,'motion_state':'IDLE'})
    assert bridge.observe_candidates(200, [])['active_event_id']=='a'
    assert bridge.observe_candidates(400, [])['active_event_id'] is None


def test_held_and_release_pending_do_not_restore_old_spatial_edges():
    edges=[{'child':'pot','parent':'table','relation':'on'},
           {'child':'bowl','parent':'table','relation':'on'}]
    held=apply_held_relation(edges,'pot','gripper',.8)
    assert held[-1]['relation']=='held_by' and len(held)==2
    assert apply_held_relation(edges,None,'gripper',0,pending=['pot'])==[edges[1]]
    assert len(edges)==2

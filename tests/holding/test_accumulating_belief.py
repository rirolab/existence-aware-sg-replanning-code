from probabilistic_voxel_sg.holding.accumulating_belief import AccumulatingHoldingEvaluator, AccumulatingConfig


def test_proximity_ablation_only_changes_contact_credit():
    on=AccumulatingHoldingEvaluator()
    off=AccumulatingHoldingEvaluator(AccumulatingConfig(use_surface_proximity=False))
    for i in range(3):
        f=frame(i*.5,i*.02)
        f['candidates'][0]['grasp_geometry']['inner_finger_surface_distance_m']=.005
        a=on.observe_frame(f)['candidates'][0]
        b=off.observe_frame(f)['candidates'][0]
    assert a['contact']==.75 and b['contact']==0
    assert a['carry_delta']==b['carry_delta']
    assert a['negative_delta']==b['negative_delta']
    assert a['held_probability']>b['held_probability']
    assert abs(a['positive_delta']-a['contact_delta']-a['carry_delta'])<1e-12


def frame(t, x, *, moving=True, jaw=0., available=True, episode='a'):
    return dict(frame_stamp_ns=int(t*1e9), gate=dict(active_event_id=episode,motion_state='SETTLED'),
        candidates=[dict(object_id='bowl',label='bowl',grasp_geometry=dict(available=available,
            object_world_m=[x if moving else 0,0,0],wrist_world_m=[x,0,0],
            object_wrist_m=[0 if moving else -x,0,.1],jaw_overlap_ratio=jaw))])


def test_carry_alone_accumulates_and_missing_is_not_negative_evidence():
    e=AccumulatingHoldingEvaluator()
    values=[]
    for i in range(12):
        r=e.observe_frame(frame(i*.5,i*.02))
        values.append(r['candidates'][0]['held_probability'])
    assert values[-1]>values[1] and r['confirmed_object_id']=='bowl'
    missing=e.observe_frame(frame(6,.24,available=False))['candidates'][0]
    assert missing['negative_delta']==0 and not missing['observation_available']
    assert missing['held_probability']<values[-1]


def test_stationary_object_loses_confidence_even_with_projected_overlap():
    e=AccumulatingHoldingEvaluator()
    for i in range(12):
        r=e.observe_frame(frame(i*.5,i*.02,moving=False,jaw=1))
    assert r['confirmed_object_id'] is None
    assert r['candidates'][0]['negative_delta']>r['candidates'][0]['positive_delta']


def test_duplicate_gap_and_release():
    e=AccumulatingHoldingEvaluator()
    first=e.observe_frame(frame(1,0))
    assert e.observe_frame(frame(1,.5)) is first
    assert e.observe_frame(frame(.5,.5)) is first
    gap=e.observe_frame(frame(10,.5))['candidates'][0]
    assert gap['positive_delta']==gap['negative_delta']==0
    assert e.observe_frame(frame(11,.5,episode=None))['candidates']==[]


def test_no_relaxation_preserves_missing_and_still_but_keeps_negative_evidence():
    e=AccumulatingHoldingEvaluator(AccumulatingConfig(enable_relaxation=False))
    for i in range(3):
        r=e.observe_frame(frame(i*.5,i*.02))
    score=r['candidates'][0]['held_probability']
    r=e.observe_frame(frame(10,.04,available=False))
    assert r['candidates'][0]['held_probability']==score
    assert r['candidates'][0]['relaxation_delta']==0
    e.observe_frame(frame(10.5,.04))  # gap breaks movement comparison
    r=e.observe_frame(frame(11,.04))
    assert r['candidates'][0]['held_probability']==score
    f=frame(11.5,.06)
    f['candidates'][0]['grasp_geometry']['object_world_m']=[.04,0,0]
    r=e.observe_frame(f)
    assert r['candidates'][0]['negative_delta']>0
    assert r['candidates'][0]['held_probability']<score
    assert e.observe_frame(frame(12,.06,episode=None))['candidates']==[]


def test_static_scene_does_not_accumulate_to_confirmation():
    e=AccumulatingHoldingEvaluator()
    for i in range(100):
        r=e.observe_frame(frame(i*.5,0,jaw=1))
    assert r['confirmed_object_id'] is None


def test_separating_ablation_preserves_carry_and_left_behind():
    on = AccumulatingHoldingEvaluator()
    off = AccumulatingHoldingEvaluator(AccumulatingConfig(use_separating_evidence=False))
    for i in range(3):
        f = frame(i*.5, i*.02)
        f['candidates'][0]['grasp_geometry']['object_wrist_m'] = [0,0,.1+i*.01]
        a = on.observe_frame(f)['candidates'][0]
        b = off.observe_frame(f)['candidates'][0]
    assert a['carry_delta'] == b['carry_delta']
    assert a['negative_delta'] > 0 and b['negative_delta'] == 0
    for i in range(3,5):
        b = off.observe_frame(frame(i*.5, i*.02, moving=False))['candidates'][0]
    assert b['left_behind'] > 0 and b['negative_delta'] > 0

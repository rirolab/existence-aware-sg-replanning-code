from probabilistic_voxel_sg.holding.accumulating_belief import AccumulatingConfig, AccumulatingHoldingEvaluator


def frame(t, x, *, jaw=0., episode='a', relative=0., available=True):
    return dict(frame_stamp_ns=int(t*1e9),gate=dict(active_event_id=episode,motion_state='SETTLED'),
        candidates=[dict(object_id='obj',grasp_geometry=dict(available=available,
            object_world_m=[x,0,0],wrist_world_m=[t*.04,0,0],
            object_wrist_m=[relative,0,.1],jaw_overlap_ratio=jaw))])


def evaluator():
    return AccumulatingHoldingEvaluator(AccumulatingConfig(candidate_motion_mode=True,carry_rate=5))


def test_admitted_object_keeps_motion_credit_after_contact_disappears():
    e=evaluator()
    e.observe_frame(frame(0,0,jaw=.2,episode=None))
    for i in range(1,10):
        f=frame(i*.5,i*.02,jaw=0,relative=(-1)**i*.2)
        if i == 1:
            f['gate']['motion_state']='CLOSING'
        r=e.observe_frame(f)
    assert r['held_object_id']=='obj'
    assert r['candidates'][0]['carry']>0
    assert r['candidates'][0]['contact_delta']==0
    assert not r['candidates'][0]['current_candidate_support']


def test_current_map_support_allows_motion_credit_after_admission():
    e=evaluator()
    for i in range(4):
        f=frame(i*.5,i*.02)
        f['candidates'][0]['map_projection']=dict(available=True,jaw_overlap_ratio=.5)
        r=e.observe_frame(f)
    assert r['held_object_id']=='obj'
    assert r['candidates'][0]['carry']>0


def test_moving_non_candidate_cannot_confirm_or_enter_late():
    e=evaluator()
    for i in range(20):
        r=e.observe_frame(frame(i*.5,i*.02,jaw=.2 if i>10 else 0))
    assert r['held_object_id'] is None
    assert not r['candidates'][0]['candidate_admitted']


def test_isolated_position_spike_is_downweighted_and_cannot_confirm():
    e=evaluator()
    for i,x in enumerate([0,0,.3,0,0]):
        r=e.observe_frame(frame(i*.5,x,jaw=.2))
        assert r['candidates'][0].get('carry',0)<.1
        assert r['held_object_id'] is None


def test_gap_breaks_motion_chain_and_missing_is_not_negative():
    e=evaluator()
    e.observe_frame(frame(0,0,jaw=.2))
    e.observe_frame(frame(.5,.02))
    r=e.observe_frame(frame(1,.04,available=False))
    assert r['candidates'][0]['negative_delta']==0
    r=e.observe_frame(frame(3,.1))
    assert r['candidates'][0]['positive_delta']==0
    r=e.observe_frame(frame(3.5,.12))
    assert r['candidates'][0]['carry']>0


def test_object_and_robot_turning_together_keep_motion_credit():
    e=evaluator()
    for i, position in enumerate(([0,0,0],[.02,0,0],[.02,.02,0],[.02,0,0])):
        f=frame(i*.5,0,jaw=.2 if i==0 else 0)
        f['candidates'][0]['grasp_geometry'].update(
            object_world_m=position,wrist_world_m=position)
        r=e.observe_frame(f)
        if i:
            assert abs(r['candidates'][0]['carry']-1)<1e-10


def test_opposite_object_and_robot_displacement_get_no_carry():
    e=evaluator()
    for i in range(4):
        r=e.observe_frame(frame(i*.5,-i*.02,jaw=.2 if i==0 else 0))
        assert r['candidates'][0].get('carry',0)==0
    assert r['held_object_id'] is None


def test_release_discards_previous_candidate_membership():
    e=evaluator()
    e.observe_frame(frame(0,0,jaw=.2))
    e.observe_frame(frame(.5,.02,episode=None))
    r=e.observe_frame(frame(1,.04,episode='b'))
    assert not r['candidates'][0]['candidate_admitted']


def test_distance_admits_without_contact_score_but_allows_observed_motion():
    e=evaluator()
    for i in range(3):
        f=frame(i*.5,i*.02)
        f['candidates'][0]['grasp_geometry']['inner_finger_surface_distance_m']=.10
        r=e.observe_frame(f)
    c=r['candidates'][0]
    assert c['candidate_admitted']
    assert c['contact']==0 and c['contact_delta']==0
    assert not c['current_motion_support'] and c['carry']>0


def test_stationary_candidate_gets_no_carry_when_robot_moves_away():
    e=evaluator()
    e.observe_frame(frame(0,0,jaw=.2))
    for i in range(1,8):
        r=e.observe_frame(frame(i*.5,0))
    c=r['candidates'][0]
    assert c['candidate_admitted'] and c['carry']==0
    assert c['negative_delta']>0
    assert r['held_object_id'] is None


def test_distance_outside_bound_or_missing_does_not_admit():
    for distance in [.1001, None, float('nan'), -1]:
        e=evaluator()
        f=frame(0,0)
        f['candidates'][0]['grasp_geometry']['inner_finger_surface_distance_m']=distance
        assert not e.observe_frame(f)['candidates'][0]['candidate_admitted']


def test_reclosing_reopens_candidate_window_without_new_attempt():
    e=AccumulatingHoldingEvaluator(AccumulatingConfig(candidate_motion_mode=True,
        reopen_candidates_on_reclose=True,carry_rate=5))
    e.observe_frame(frame(0,0))
    f=frame(5,.1)
    f['gate']['motion_state']='OPENING'
    e.observe_frame(f)
    f=frame(5.5,.12,jaw=.2)
    f['gate']['motion_state']='CLOSING'
    r=e.observe_frame(f)
    assert r['episode_id']=='a' and r['release_settled_object_id'] is None
    assert r['candidates'][0]['candidate_admitted']


def test_map_only_finger_support_is_weak_positive_evidence_for_admitted_candidate():
    e=evaluator()
    for i in range(10):
        f=frame(i*.5,i*.02,available=False)
        f['candidates'][0]['map_projection']=dict(
            available=True, jaw_overlap_ratio=0., finger_overlap_ratio=.029,
        )
        r=e.observe_frame(f)
    assert 'obj' in e.admitted
    candidate=r['candidates'][0]
    assert r['held_object_id'] is None
    assert candidate['map_contact'] > 0 and candidate['map_contact_delta'] > 0
    assert candidate['held_probability'] > .10


def test_opening_only_caches_oak_candidate_without_held_probability():
    e=evaluator()
    opening=frame(0,0,episode=None)
    opening['gate']['motion_state']='OPENING'
    opening['candidates'][0]['oak']=dict(gripper_overlap_ratio=.2)
    r=e.observe_frame(opening)
    assert r['candidates']==[] and e.candidate_seen['obj']==0

    closing=frame(.5,0,jaw=.2)
    closing['gate']['motion_state']='CLOSING'
    r=e.observe_frame(closing)
    assert r['candidates'][0]['candidate_admitted']


def test_opening_pauses_belief_and_reclose_preserves_same_attempt():
    e=evaluator()
    for i in range(4):
        e.observe_frame(frame(i*.5,i*.02,jaw=.2))
    assert e.result['held_object_id']=='obj'
    probability=e.result['candidates'][0]['held_probability']
    opening=frame(2,.08,jaw=.2)
    opening['gate']['motion_state']='OPENING'
    r=e.observe_frame(opening)
    assert r['held_object_id'] is None
    assert r['candidates'][0]['held_probability']==probability
    assert r['suspended_object_id']=='obj'
    opening['frame_stamp_ns']=int(10e9)
    r=e.observe_frame(opening)
    assert r['candidates'][0]['held_probability']==probability
    closing=frame(10.5,.42,jaw=.2)
    closing['gate']['motion_state']='CLOSING'
    r=e.observe_frame(closing)
    assert r['held_object_id'] is None
    assert r['candidates'][0]['held_probability']==probability
    assert r['candidates'][0]['positive_delta']==0
    r=e.observe_frame(frame(11,.44,jaw=.2))
    assert r['held_object_id']=='obj'
    idle=frame(11.5,.46,episode=None)
    idle['gate']['motion_state']='IDLE'
    idle['candidates']=[]
    r=e.observe_frame(idle)
    assert r['candidates']==[] and not e.admitted
    assert r['release_settled_object_id']=='obj'
    assert r['suspended_object_id'] is None

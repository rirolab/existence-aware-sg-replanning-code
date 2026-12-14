from probabilistic_voxel_sg.holding.contact_belief import ContactHoldingEvaluator


def frame(t, x, *, moving=True, episode='a', jaw=1.):
    return {'frame_stamp_ns': int(t*1e9), 'gate': {'active_event_id': episode, 'motion_state':'SETTLED'},
        'candidates':[{'object_id':'potato','label':'potato','grasp_geometry':{
            'available':True,'object_world_m':[x if moving else 0,0,0],
            'wrist_world_m':[x,0,0],'object_wrist_m':[0 if moving else -x,0,.1],
            'jaw_overlap_ratio':jaw}}]}


def test_static_does_not_confirm_and_carried_object_does():
    e=ContactHoldingEvaluator()
    e.observe_frame(frame(1,0))
    assert e.observe_frame(frame(1.5,0))['confirmed_object_id'] is None
    assert e.observe_frame(frame(2,.03))['confirmed_object_id']=='potato'
    assert e.observe_frame(frame(2.5,.04,episode=None))['release_settled_object_id']=='potato'


def test_stationary_object_and_no_jaw_cannot_confirm():
    for moving,jaw in [(False,1.),(True,0.)]:
        e=ContactHoldingEvaluator();e.observe_frame(frame(1,0,moving=moving,jaw=jaw))
        assert e.observe_frame(frame(2,.04,moving=moving,jaw=jaw))['confirmed_object_id'] is None


def test_repeated_or_out_of_order_frames_are_not_new_evidence():
    e=ContactHoldingEvaluator();first=e.observe_frame(frame(1,0))
    assert e.observe_frame(frame(1,.05)) is first
    assert e.observe_frame(frame(.5,.05)) is first

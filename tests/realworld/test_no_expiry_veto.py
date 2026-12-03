import json
from types import SimpleNamespace
import numpy as np
import pytest
from gene_agent.realworld.perception import load_observed_scene
from gene_agent.realworld.checks import bind_check_to_scene
from gene_agent.skills.contracts import CheckResult

@pytest.mark.parametrize('stamp',[1.,2000000.])
def test_camera_age_and_future_clock_do_not_veto(tmp_path,stamp):
    camera={'right_extrinsic_matrix':np.eye(4).tolist(),'frame_number':7,'timestamp_ms':stamp}
    p=tmp_path/'camera/camera_parameters_0.json';p.parent.mkdir();p.write_text(json.dumps(camera))
    p=tmp_path/'objs/Bowl/Bowl_0/pose.json';p.parent.mkdir(parents=True)
    p.write_text(json.dumps({'camera_parameters_0':[np.eye(4).tolist()],
        '_capture':{'camera_id':'0','frame_number':7,'timestamp_ms':stamp}}))
    result=load_observed_scene(tmp_path,side='right',object_ids=['Bowl/Bowl_0'],
        max_age_s=.001,now_ms=1000000.,require_matched_frame=True)
    assert result.timestamp_ms==stamp and result.pose_frame_verified

def test_check_binding_keeps_original_frame_without_age_gate():
    scene={'snapshot':{'snapshot_sha256':'same'},'provenance':{'source_frame_number':9}}
    result=bind_check_to_scene(scene,CheckResult('pass','observed',
        {'collision_snapshot_sha256':'same','source_frame_number':2},'retained'))
    assert result.passed and result.evidence['source_frame_number']==2

def test_pika_old_valid_width_is_not_rejected():
    from gene_agent.realworld.devices.grippers.pika.adapter import PikaGripperAdapter
    sdk=SimpleNamespace(is_connected=True,last_motor_update=0.,get_gripper_distance=lambda:40.)
    assert PikaGripperAdapter(sdk).read_width_m()==pytest.approx(.04)


def test_sdk_recheck_sample_is_not_rejected_by_age():
    from gene_agent.realworld.runtime import RealWorldRuntime
    runtime=object.__new__(RealWorldRuntime)
    runtime.robot=SimpleNamespace(group='right')
    sample={'group':'right','started_monotonic_s':0.,'joint_positions_rad':[0.]*7}
    assert runtime._sample_from_recheck({'evidence':{'robot_sample':sample}}) is sample

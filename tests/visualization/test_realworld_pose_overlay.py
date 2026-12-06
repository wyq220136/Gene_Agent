import json
import mujoco
import numpy as np
import pytest
from gene_agent.visualization.realworld_pose_overlay import pose_overlay_geometry


def test_saved_mesh_moves_once_without_modifying_robot_state(tmp_path):
    model=mujoco.MjModel.from_xml_string('<mujoco><asset><mesh name="shape" vertex="0 0 0 .1 0 0 0 .1 0 0 0 .1" face="0 2 1 0 1 3 0 3 2 1 2 3"/></asset><worldbody><body name="microwave" pos=".3 .4 .1"><geom type="mesh" mesh="shape" group="2"/></body></worldbody></mujoco>')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    real=np.eye(4);real[:3,3]=[.3,.4,.1]
    target=real.copy();target[:3,3]+=[-.08,-.06,.001]
    path=tmp_path/'placement.json';path.write_text(json.dumps({'initial_poses_world':{'microwave':target.tolist()}}))
    scene={'scene_metadata':{'world_frame':'right_sdk_base'},'provenance':{'aligned_object_poses_world':{'Microwave/Microwave_0':real.tolist()}}}
    before=data.qpos.copy()
    vertices,faces,info=pose_overlay_geometry(scene,model,data,path)
    np.testing.assert_allclose(info['sim_minus_real_m'],[-.08,-.06,.001])
    assert len(vertices)==4 and len(faces)==4
    np.testing.assert_allclose(vertices.mean(0),target[:3,3]+[.025,.025,.025],atol=1e-6)
    np.testing.assert_array_equal(data.qpos,before)
    scene['scene_metadata']['world_frame']='unknown'
    with pytest.raises(ValueError,match='right_sdk_base'):pose_overlay_geometry(scene,model,data,path)

"""持碗代理的几何覆盖和阶段交接。仅使用离线场景。"""
import itertools
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from gene_agent.realworld.microwave.attachment import prepare_observed_bowl_attachment
from gene_agent.realworld.microwave.plan_only_world import PlanOnlyWorld
from gene_agent.tasks.policies.microwave_task.planning.bowl_proxy import bowl_attachment_spheres
from test_microwave_plan_only import observed_scene


def profile():
    path = Path(__file__).resolve().parents[2] / "data/task_1/skills/skill_profiles.json"
    return json.loads(path.read_text(encoding="utf-8"))["pick_bowl_attachment_proxy"]


@pytest.mark.parametrize("stage", ["lift", "insert"])
def test_wall_and_foot_coverage(observed_scene, stage):
    model = mujoco.MjModel.from_xml_path(observed_scene["scene_xml_path"])
    spheres = bowl_attachment_spheres(model, profile(), stage=stage)
    assert spheres.shape == (209, 4)
    assert np.isfinite(spheres).all() and (spheres[:, 3] > 0).all()
    # 独立计算所有碗壁盒的八个角，不假定球与 geom 列表的排列顺序。
    points = []
    for i in range(model.ngeom):
        geom = model.geom(i)
        if not geom.name.startswith("bowl_wall_"):
            continue
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, geom.quat)
        corners = np.array(list(itertools.product([-1, 1], repeat=3))) * geom.size
        points.extend(geom.pos + corners @ rotation.reshape(3, 3).T)
    assert len(points) == 128 * 8
    rim = np.max(np.array(points)[:, 1])
    top = np.max(spheres[:, 1] + spheres[:, 3])
    assert rim <= top <= rim + .004
    bottom = model.geom("bowl_bottom")
    radius, half = bottom.size[:2]
    plane = bottom.pos[1] - half
    low = np.min(spheres[:, 1] - spheres[:, 3])
    if stage == "lift":
        assert plane < low < plane + half
    else:
        assert plane - .002 < low <= plane
    angles = np.arange(192) * (2 * np.pi / 192)
    for y in (bottom.pos[1] if stage == "lift" else plane, bottom.pos[1] + half):
        for r in np.linspace(0, radius, 17):
            points.extend(np.column_stack((r * np.cos(angles), np.full_like(angles, y), r * np.sin(angles))))
    for chunk in np.array_split(points, 32):
        distances = np.linalg.norm(chunk[:, None] - spheres[None, :, :3], axis=2)
        assert np.max(np.min(distances - spheres[:, 3], axis=1)) < 1e-9


def test_grasp_and_insert_world_spheres_follow_bowl_pose(observed_scene, tmp_path):
    world = PlanOnlyWorld(observed_scene, tmp_path / "plan", max_start_error_rad=.03)
    world.event("attach", attach=True)
    scene = world.scene()
    pose = np.asarray(scene["provenance"]["aligned_object_poses_world"]["Bowl/Bowl_0"])
    for stage in ("lift", "insert"):
        record = prepare_observed_bowl_attachment(scene, world.hold_report("candidate"),
            output_dir=tmp_path / stage, stage=stage)
        assert record["proxy_stage"] == stage
        local = bowl_attachment_spheres(world.model, profile(), stage=stage)
        expected = local[:, :3] @ pose[:3, :3].T + pose[:3, 3]
        actual = np.array(record["spheres_world_m"])
        np.testing.assert_allclose(actual[:, :3], expected, atol=1e-9)
        np.testing.assert_allclose(actual[:, 3], local[:, 3])
        tool = np.asarray(record["spheres_tool_m"])
        transform = np.asarray(record["T_world_tool"])
        np.testing.assert_allclose(tool[:, :3] @ transform[:3, :3].T + transform[:3, 3], expected, atol=1e-9)

"""将保存的仿真微波炉位姿叠加到真机SDK基座点云；不拟合、不规划。"""
import json
from pathlib import Path
import numpy as np
import mujoco
from gene_agent.visualization.pick_bowl.scene import _compiled_mesh, _geom_pose


def pose_overlay_geometry(scene, model, data, placement_path):
    placement=json.loads(Path(placement_path).read_text(encoding='utf-8'))
    frame=scene.get('scene_metadata',{}).get('world_frame') or scene.get('snapshot',{}).get('world_frame')
    if frame!='right_sdk_base':
        raise ValueError('对比摆位要求已核对的right_sdk_base坐标系，拒绝猜测对齐')
    real=np.asarray(scene['provenance']['aligned_object_poses_world']['Microwave/Microwave_0'],float)
    target=np.asarray(placement['initial_poses_world']['microwave'],float)
    if real.shape!=(4,4) or target.shape!=(4,4) or not np.isfinite([real,target]).all():
        raise ValueError('微波炉位姿必须为有限4x4矩阵')
    root=model.body('microwave').id
    actual=np.eye(4);actual[:3,:3]=data.body(root).xmat.reshape(3,3);actual[:3,3]=data.body(root).xpos
    if not np.allclose(actual,real,atol=1e-6):
        raise ValueError('模型与记录的柜体原点不一致，拒绝重复应用变换')
    transform=target@np.linalg.inv(real);vertices=[];faces=[];offset=0
    for g in range(model.ngeom):
        b=int(model.geom_bodyid[g])
        while b and b!=root:b=int(model.body_parentid[b])
        if b!=root or int(model.geom_group[g])==3 or model.geom_rgba[g,3]<=0:continue
        if int(model.geom_type[g])!=int(mujoco.mjtGeom.mjGEOM_MESH):continue
        mesh=_compiled_mesh(model,g);mesh.apply_transform(_geom_pose(data,g));mesh.apply_transform(transform)
        vertices.append(np.asarray(mesh.vertices));faces.append(np.asarray(mesh.faces)+offset);offset+=len(mesh.vertices)
    if not vertices:raise ValueError('没有保存的微波炉视觉mesh，不用包围盒冒充')
    delta=target[:3,3]-real[:3,3]
    angle=float(np.degrees(np.arccos(np.clip((np.trace(real[:3,:3].T@target[:3,:3])-1)/2,-1,1))))
    info=dict(source=str(placement_path),real_xyz_m=real[:3,3].tolist(),sim_xyz_m=target[:3,3].tolist(),
        sim_minus_real_m=delta.tolist(),position_distance_m=float(np.linalg.norm(delta)),rotation_difference_deg=angle)
    return np.concatenate(vertices).astype(np.float32),np.concatenate(faces).astype(np.uint32),info


def add_pose_overlay(server, scene, model, data, placement_path):
    vertices,faces,info=pose_overlay_geometry(scene,model,data,placement_path)
    handle=server.scene.add_mesh_simple('/simulation_pose_overlay/microwave',vertices,faces,
        color=(0,215,255),opacity=.35,side='double')
    with server.gui.add_folder('仿真成功摆位 · 蓝色模型叠加'):
        center=np.asarray(info['real_xyz_m'])
        camera_position=center+[-.75,.65,.65]
        camera_target=center+[-.15,-.05,-.10]
        view=server.gui.add_button('摆位对比视角')
        @view.on_click
        def _(event):
            for client in server.get_clients().values():
                client.camera.position=camera_position
                client.camera.look_at=camera_target
                client.camera.up_direction=(0.,0.,1.)
                client.camera.fov=.85
        visible=server.gui.add_checkbox('显示蓝色仿真微波炉',initial_value=True)
        opacity=server.gui.add_slider('蓝色模型透明度',min=.05,max=1.,step=.05,initial_value=.35)
        @visible.on_update
        def _(event):handle.visible=event.target.value
        @opacity.on_update
        def _(event):handle.opacity=event.target.value
        delta=np.asarray(info['sim_minus_real_m'])*100
        server.gui.add_markdown('**以当前右臂SDK基座重合对齐**；彩色点云不移动。\n\n'
            f"模型原点位置差 **{info['position_distance_m']*100:.2f} cm**；朝向差 **{info['rotation_difference_deg']:.2f}°**。\n\n"
            f'蓝色相对真机：X {delta[0]:+.2f} cm，Y {delta[1]:+.2f} cm，Z {delta[2]:+.2f} cm。\n\n'
            '仅叠加微波炉完整位姿，不搬动机器人和碗；成功记录含原仿真辅助。\n\n'
            '来源：`'+info['source']+'`')
    return handle,info

"""Open3D preview of a complete selected macro; no planner or device calls."""
from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np


def build_preview(model, metadata, samples):
    import mujoco
    import open3d as o3d
    from .pick_bowl.scene import _compiled_mesh, _visual_color
    data = mujoco.MjData(model)
    data.qpos[:] = samples[0]['qpos'];mujoco.mj_forward(model,data)
    meshes=[]
    for gid in range(model.ngeom):
        name=model.geom(gid).name
        if model.geom_group[gid]==3 or model.geom_rgba[gid,3]<=0 or name=='observed_rgbd_surface':
            continue
        kind=int(model.geom_type[gid]);size=model.geom_size[gid]
        if kind==int(mujoco.mjtGeom.mjGEOM_MESH):
            source=_compiled_mesh(model,gid)
            mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(source.vertices)),
                o3d.utility.Vector3iVector(np.asarray(source.faces,dtype=np.int32)))
        elif kind==int(mujoco.mjtGeom.mjGEOM_BOX):
            mesh=o3d.geometry.TriangleMesh.create_box(*map(float,size*2));mesh.translate(-size)
        elif kind==int(mujoco.mjtGeom.mjGEOM_SPHERE):
            mesh=o3d.geometry.TriangleMesh.create_sphere(float(size[0]),resolution=10)
        else:
            continue
        local=np.asarray(mesh.vertices).copy()
        world=local@data.geom(gid).xmat.reshape(3,3).T+data.geom(gid).xpos
        mesh.vertices=o3d.utility.Vector3dVector(world)
        body=model.body(int(model.geom_bodyid[gid])).name
        mesh.paint_uniform_color(np.asarray(_visual_color(name,body,model.geom_rgba[gid,:3]))/255.)
        mesh.compute_vertex_normals();meshes.append((gid,mesh,local))
    points=[]
    for sample in samples:
        data.qpos[:]=sample['qpos'];mujoco.mj_forward(model,data)
        points.append(data.site(metadata['tcp_sites'][sample.get('group','right')]).xpos.copy())
    line=o3d.geometry.LineSet(o3d.utility.Vector3dVector(np.asarray(points)),
        o3d.utility.Vector2iVector(np.array([[i,i+1] for i in range(len(points)-1)],dtype=np.int32).reshape(-1,2)))
    if len(points)>1:line.colors=o3d.utility.Vector3dVector(np.tile([.05,.7,1.],(len(points)-1,1)))
    return meshes,line,data


class Open3DMacroApproval:
    """One window and one Y/N decision for a complete macro, never per waypoint."""
    def __init__(self, output_dir):
        self.output=Path(output_dir);self.output.mkdir(parents=True,exist_ok=True)
        self.sequence=0
        self.approved_stages=set()

    def approve_command(self,runtime,stage,payload):
        from gene_agent.realworld.microwave.macro_planning import macro_execution_active
        if macro_execution_active() or stage in self.approved_stages:return True
        scene=getattr(runtime,'preview_scene',None)
        if scene is None:raise RuntimeError('No frozen scene is available for Open3D approval')
        import mujoco
        model=mujoco.MjModel.from_xml_path(str(scene['scene_xml_path']))
        base=np.asarray(scene['snapshot']['qpos_snapshot'],dtype=float)
        trajectory=payload.get('trajectory')
        samples=[]
        if trajectory is not None:
            for row in trajectory.positions_rad:
                q=base.copy()
                for name,value in zip(trajectory.joint_names,row):q[model.joint(name).qposadr[0]]=value
                samples.append({'qpos':q.tolist(),'group':runtime.robot.group,'phase_id':stage})
        else:
            target=payload.get('target_joint_state')
            end=base.copy()
            if target is not None:
                for name,value in zip(target['joint_names'],target['positions_rad']):end[model.joint(name).qposadr[0]]=value
            else:
                grip=scene['robot_metadata']['grippers'][runtime.robot.group]
                width=payload.get('target_width_m',float(sum(base[model.joint(n).qposadr[0]] for n in grip['joint_names'])))
                for name in grip['joint_names']:end[model.joint(name).qposadr[0]]=width/len(grip['joint_names'])
            samples=[{'qpos':((1-a)*base+a*end).tolist(),'group':runtime.robot.group,'phase_id':stage} for a in np.linspace(0,1,21)]
        return self(scene,stage,samples)

    def __call__(self, scene, macro, samples):
        import mujoco
        import open3d as o3d
        from gene_agent.feedback.runtime_timing import measure_runtime
        model=mujoco.MjModel.from_xml_path(str(scene['scene_xml_path']))
        meshes,path,data=build_preview(model,scene['robot_metadata'],samples)
        decision={'value':None};index=0;playing=True;last=0.
        vis=o3d.visualization.VisualizerWithKeyCallback()
        title=f'{macro} | Y approve / N reject | SPACE pause | LEFT/RIGHT step'
        if not vis.create_window(window_name=title,width=1280,height=800):
            raise RuntimeError('Open3D window unavailable; macro was not approved. Run in a desktop session with DISPLAY.')
        def decide(value):
            def callback(_):decision['value']=value;return False
            return callback
        def pause(_):
            nonlocal playing
            playing=not playing;return False
        def step(delta):
            def callback(_):
                nonlocal index,playing
                playing=False;index=(index+delta)%len(samples);return False
            return callback
        for key in (ord('Y'),ord('y')):vis.register_key_callback(key,decide(True))
        for key in (ord('N'),ord('n'),256):vis.register_key_callback(key,decide(False))
        vis.register_key_callback(32,pause);vis.register_key_callback(263,step(-1));vis.register_key_callback(262,step(1))
        for _,mesh,_ in meshes:vis.add_geometry(mesh)
        if len(path.lines):vis.add_geometry(path)
        vis.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(size=.1))
        for point,color in [(np.asarray(path.points)[0],[.1,1.,.2]),(np.asarray(path.points)[-1],[1.,.1,.7])]:
            marker=o3d.geometry.TriangleMesh.create_sphere(radius=.008,resolution=10)
            marker.translate(point);marker.paint_uniform_color(color);vis.add_geometry(marker)
        options=vis.get_render_option();options.background_color=np.array([.12,.12,.14])
        camera=vis.get_view_control()
        camera.set_up([0.,0.,1.]);camera.set_front([-.7,.7,.65])
        camera.set_lookat(np.asarray(path.points).mean(axis=0));camera.set_zoom(.3)
        print(f'[approval] {macro}: preview {len(samples)} saved samples; Y=execute whole macro, N/close=cancel',flush=True)
        self.sequence+=1;started=time.monotonic()
        try:
            with measure_runtime('manual_wait','open3d_macro_approval',metadata={'macro':macro}):
                while decision['value'] is None:
                    if not vis.poll_events():break
                    now=time.monotonic()
                    if playing and now-last>.04:index=(index+1)%len(samples);last=now
                    data.qpos[:]=samples[index]['qpos'];mujoco.mj_forward(model,data)
                    for gid,mesh,local in meshes:
                        mesh.vertices=o3d.utility.Vector3dVector(local@data.geom(gid).xmat.reshape(3,3).T+data.geom(gid).xpos)
                        mesh.compute_vertex_normals();vis.update_geometry(mesh)
                    vis.update_renderer();time.sleep(.01)
        finally:vis.destroy_window()
        approved=decision['value'] is True
        if approved:self.approved_stages={s['phase_id'] for s in samples if 'phase_id' in s}
        (self.output/f'{self.sequence:03d}_{macro.replace("/","_")}.json').write_text(json.dumps({
            'macro':macro,'approved':approved,'preview_samples':len(samples),
            'wait_s':time.monotonic()-started,'planner_called_by_viewer':False,
            'source_snapshot':scene['snapshot']['snapshot_sha256']},indent=2),encoding='utf-8')
        return approved

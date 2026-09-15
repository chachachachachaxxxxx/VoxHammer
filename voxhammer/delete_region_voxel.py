import os
import json
import bpy
from mathutils import Vector

from voxhammer.util_voxel_filtering import process_voxels_with_improved_filtering


def load_render_transform(render_dir):
    transforms_path = os.path.join(render_dir, "transforms.json")
    if not os.path.exists(transforms_path):
        return None
    with open(transforms_path, "r", encoding="utf-8") as fp:
        payload = json.load(fp)
    scale = payload.get("scale")
    offset = payload.get("offset")
    if scale is None or offset is None:
        return None
    return float(scale), Vector((float(offset[0]), float(offset[1]), float(offset[2])))


def apply_scene_transform(scale, offset):
    scene_root_objects = [obj for obj in bpy.context.scene.objects.values() if not obj.parent]
    if len(scene_root_objects) > 1:
        scene = bpy.data.objects.new("ParentEmpty", None)
        bpy.context.scene.collection.objects.link(scene)
        for obj in scene_root_objects:
            obj.parent = scene
    elif scene_root_objects:
        scene = scene_root_objects[0]
    else:
        return
    scene.scale = scene.scale * scale
    bpy.context.view_layer.update()
    scene.matrix_world.translation += offset
    bpy.context.view_layer.update()


def glb_to_ply(input_glb_path, input_ply_path, transform=None):
    if not os.path.exists(input_glb_path):
        raise FileNotFoundError(f"Input GLB file not found: {input_glb_path}")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.context.scene.render.engine = "CYCLES"
    bpy.ops.import_scene.gltf(filepath=input_glb_path)
    if transform is not None:
        apply_scene_transform(*transform)
    bpy.ops.wm.ply_export(filepath=input_ply_path, export_normals=True, ascii_format=True)


def write_empty_xyz_ply(output_ply_path):
    os.makedirs(os.path.dirname(output_ply_path), exist_ok=True)
    with open(output_ply_path, "w", encoding="utf-8") as fp:
        fp.write(
            "ply\n"
            "format ascii 1.0\n"
            "element vertex 0\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "end_header\n"
        )


def process_delete_ply(input_glb_path, render_dir, filter_method="volume", voxel_size=1/64):
    preset_voxel_path = "assets/preset/preset_grid64.ply"
    input_ply_path = os.path.join(render_dir, "mesh_delete.ply")
    output_ply_path = os.path.join(render_dir, "voxels_delete.ply")
    glb_to_ply(input_glb_path, input_ply_path, transform=load_render_transform(render_dir))
    outside_voxel_points, additional_info = process_voxels_with_improved_filtering(
        preset_voxel_path,
        input_ply_path,
        output_ply_path,
        method=filter_method,
        voxel_size=voxel_size,
        inside=True,
    )
    if not os.path.exists(output_ply_path):
        write_empty_xyz_ply(output_ply_path)

if __name__ == "__main__":
    render_dir = "/render/path"
    input_glb_path = "/path/to/your/input.glb"
    process_delete_ply(input_glb_path, render_dir)

import numpy as np
import os
import bpy

# Clear all objects in the scene
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)

# -----------------------------
# Read glb file and convert to point cloud
# -----------------------------
mesh_path = "/home/wangxinxing/code/VoxHammer/outputs/example_image copy/output.glb"

print(f"Importing file: {mesh_path}")

# Import GLB file using Blender
bpy.ops.import_scene.gltf(filepath=mesh_path)

# Print information of all objects in the scene
print("\nAll objects in the scene:")
for obj in bpy.context.scene.objects:
    print(f"- {obj.name}: type={obj.type}, location={obj.location}, dimensions={obj.dimensions}")

# Get the imported mesh object
mesh_obj = None
for obj in bpy.context.scene.objects:
    if obj.type == 'MESH':
        mesh_obj = obj
        break

if mesh_obj is None:
    raise ValueError("Cannot find mesh object")

print(f"\nFound mesh object: {mesh_obj.name}")
print(f"Mesh location: {mesh_obj.location}")
print(f"Mesh dimensions: {mesh_obj.dimensions}")
print(f"Mesh vertex count: {len(mesh_obj.data.vertices)}")
print(f"Mesh face count: {len(mesh_obj.data.polygons)}")

# Check if mesh has geometric data
if len(mesh_obj.data.vertices) == 0:
    print("Warning: Mesh has no vertex data!")
    # Try to recalculate geometric data
    bpy.context.view_layer.objects.active = mesh_obj
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.object.mode_set(mode='OBJECT')

# -----------------------------
# Add voxelization effect (granular feel)
# -----------------------------
print("\nStarting to add voxelization effect...")

# Add voxelization modifier
voxel_modifier = mesh_obj.modifiers.new(name="Voxel", type='REMESH')
voxel_modifier.mode = 'BLOCKS' # Use BLOCKS mode, this mode produces blocky effects
# Smaller values make it more coarse
voxel_modifier.octree_depth = 6 # Increase voxel density, enhance granular feel
voxel_modifier.scale = 0.99
voxel_modifier.use_remove_disconnected = True
voxel_modifier.use_smooth_shade = False # Turn off smooth shading, enhance granular feel

# Apply modifier
bpy.context.view_layer.objects.active = mesh_obj
bpy.ops.object.modifier_apply(modifier="Voxel")

print(f"Mesh vertex count after voxelization: {len(mesh_obj.data.vertices)}")
print(f"Mesh face count after voxelization: {len(mesh_obj.data.polygons)}")

# -----------------------------
# Set rendering parameters
# -----------------------------
# Set render engine to Cycles
bpy.context.scene.render.engine = 'CYCLES'

# Set render resolution
bpy.context.scene.render.resolution_x = 1024
bpy.context.scene.render.resolution_y = 1024
bpy.context.scene.render.filepath = "voxel_blender_render.png"

# -----------------------------
# Set up camera
# -----------------------------
# Delete default camera (if exists)
for obj in bpy.context.scene.objects:
    if obj.type == 'CAMERA':
        bpy.data.objects.remove(obj, do_unlink=True)

# Calculate camera position (based on origin)
mesh_size = max(mesh_obj.dimensions)
if mesh_size == 0:
    mesh_size = 1.0 # If size is 0, set default value
    print("Warning: Mesh size is 0, using default size")

camera_distance = mesh_size * 1.0 # Increase camera distance to ensure entire mesh is visible

# Set camera position around origin (isometric view)
camera_x = camera_distance
camera_y = -camera_distance
camera_z = camera_distance

bpy.ops.object.camera_add(location=(camera_x, camera_y, camera_z))
camera = bpy.context.active_object
bpy.context.scene.camera = camera

print(f"Camera position: ({camera_x}, {camera_y}, {camera_z})")
print(f"Mesh size: {mesh_size}")
print(f"Camera distance: {camera_distance}")

# Make camera look at origin
constraint = camera.constraints.new(type='TRACK_TO')
constraint.target = mesh_obj
constraint.track_axis = 'TRACK_NEGATIVE_Z'
constraint.up_axis = 'UP_Y'

# -----------------------------
# Set up lighting
# -----------------------------
# Delete default lights
for obj in bpy.context.scene.objects:
    if obj.type == 'LIGHT':
        bpy.data.objects.remove(obj, do_unlink=True)

# Add sun light (shining from above)
bpy.ops.object.light_add(type='SUN', location=(0, 0, 10))
sun = bpy.context.active_object
sun.data.energy = 5.0
sun.rotation_euler = (0, 0, 0)

# Add point light (shining from camera position, simulating camera flash)
bpy.ops.object.light_add(type='POINT', location=(camera_x, camera_y, camera_z))
point_light = bpy.context.active_object
point_light.data.energy = 300.0
point_light.data.shadow_soft_size = 0.1

# Add ambient light
bpy.context.scene.world.use_nodes = True
world_nodes = bpy.context.scene.world.node_tree.nodes
world_links = bpy.context.scene.world.node_tree.links

# Clear default nodes
world_nodes.clear()

# Add ambient light node - set to black background
background = world_nodes.new(type='ShaderNodeBackground')
background.inputs[0].default_value = (0.0, 0.0, 0.0, 1) # Black background
background.inputs[1].default_value = 0.0 # Intensity 0, completely black

# Add output node
world_output = world_nodes.new(type='ShaderNodeOutputWorld')

# Connect nodes
world_links.new(background.outputs[0], world_output.inputs[0])

# -----------------------------
# Set up materials
# -----------------------------
# Create new material for mesh
material = bpy.data.materials.new(name="VoxelMaterial")
material.use_nodes = True
nodes = material.node_tree.nodes

# Clear default nodes
nodes.clear()

# Add diffuse node
diffuse = nodes.new(type='ShaderNodeBsdfDiffuse')
diffuse.inputs[0].default_value = (0.9, 0.9, 0.9, 1) # Brighter gray

# Add output node
output = nodes.new(type='ShaderNodeOutputMaterial')

# Connect nodes
material.node_tree.links.new(diffuse.outputs[0], output.inputs[0])

# Apply material to mesh
if mesh_obj.data.materials:
    mesh_obj.data.materials[0] = material
else:
    mesh_obj.data.materials.append(material)

# -----------------------------
# Ensure mesh is visible
# -----------------------------
mesh_obj.hide_render = False
mesh_obj.hide_viewport = False

# Set view layer
bpy.context.view_layer.objects.active = mesh_obj
mesh_obj.select_set(True)

# -----------------------------
# Render
# -----------------------------
print("\nStarting render...")
bpy.ops.render.render(write_still=True)

print("Blender rendering completed!")
print("Output file: voxel_blender_render.png")
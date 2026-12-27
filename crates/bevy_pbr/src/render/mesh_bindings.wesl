import package::render::mesh_types::Mesh;
import bevy_render::mesh::metadata_types::MeshMetadata;

@if(!MESHLET_MESH_MATERIAL_PASS && PER_OBJECT_BUFFER_BATCH_SIZE)
@group(2) @binding(0) var<uniform> mesh: array<Mesh, u32(constants::PER_OBJECT_BUFFER_BATCH_SIZE)>;
@if(!MESHLET_MESH_MATERIAL_PASS && !PER_OBJECT_BUFFER_BATCH_SIZE)
@group(2) @binding(0) var<storage> mesh: array<Mesh>;

// The place in `mesh` of each instance of each batch.
@if(!MESHLET_MESH_MATERIAL_PASS && SHARED_MESH_INSTANCES)
@group(2) @binding(10) var<storage> mesh_indices: array<u32>;

// Turns an instance index into an index into `mesh`.
@if(!MESHLET_MESH_MATERIAL_PASS)
fn mesh_index(instance_index: u32) -> u32 {
    @if(SHARED_MESH_INSTANCES)
    return mesh_indices[instance_index];
    @else
    return instance_index;
}

@if(!MESHLET_MESH_MATERIAL_PASS && METADATA_USE_UNIFORM_BUFFERS)
@group(2) @binding(9) var<uniform> metadata: MeshMetadata;
@if(!MESHLET_MESH_MATERIAL_PASS && !METADATA_USE_UNIFORM_BUFFERS)
@group(2) @binding(9) var<storage> metadata: array<MeshMetadata>;

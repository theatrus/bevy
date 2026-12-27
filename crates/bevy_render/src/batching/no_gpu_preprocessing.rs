//! Batching functionality when GPU preprocessing isn't in use.

use alloc::{vec, vec::Vec};
use core::{marker::PhantomData, ops::Range};

use bevy_derive::{Deref, DerefMut};
use bevy_ecs::entity::Entity;
use bevy_ecs::resource::Resource;
use bevy_ecs::system::{Res, ResMut, StaticSystemParam};
use bevy_ecs::world::{FromWorld, World};
use bevy_log::error;
use core::num::NonZero;
use encase::internal::Writer;
use smallvec::{smallvec, SmallVec};
use wgpu::{BindingResource, BufferUsages, Limits};

use crate::{
    render_phase::{
        BinnedPhaseItem, BinnedRenderPhaseBatch, BinnedRenderPhaseBatchSets,
        CachedRenderPipelinePhaseItem, PhaseItemExtraIndex, SortedPhaseItem,
        UnbatchableBinnedEntityIndices, ViewBinnedRenderPhases, ViewSortedRenderPhases,
    },
    render_resource::{Buffer, BufferDescriptor, GpuArrayBuffer, GpuArrayBufferable, RawBufferVec},
    renderer::{RenderDevice, RenderQueue},
};

use super::{GetBatchData, GetFullBatchData};

/// The GPU buffers holding the data needed to render batches.
///
/// For example, in the 3D PBR pipeline this holds `MeshUniform`s, which are the
/// `BD` type parameter in that mode.
#[derive(Resource, Deref, DerefMut)]
pub struct BatchedInstanceBuffer<BD>
where
    BD: GpuArrayBufferable + Sync + Send + 'static,
{
    /// The data of every instance of every batch, in order.
    ///
    /// This stays empty if [`Self::indices`] is present.
    #[deref]
    pub instances: GpuArrayBuffer<BD>,
    /// For every instance of every batch, in order, the place of its data in
    /// the [`SharedInstanceBuffer`].
    pub indices: Option<RawBufferVec<u32>>,
}

impl<BD> FromWorld for BatchedInstanceBuffer<BD>
where
    BD: GpuArrayBufferable + Sync + Send + 'static,
{
    fn from_world(world: &mut World) -> Self {
        let render_device = world.resource::<RenderDevice>();
        if world.contains_resource::<SharedInstanceBuffer<BD>>() {
            Self::shared(&render_device.limits())
        } else {
            Self::new(&render_device.limits())
        }
    }
}

impl<BD> BatchedInstanceBuffer<BD>
where
    BD: GpuArrayBufferable + Sync + Send + 'static,
{
    /// Creates a new buffer.
    pub fn new(limits: &Limits) -> Self {
        BatchedInstanceBuffer {
            instances: GpuArrayBuffer::new(limits),
            indices: None,
        }
    }

    /// Creates a new buffer whose batches refer to a [`SharedInstanceBuffer`].
    pub fn shared(limits: &Limits) -> Self {
        let mut indices = RawBufferVec::new(BufferUsages::STORAGE);
        indices.set_label(Some("shared instance indices"));
        BatchedInstanceBuffer {
            instances: GpuArrayBuffer::new(limits),
            indices: Some(indices),
        }
    }

    /// Returns the binding of the buffer that contains the per-instance data.
    ///
    /// If we're in the GPU instance buffer building mode, this buffer needs to
    /// be filled in via a compute shader.
    pub fn instance_data_binding(&self) -> Option<BindingResource<'_>> {
        self.binding()
    }
}

/// One copy of the data of each instance, kept between frames.
///
/// An instance usually appears in several phases and views: the main pass and
/// the prepass of a camera, and every shadow map that covers it. The batches
/// refer to this buffer through [`BatchedInstanceBuffer::indices`], so the data
/// is only written when it changes.
#[derive(Resource)]
pub struct SharedInstanceBuffer<BD>
where
    BD: GpuArrayBufferable + Sync + Send + 'static,
{
    /// The data of every instance, as the GPU reads it.
    bytes: Vec<u8>,
    /// The places written since the last upload.
    dirty: Vec<u32>,
    buffer: Option<Buffer>,
    phantom: PhantomData<BD>,
}

impl<BD> Default for SharedInstanceBuffer<BD>
where
    BD: GpuArrayBufferable + Sync + Send + 'static,
{
    fn default() -> Self {
        SharedInstanceBuffer {
            bytes: vec![],
            dirty: vec![],
            buffer: None,
            phantom: PhantomData,
        }
    }
}

impl<BD> SharedInstanceBuffer<BD>
where
    BD: GpuArrayBufferable + Sync + Send + 'static,
{
    /// The largest gap, in instances, that is cheaper to upload than to skip.
    const GAP: u32 = 8;
    /// Past this many separate uploads, the whole buffer is uploaded instead.
    const MAX_RANGES: usize = 64;

    const fn stride() -> usize {
        BD::SHADER_SIZE.get() as usize
    }

    /// Returns true if nothing was ever written.
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Writes the data at the given place.
    pub fn set(&mut self, index: u32, value: BD) {
        let start = index as usize * Self::stride();
        let end = start + Self::stride();
        if self.bytes.len() < end {
            self.bytes.resize(end, 0);
        }
        let mut dest = &mut self.bytes[start..end];
        value.write_into(&mut Writer::new(&value, &mut dest, 0).unwrap());
        self.dirty.push(index);
    }

    /// Returns the places to upload and forgets them. A new buffer needs
    /// everything.
    fn take_uploads(&mut self, new_buffer: bool) -> Vec<Range<u32>> {
        self.dirty.sort_unstable();
        let uploads = if new_buffer {
            let count = (self.bytes.len() / Self::stride()) as u32;
            if count == 0 {
                vec![]
            } else {
                vec![0..count]
            }
        } else {
            merge_ranges(&self.dirty, Self::GAP, Self::MAX_RANGES)
        };
        self.dirty.clear();
        uploads
    }

    /// Returns the binding of the whole buffer.
    pub fn binding(&self) -> Option<BindingResource<'_>> {
        Some(self.buffer.as_ref()?.as_entire_binding())
    }

    /// Uploads what changed since the last call.
    pub fn write_buffer(&mut self, device: &RenderDevice, queue: &RenderQueue) {
        let size = self.bytes.len().max(Self::stride()) as u64;
        let new_buffer = self.buffer.as_ref().is_none_or(|b| b.size() < size);
        if new_buffer {
            self.buffer = Some(device.create_buffer(&BufferDescriptor {
                label: Some("shared instances"),
                size: (size / Self::stride() as u64).next_power_of_two() * Self::stride() as u64,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let uploads = self.take_uploads(new_buffer);
        let Some(ref buffer) = self.buffer else {
            return;
        };
        for range in uploads {
            let bytes = range.start as usize * Self::stride()..range.end as usize * Self::stride();
            if let Some(size) = NonZero::new(bytes.len() as u64)
                && let Some(mut view) = queue.write_buffer_with(buffer, bytes.start as u64, size)
            {
                view.copy_from_slice(&self.bytes[bytes]);
            }
        }
    }
}

/// Groups sorted indices into ranges that skip no more than `gap` in between.
///
/// If that takes more than `max` ranges, returns the one that covers them all.
fn merge_ranges(sorted: &[u32], gap: u32, max: usize) -> Vec<Range<u32>> {
    let mut ranges: Vec<Range<u32>> = vec![];
    for &index in sorted {
        if let Some(last) = ranges.last_mut()
            && index <= last.end + gap
        {
            last.end = last.end.max(index + 1);
        } else if ranges.len() == max {
            return vec![sorted[0]..sorted[sorted.len() - 1] + 1];
        } else {
            ranges.push(index..index + 1);
        }
    }
    ranges
}

/// Uploads the changed instances and the lists that refer to them.
pub fn write_shared_instance_buffer<GBD>(
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    mut shared_instance_buffer: ResMut<SharedInstanceBuffer<GBD::BufferData>>,
) where
    GBD: GetBatchData,
{
    shared_instance_buffer.write_buffer(&render_device, &render_queue);
}

/// A system that clears out the [`BatchedInstanceBuffer`] for the frame.
///
/// This needs to run before the CPU batched instance buffers are used.
pub fn clear_batched_cpu_instance_buffers<GBD>(
    cpu_batched_instance_buffer: Option<ResMut<BatchedInstanceBuffer<GBD::BufferData>>>,
) where
    GBD: GetBatchData,
{
    if let Some(mut cpu_batched_instance_buffer) = cpu_batched_instance_buffer {
        cpu_batched_instance_buffer.clear();
        if let Some(ref mut indices) = cpu_batched_instance_buffer.indices {
            indices.clear();
        }
    }
}

/// Batch the items in a sorted render phase, when GPU instance buffer building
/// isn't in use. This means comparing metadata needed to draw each phase item
/// and trying to combine the draws into a batch.
pub fn batch_and_prepare_sorted_render_phase<I, GBD>(
    batched_instance_buffer: ResMut<BatchedInstanceBuffer<GBD::BufferData>>,
    mut phases: ResMut<ViewSortedRenderPhases<I>>,
    param: StaticSystemParam<GBD::Param>,
) where
    I: CachedRenderPipelinePhaseItem + SortedPhaseItem,
    GBD: GetBatchData,
{
    let system_param_item = param.into_inner();

    // We only process CPU-built batch data in this function.
    let batched_instance_buffer = batched_instance_buffer.into_inner();

    for phase in phases.values_mut() {
        super::batch_and_prepare_sorted_render_phase::<I, GBD>(phase, |item| {
            let (buffer_data, compare_data) =
                GBD::get_batch_data(&system_param_item, (item.entity(), item.main_entity()))?;
            if let Some(ref mut indices) = batched_instance_buffer.indices {
                let shared = GBD::get_shared_index(&system_param_item, item.main_entity())?;
                let index = indices.push(shared) as u32;
                *item.batch_range_mut() = index..index + 1;
                return compare_data;
            }
            let buffer_index = batched_instance_buffer.push(buffer_data);

            let index = buffer_index.index;
            let (batch_range, extra_index) = item.batch_range_and_extra_index_mut();
            *batch_range = index..index + 1;
            *extra_index = PhaseItemExtraIndex::maybe_dynamic_offset(buffer_index.dynamic_offset);

            compare_data
        });
    }
}

/// Creates batches for a render phase that uses bins, when GPU batch data
/// building isn't in use.
pub fn batch_and_prepare_binned_render_phase<BPI, GFBD>(
    gpu_array_buffer: ResMut<BatchedInstanceBuffer<GFBD::BufferData>>,
    mut phases: ResMut<ViewBinnedRenderPhases<BPI>>,
    param: StaticSystemParam<GFBD::Param>,
) where
    BPI: BinnedPhaseItem,
    GFBD: GetFullBatchData,
{
    let gpu_array_buffer = gpu_array_buffer.into_inner();
    let system_param_item = param.into_inner();

    for (view, phase) in phases.iter_mut() {
        let filter = GFBD::instance_filter(&system_param_item, view);

        // Prepare batchables.

        for bin in phase.batchable_meshes.values_mut() {
            let mut batch_set: SmallVec<[BinnedRenderPhaseBatch; 1]> = smallvec![];
            if let Some(ref mut indices) = gpu_array_buffer.indices {
                let start = indices.len() as u32;
                // Queuing already noted the place of each instance.
                match filter {
                    Some(ref filter) => indices.extend(
                        bin.entities()
                            .iter()
                            .filter(|(main_entity, _)| filter(**main_entity))
                            .map(|(_, index)| index.0),
                    ),
                    None => indices.extend(bin.entities().values().map(|index| index.0)),
                }
                if let Some(main_entity) = bin.entities().keys().next()
                    && indices.len() as u32 > start
                {
                    batch_set.push(BinnedRenderPhaseBatch {
                        representative_entity: (Entity::PLACEHOLDER, *main_entity),
                        instance_range: start..indices.len() as u32,
                        extra_index: PhaseItemExtraIndex::None,
                    });
                }
            } else {
                for main_entity in bin.entities().keys() {
                    if filter.as_ref().is_some_and(|filter| !filter(*main_entity)) {
                        continue;
                    }
                    let Some(buffer_data) =
                        GFBD::get_binned_batch_data(&system_param_item, *main_entity)
                    else {
                        continue;
                    };
                    let instance = gpu_array_buffer.push(buffer_data);

                    // If the dynamic offset has changed, flush the batch.
                    //
                    // This is the only time we ever have more than one batch per
                    // bin. Note that dynamic offsets are only used on platforms
                    // with no storage buffers.
                    if !batch_set.last().is_some_and(|batch| {
                        batch.instance_range.end == instance.index
                            && batch.extra_index
                                == PhaseItemExtraIndex::maybe_dynamic_offset(
                                    instance.dynamic_offset,
                                )
                    }) {
                        batch_set.push(BinnedRenderPhaseBatch {
                            representative_entity: (Entity::PLACEHOLDER, *main_entity),
                            instance_range: instance.index..instance.index,
                            extra_index: PhaseItemExtraIndex::maybe_dynamic_offset(
                                instance.dynamic_offset,
                            ),
                        });
                    }

                    if let Some(batch) = batch_set.last_mut() {
                        batch.instance_range.end = instance.index + 1;
                    }
                }
            }

            match phase.batch_sets {
                BinnedRenderPhaseBatchSets::DynamicUniforms(ref mut batch_sets) => {
                    batch_sets.push(batch_set);
                }
                BinnedRenderPhaseBatchSets::Direct(_)
                | BinnedRenderPhaseBatchSets::MultidrawIndirect { .. } => {
                    error!(
                        "Dynamic uniform batch sets should be used when GPU preprocessing is off"
                    );
                }
            }
        }

        // Prepare unbatchables.
        for unbatchables in phase.unbatchable_meshes.values_mut() {
            for main_entity in unbatchables.entities.keys() {
                if let Some(ref mut indices) = gpu_array_buffer.indices {
                    // The draw loop finds each entity's instance by its place in
                    // this list, so an entity without data still takes one.
                    let shared =
                        GFBD::get_shared_index(&system_param_item, *main_entity).unwrap_or(0);
                    let index = indices.push(shared) as u32;
                    unbatchables
                        .buffer_indices
                        .add(UnbatchableBinnedEntityIndices {
                            instance_index: index,
                            extra_index: PhaseItemExtraIndex::None,
                        });
                    continue;
                }
                let Some(buffer_data) =
                    GFBD::get_binned_batch_data(&system_param_item, *main_entity)
                else {
                    continue;
                };
                let instance = gpu_array_buffer.push(buffer_data);
                unbatchables.buffer_indices.add(instance.into());
            }
        }
    }
}

/// Writes the instance buffer data to the GPU.
pub fn write_batched_instance_buffer<GBD>(
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    mut cpu_batched_instance_buffer: ResMut<BatchedInstanceBuffer<GBD::BufferData>>,
) where
    GBD: GetBatchData,
{
    if let Some(ref mut indices) = cpu_batched_instance_buffer.indices {
        indices.write_buffer(&render_device, &render_queue);
        return;
    }
    cpu_batched_instance_buffer.write_buffer(&render_device, &render_queue);
}

#[cfg(test)]
mod tests {
    use super::{merge_ranges, SharedInstanceBuffer};

    #[test]
    fn nearby_changes_share_an_upload() {
        let ranges = |sorted: &[u32], max| merge_ranges(sorted, 2, max);
        assert!(ranges(&[], 4).is_empty());
        assert_eq!(ranges(&[3, 3, 4, 7, 20], 4), [3..8, 20..21]);
        // Too many separate uploads become one.
        assert_eq!(ranges(&[1, 10, 20], 3), [1..2, 10..11, 20..21]);
        assert_eq!(ranges(&[1, 10, 20], 2), [1..21]);
    }

    #[test]
    fn a_new_buffer_receives_every_instance() {
        let mut buffer = SharedInstanceBuffer::<u32>::default();
        assert!(buffer.is_empty() && buffer.take_uploads(true).is_empty());
        for index in 0..100 {
            buffer.set(index, index * 3);
        }
        assert_eq!(buffer.take_uploads(true), [0..100]);
        // Only what changes goes up after that.
        assert!(buffer.take_uploads(false).is_empty());
        buffer.set(40, 7);
        assert_eq!(buffer.take_uploads(false), [40..41]);
        // The buffer grows while one instance is out of date.
        buffer.set(41, 8);
        buffer.set(200, 9);
        assert_eq!(buffer.take_uploads(true), [0..201]);
        let at = |index: usize| {
            u32::from_ne_bytes(buffer.bytes[index * 4..index * 4 + 4].try_into().unwrap())
        };
        assert_eq!([at(39), at(40), at(41), at(200)], [117, 7, 8, 9]);
    }
}

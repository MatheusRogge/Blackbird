use bytemuck::{Pod, Zeroable};

/// BLAS nodes and triangles, over every mesh. Scenes take about 0.65 nodes per triangle. Either
/// buffer must stay within the 128 MiB every Vulkan device can bind.
pub const MAX_BVH_NODES: u64 = 1_800_000;
pub const MAX_BVH_TRIS: u64 = 2_790_000;
const _: () = assert!(MAX_BVH_TRIS * size_of::<GpuTriangle>() as u64 <= 128 << 20 && (TLAS_NODES + MAX_BVH_NODES) * size_of::<BvhNode>() as u64 <= 128 << 20);
/// Meshes in the TLAS. A balanced TLAS over this many fits in `MAX_TLAS_DEPTH`.
pub const MAX_BVH_INSTANCES: u64 = 1 << (MAX_TLAS_DEPTH - 1);
/// TLAS nodes come first in the node buffer; BLAS nodes start here.
pub const TLAS_NODES: u64 = 2 * MAX_BVH_INSTANCES;

/// Leaf flag packed into the high bit of `right_or_prim_count`.
pub const LEAF_FLAG: u32 = 0x8000_0000;
const LEAF_SIZE: u32 = 4;
/// Deepest BLAS / TLAS node (the root is 1). `trace_bvh` in `lighting.wgsl` keeps a stack of one
/// entry per level above the node it is in, over both trees: 15 + 31 of its 48.
pub const MAX_BVH_DEPTH: u32 = 32;
pub const MAX_TLAS_DEPTH: u32 = 16;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct BvhNode {
    pub aabb_min: [f32; 3],
    /// Internal: left child index.  Leaf: first primitive index.
    pub left_or_first_prim: u32,
    pub aabb_max: [f32; 3],
    /// Internal: right child index (no high bit).  Leaf: (LEAF_FLAG | prim_count).
    pub right_or_prim_count: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct GpuTriangle {
    pub v0: [f32; 3],
    /// Linear albedo RGB (the diffuse share: × (1 − diffuse transmission)) + metallic, packed unorm8
    /// (`unpack4x8unorm`).
    pub albedo_metallic: u32,
    pub v1: [f32; 3],
    /// Roughness, alpha coverage (the fraction of the triangle that isn't cut out), double-sided
    /// (1 or 0) and diffuse transmission (factor × its color's mean: the Lambertian share lit from
    /// behind), packed unorm8 in x, y, z and w. Front faces wind counter-clockwise.
    pub roughness_coverage: u32,
    pub v2: [f32; 3],
    /// Emitted radiance and whether the mesh is lit as an area light (see `pack_emissive`). 0 = none.
    pub emissive: u32,
}

/// Set in a packed emissive when the mesh is also an area light (`light_upload`): GI rays skip
/// its emission, since the light already reaches their hits, while reflection rays show it.
pub const EMISSIVE_AREA_LIGHT: u32 = 0x8000_0000;

/// Packs linear RGB radiance as unorm8 mantissas with a shared 7-bit exponent (bias 64) in bits
/// 24–30, and `EMISSIVE_AREA_LIGHT` in bit 31. Decode with
/// `vec3f(e & 0xff, (e >> 8) & 0xff, (e >> 16) & 0xff) / 255 * exp2(((e >> 24) & 0x7f) - 64)`.
pub fn pack_emissive(rgb: [f32; 3], area_light: bool) -> u32 {
    let max = rgb.iter().copied().fold(0.0f32, f32::max);
    if max <= 0.0 || !max.is_finite() {
        return 0;
    }
    let exponent = max.log2().ceil().clamp(-63.0, 63.0);
    let scale = (-exponent).exp2();
    let [r, g, b] = rgb.map(|c| ((c * scale).clamp(0.0, 1.0) * 255.0).round() as u32);
    let flag = if area_light { EMISSIVE_AREA_LIGHT } else { 0 };
    r | (g << 8) | (b << 16) | (((exponent + 64.0) as u32) << 24) | flag
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unpack(e: u32) -> [f32; 3] {
        let scale = ((((e >> 24) & 0x7f) as f32) - 64.0).exp2();
        [0, 8, 16].map(|shift| ((e >> shift) & 0xff) as f32 / 255.0 * scale)
    }

    #[test]
    fn emissive_round_trips_hdr_values() {
        for area_light in [false, true] {
            let packed = pack_emissive([6.0, 3.3, 1.2], area_light);
            let [r, g, b] = unpack(packed);
            assert!((r - 6.0).abs() < 0.05 && (g - 3.3).abs() < 0.05 && (b - 1.2).abs() < 0.05, "{r} {g} {b}");
            assert_eq!(packed & EMISSIVE_AREA_LIGHT != 0, area_light);
        }
    }

    #[test]
    fn black_packs_to_zero() {
        assert_eq!(pack_emissive([0.0; 3], true), 0);
    }

    /// A right triangle's box and centroid, `size` along x and y from `at`.
    fn triangle(at: [f32; 3], size: f32) -> (Box3, [f32; 3]) {
        let hi = [at[0] + size, at[1] + size, at[2]];
        ((at, hi), [at[0] + size / 3.0, at[1] + size / 3.0, at[2]])
    }

    fn tree(prims: &[(Box3, [f32; 3])], leaf_size: u32, max_depth: u32) -> Tree {
        let (boxes, centroids): (Vec<Box3>, Vec<[f32; 3]>) = prims.iter().copied().unzip();
        build_tree(&boxes, &centroids, leaf_size, max_depth)
    }

    /// Checks the tree's invariants and returns its depth.
    fn check(tree: &Tree, prims: &[(Box3, [f32; 3])], leaf_size: u32) -> u32 {
        let contains = |outer: &BvhNode, (min, max): Box3| {
            (0..3).all(|k| outer.aabb_min[k] <= min[k] && max[k] <= outer.aabb_max[k])
        };
        let mut seen = vec![false; prims.len()];
        let mut depth = 0;
        let mut stack = vec![(0u32, 1u32)];
        while let Some((index, d)) = stack.pop() {
            depth = depth.max(d);
            let node = &tree.nodes[index as usize];
            if node.right_or_prim_count & LEAF_FLAG != 0 {
                let count = node.right_or_prim_count & !LEAF_FLAG;
                assert!(count <= leaf_size);
                for i in node.left_or_first_prim..node.left_or_first_prim + count {
                    let original = tree.order[i as usize] as usize;
                    assert!(contains(node, prims[original].0));
                    assert!(!seen[original], "primitive {original} in two leaves");
                    seen[original] = true;
                }
            } else {
                for child in [node.left_or_first_prim, node.right_or_prim_count] {
                    let c = &tree.nodes[child as usize];
                    assert!(contains(node, (c.aabb_min, c.aabb_max)));
                    stack.push((child, d + 1));
                }
            }
        }
        assert!(seen.iter().all(|&s| s), "every primitive is in a leaf");
        depth
    }

    #[test]
    fn every_triangle_lands_in_one_leaf_inside_its_boxes() {
        // A large floor and a cluster of small detail, as in a street scene.
        let mut tris = vec![triangle([-50.0, 0.0, -50.0], 100.0), triangle([-50.0, 0.0, 50.0], 100.0)];
        for i in 0..500 {
            let f = |k: u32| ((i * 7919 + k * 104729) % 1000) as f32 / 100.0;
            tris.push(triangle([f(1), f(2), f(3)], 0.1));
        }
        check(&tree(&tris, LEAF_SIZE, MAX_BVH_DEPTH), &tris, LEAF_SIZE);
    }

    #[test]
    fn depth_stays_within_the_traversal_stack() {
        // Spacing that doubles each time: the SAH's best split peels one primitive off per level.
        let tris: Vec<_> = (0..2000).map(|i| triangle([1.01f32.powi(i * 8), 0.0, 0.0], 0.01)).collect();
        assert!(check(&tree(&tris, LEAF_SIZE, MAX_BVH_DEPTH), &tris, LEAF_SIZE) <= MAX_BVH_DEPTH);
        let instances: Vec<_> = (0..5000).map(|i| triangle([1.01f32.powi(i * 8), 0.0, 0.0], 0.01)).collect();
        assert!(check(&tree(&instances, 1, MAX_TLAS_DEPTH), &instances, 1) <= MAX_TLAS_DEPTH);
    }

    #[test]
    fn a_refit_tree_holds_its_moved_primitives() {
        let mut instances: Vec<_> = (0..300).map(|i| triangle([(i % 17) as f32, (i / 17) as f32, 0.0], 0.5)).collect();
        let mut tlas = tree(&instances, 1, MAX_TLAS_DEPTH);
        for (i, instance) in instances.iter_mut().enumerate() {
            *instance = triangle([(i % 17) as f32 * 1.5, 3.0, i as f32 * 0.25], 0.75);
        }
        let boxes: Vec<Box3> = instances.iter().map(|(b, _)| *b).collect();
        refit(&mut tlas, &boxes);
        check(&tlas, &instances, 1);
    }

    #[test]
    fn a_refit_blas_holds_its_moved_triangles() {
        let tri = |x: f32, y: f32, z: f32| GpuTriangle {
            v0: [x, y, z],
            albedo_metallic: 0,
            v1: [x + 0.5, y, z],
            roughness_coverage: 0,
            v2: [x, y + 0.5, z],
            emissive: 0,
        };
        let mut built = build((0..400).map(|i| tri((i % 20) as f32, (i / 20) as f32, 0.0)).collect());
        for (i, t) in built.triangles.iter_mut().enumerate() {
            *t = tri(i as f32 * 0.3, (i % 7) as f32 * 2.0, (i % 11) as f32);
        }
        let corners: Vec<_> = built.triangles.iter().map(|t| [t.v0, t.v1, t.v2]).collect();
        refit_blas(&mut built.nodes, &corners);
        let prims: Vec<_> = built.triangles.iter().map(|t| (triangle_box(t), t.v0)).collect();
        let slots = Tree { nodes: built.nodes, order: (0..prims.len() as u32).collect() };
        check(&slots, &prims, LEAF_SIZE);
    }

    #[test]
    fn a_full_tlas_fits_its_depth() {
        let instances: Vec<_> = (0..MAX_BVH_INSTANCES as u32).map(|i| triangle([i as f32, (i % 7) as f32, 0.0], 0.5)).collect();
        assert!(check(&tree(&instances, 1, MAX_TLAS_DEPTH), &instances, 1) <= MAX_TLAS_DEPTH);
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct BvhInfo {
    /// TLAS nodes, at the start of the node buffer.
    pub node_count: u32,
    pub tri_count: u32,
    pub enabled: u32,
    pub _pad: u32,
}

/// A mesh in the TLAS: rays are moved into its space to traverse its BLAS.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct BvhInstance {
    /// World-to-local transform, row-major (rotation, scale, then translation in w).
    pub world_to_local: [[f32; 4]; 3],
    /// Its BLAS root's index in the node buffer.
    pub blas_root: u32,
    pub _pad: [u32; 3],
}

pub struct BvhBuild {
    pub nodes: Vec<BvhNode>,
    pub triangles: Vec<GpuTriangle>,
    /// For each of `triangles`, its index in the input.
    pub order: Vec<u32>,
}

/// A tree over boxes: leaves index `order`, which holds each slot's input index.
pub struct Tree {
    pub nodes: Vec<BvhNode>,
    pub order: Vec<u32>,
}

type Box3 = ([f32; 3], [f32; 3]);

/// A BLAS over `triangles`, reordered to match its leaves.
pub fn build(triangles: Vec<GpuTriangle>) -> BvhBuild {
    let boxes: Vec<Box3> = triangles.iter().map(triangle_box).collect();
    let centroids: Vec<[f32; 3]> =
        triangles.iter().map(|t| std::array::from_fn(|k| (t.v0[k] + t.v1[k] + t.v2[k]) / 3.0)).collect();
    let tree = build_tree(&boxes, &centroids, LEAF_SIZE, MAX_BVH_DEPTH);
    BvhBuild { triangles: tree.order.iter().map(|&i| triangles[i as usize]).collect(), nodes: tree.nodes, order: tree.order }
}

/// The TLAS over instance world boxes: one instance per leaf.
pub fn build_tlas(boxes: &[Box3]) -> Tree {
    let centroids: Vec<[f32; 3]> = boxes.iter().map(|(lo, hi)| std::array::from_fn(|k| (lo[k] + hi[k]) * 0.5)).collect();
    build_tree(boxes, &centroids, 1, MAX_TLAS_DEPTH)
}

/// Moves `tree`'s boxes to `boxes` (the same primitives, moved) without changing its shape: the
/// leaves take their primitive's box and every parent the union of its children's.
pub fn refit(tree: &mut Tree, boxes: &[Box3]) {
    let order = &tree.order;
    refit_nodes(&mut tree.nodes, |first, count| order[first..first + count].iter().map(|&p| boxes[p as usize]).fold(EMPTY, union));
}

/// Refits a BLAS (`BvhBuild::nodes`) to its triangles' corners, moved in place (same order, e.g. a
/// skinned mesh's new pose). Refits keep the tree built for the old positions, so traversal slows
/// as the shape drifts from it.
pub fn refit_blas(nodes: &mut [BvhNode], corners: &[[[f32; 3]; 3]]) {
    let corner_box = |c: &[[f32; 3]; 3]| -> Box3 {
        (std::array::from_fn(|k| c[0][k].min(c[1][k]).min(c[2][k])), std::array::from_fn(|k| c[0][k].max(c[1][k]).max(c[2][k])))
    };
    refit_nodes(nodes, |first, count| corners[first..first + count].iter().map(corner_box).fold(EMPTY, union));
}

/// Parents come before their children, so one pass from the end reaches each child before its
/// parent. `leaf` gives the box of a leaf's primitives (first slot, count).
fn refit_nodes(nodes: &mut [BvhNode], leaf: impl Fn(usize, usize) -> Box3) {
    for index in (0..nodes.len()).rev() {
        let node = nodes[index];
        let (lo, hi) = if node.right_or_prim_count & LEAF_FLAG != 0 {
            leaf(node.left_or_first_prim as usize, (node.right_or_prim_count & !LEAF_FLAG) as usize)
        } else {
            let [l, r] = [node.left_or_first_prim, node.right_or_prim_count].map(|c| nodes[c as usize]);
            union((l.aabb_min, l.aabb_max), (r.aabb_min, r.aabb_max))
        };
        nodes[index].aabb_min = lo;
        nodes[index].aabb_max = hi;
    }
}

const EMPTY: Box3 = ([f32::MAX; 3], [f32::MIN; 3]);

fn triangle_box(t: &GpuTriangle) -> Box3 {
    (std::array::from_fn(|k| t.v0[k].min(t.v1[k]).min(t.v2[k])), std::array::from_fn(|k| t.v0[k].max(t.v1[k]).max(t.v2[k])))
}

fn union((a_lo, a_hi): Box3, (b_lo, b_hi): Box3) -> Box3 {
    (std::array::from_fn(|k| a_lo[k].min(b_lo[k])), std::array::from_fn(|k| a_hi[k].max(b_hi[k])))
}

fn build_tree(boxes: &[Box3], centroids: &[[f32; 3]], leaf_size: u32, max_depth: u32) -> Tree {
    if boxes.is_empty() {
        return Tree { nodes: vec![], order: vec![] };
    }
    let mut order: Vec<u32> = (0..boxes.len() as u32).collect();
    let mut nodes: Vec<BvhNode> = Vec::with_capacity(boxes.len() * 2);
    let mut builder = Builder { boxes, centroids, leaf_size, max_depth, order: &mut order, nodes: &mut nodes };
    builder.node(0, boxes.len() as u32, 1);
    Tree { nodes, order }
}

struct Builder<'a> {
    boxes: &'a [Box3],
    centroids: &'a [[f32; 3]],
    leaf_size: u32,
    max_depth: u32,
    order: &'a mut Vec<u32>,
    nodes: &'a mut Vec<BvhNode>,
}

impl Builder<'_> {
    fn node(&mut self, start: u32, end: u32, depth: u32) -> u32 {
        let node_idx = self.nodes.len() as u32;
        self.nodes.push(BvhNode::zeroed());

        let count = end - start;
        let mut aabb_min = [f32::MAX; 3];
        let mut aabb_max = [f32::MIN; 3];
        for &p in &self.order[start as usize..end as usize] {
            let (lo, hi) = self.boxes[p as usize];
            for k in 0..3 {
                aabb_min[k] = aabb_min[k].min(lo[k]);
                aabb_max[k] = aabb_max[k].max(hi[k]);
            }
        }

        if count <= self.leaf_size {
            self.nodes[node_idx as usize] =
                BvhNode { aabb_min, left_or_first_prim: start, aabb_max, right_or_prim_count: LEAF_FLAG | count };
            return node_idx;
        }

        // Levels a balanced subtree of `n` primitives needs below its root.
        let leaf_size = self.leaf_size;
        let levels = |n: u32| n.div_ceil(leaf_size).next_power_of_two().trailing_zeros();
        let max_depth = self.max_depth;
        let prims = &mut self.order[start as usize..end as usize];
        let left_count = sah_split(self.boxes, self.centroids, prims)
            .filter(|&left| depth + 1 + levels(left.max(count - left)) <= max_depth)
            .unwrap_or_else(|| median_split(self.centroids, prims));
        let mid = start + left_count;

        let left = self.node(start, mid, depth + 1);
        let right = self.node(mid, end, depth + 1);
        self.nodes[node_idx as usize] = BvhNode { aabb_min, left_or_first_prim: left, aabb_max, right_or_prim_count: right };
        node_idx
    }
}

/// Splits `prims` in half along the longest axis of their centroids; returns the left half's
/// size. Keeps the tree within `MAX_BVH_DEPTH` where the SAH's split would go too deep.
fn median_split(centroids: &[[f32; 3]], prims: &mut [u32]) -> u32 {
    let mut cen_min = [f32::MAX; 3];
    let mut cen_max = [f32::MIN; 3];
    for &p in prims.iter() {
        for (k, &c) in centroids[p as usize].iter().enumerate() {
            cen_min[k] = cen_min[k].min(c);
            cen_max[k] = cen_max[k].max(c);
        }
    }
    let axis = (0..3).max_by(|&a, &b| (cen_max[a] - cen_min[a]).total_cmp(&(cen_max[b] - cen_min[b]))).unwrap_or(0);
    let mid = prims.len() / 2;
    prims.select_nth_unstable_by(mid, |&a, &b| centroids[a as usize][axis].total_cmp(&centroids[b as usize][axis]));
    mid as u32
}

/// Bins per axis for `sah_split`.
const SAH_BINS: usize = 16;

fn area(min: [f32; 3], max: [f32; 3]) -> f32 {
    let d = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
    if d[0] < 0.0 {
        return 0.0;
    }
    d[0] * d[1] + d[1] * d[2] + d[2] * d[0]
}

/// Partitions `prims` at the binned surface area heuristic's best split over all three axes and
/// returns how many went left, or `None` when no split separates them (the caller splits at the
/// median).
fn sah_split(boxes: &[Box3], centroids: &[[f32; 3]], prims: &mut [u32]) -> Option<u32> {
    let mut cen_min = [f32::MAX; 3];
    let mut cen_max = [f32::MIN; 3];
    for &p in prims.iter() {
        let c = centroids[p as usize];
        for k in 0..3 {
            cen_min[k] = cen_min[k].min(c[k]);
            cen_max[k] = cen_max[k].max(c[k]);
        }
    }
    let bin_of = |axis: usize, p: u32| -> usize {
        let extent = cen_max[axis] - cen_min[axis];
        (((centroids[p as usize][axis] - cen_min[axis]) / extent * SAH_BINS as f32) as usize).min(SAH_BINS - 1)
    };
    let mut best: Option<(f32, usize, usize)> = None;
    for axis in 0..3 {
        if cen_max[axis] - cen_min[axis] <= 1e-6 {
            continue;
        }
        let mut bins = [([f32::MAX; 3], [f32::MIN; 3], 0u32); SAH_BINS];
        for &p in prims.iter() {
            let bin = &mut bins[bin_of(axis, p)];
            let (lo, hi) = boxes[p as usize];
            for k in 0..3 {
                bin.0[k] = bin.0[k].min(lo[k]);
                bin.1[k] = bin.1[k].max(hi[k]);
            }
            bin.2 += 1;
        }
        // Cost of splitting after bin i: area × count on each side.
        let mut right_cost = [0f32; SAH_BINS];
        let (mut rmin, mut rmax, mut rcount) = ([f32::MAX; 3], [f32::MIN; 3], 0u32);
        for i in (1..SAH_BINS).rev() {
            for k in 0..3 {
                rmin[k] = rmin[k].min(bins[i].0[k]);
                rmax[k] = rmax[k].max(bins[i].1[k]);
            }
            rcount += bins[i].2;
            right_cost[i - 1] = area(rmin, rmax) * rcount as f32;
        }
        let (mut lmin, mut lmax, mut lcount) = ([f32::MAX; 3], [f32::MIN; 3], 0u32);
        for i in 0..SAH_BINS - 1 {
            for k in 0..3 {
                lmin[k] = lmin[k].min(bins[i].0[k]);
                lmax[k] = lmax[k].max(bins[i].1[k]);
            }
            lcount += bins[i].2;
            if lcount == 0 || lcount as usize == prims.len() {
                continue;
            }
            let cost = area(lmin, lmax) * lcount as f32 + right_cost[i];
            if best.is_none_or(|(c, ..)| cost < c) {
                best = Some((cost, axis, i));
            }
        }
    }
    let (_, axis, split) = best?;
    let mut left = 0;
    for i in 0..prims.len() {
        if bin_of(axis, prims[i]) <= split {
            prims.swap(i, left);
            left += 1;
        }
    }
    Some(left as u32)
}

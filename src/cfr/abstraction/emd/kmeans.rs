/*! Parallel K-Means++ Clustering with Pluggable Distance Metrics (1D EMD / OCHS L2). */

use std::time::Instant;

use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::SmallRng;
use rayon::prelude::*;

/** Cluster quality and occupancy report for a single street. */
#[derive(Debug, Clone, Copy, Default)]
pub struct StreetClusterReport {
    pub samples: usize,
    pub avg_distortion: f64,
    pub min_cluster_count: usize,
    pub max_cluster_count: usize,
    pub empty_clusters: usize,
    pub elapsed_secs: f64,
}

/** Clusters `points` into `k` sorted centroids via K-Means++ seeding and parallel Lloyd updates. */
pub(super) fn kmeans_pp_cluster<const D: usize, FDist, FMean>(
    points: &[[f32; D]],
    k: usize,
    iters: usize,
    seed: u64,
    dist_fn: FDist,
    mean_fn: FMean,
) -> (Vec<[f32; D]>, Vec<f32>, Vec<u8>, StreetClusterReport)
where
    FDist: Fn(&[f32; D], &[f32; D]) -> f32 + Sync,
    FMean: Fn(&[f32; D]) -> f32 + Sync,
{
    let t0 = Instant::now();
    let n = points.len();
    assert!(n >= k && k > 0 && k <= 255);

    /* 1. K-Means++ seeding on up to 65,536 evenly strided samples */
    let seed_cap = n.min(65_536);
    let step = (n / seed_cap).max(1);
    let seed_pts: Vec<[f32; D]> = (0..n)
        .step_by(step)
        .take(seed_cap)
        .map(|i| points[i])
        .collect();
    let m = seed_pts.len();
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut centroids = Vec::with_capacity(k);
    centroids.push(seed_pts[rng.random_range(0..m)]);
    let mut min_d2 = vec![f32::INFINITY; m];

    for _ in 1..k {
        let last_c = &centroids[centroids.len() - 1];
        let total_d2: f64 = min_d2
            .par_iter_mut()
            .zip(seed_pts.par_iter())
            .map(|(md, pt)| {
                let d = dist_fn(pt, last_c);
                let d2 = d * d;
                if d2 < *md {
                    *md = d2;
                }
                f64::from(*md)
            })
            .sum();
        if total_d2 <= 1e-12 {
            centroids.push(seed_pts[rng.random_range(0..m)]);
            continue;
        }
        let target = rng.random::<f64>() * total_d2;
        let mut acc = 0.0f64;
        let mut pick = m - 1;
        for (idx, &d2) in min_d2.iter().enumerate() {
            acc += f64::from(d2);
            if acc >= target {
                pick = idx;
                break;
            }
        }
        centroids.push(seed_pts[pick]);
    }

    /* 2. Parallel Lloyd iterations with empty-cluster farthest-point reseeding */
    let mut assignments = vec![0u8; n];
    let mut total_dist = 0.0f64;
    let mut counts = vec![0usize; k];

    for _ in 0..iters.max(1) {
        let c_ref = &centroids;
        let (chunk_sums, chunk_counts, dist_sum, farthest) = points
            .par_chunks(4096)
            .zip(assignments.par_chunks_mut(4096))
            .map(|(p_chunk, a_chunk)| {
                let mut sums = vec![[0.0f64; D]; k];
                let mut cnts = vec![0usize; k];
                let mut dsum = 0.0f64;
                let mut far = (0.0f32, 0usize);
                for (local_i, (pt, asgn)) in p_chunk.iter().zip(a_chunk.iter_mut()).enumerate() {
                    let mut best_c = 0usize;
                    let mut best_d = f32::INFINITY;
                    for (ci, cent) in c_ref.iter().enumerate() {
                        let d = dist_fn(pt, cent);
                        if d < best_d {
                            best_d = d;
                            best_c = ci;
                        }
                    }
                    *asgn = best_c as u8;
                    cnts[best_c] += 1;
                    let s_row = &mut sums[best_c];
                    for d_idx in 0..D {
                        s_row[d_idx] += f64::from(pt[d_idx]);
                    }
                    dsum += f64::from(best_d);
                    if best_d > far.0 {
                        far = (best_d, local_i);
                    }
                }
                let far_pt = p_chunk[far.1];
                (sums, cnts, dsum, (far.0, far_pt))
            })
            .reduce(
                || {
                    (
                        vec![[0.0f64; D]; k],
                        vec![0usize; k],
                        0.0f64,
                        (0.0f32, points[0]),
                    )
                },
                |mut a, b| {
                    for ci in 0..k {
                        a.1[ci] += b.1[ci];
                        for d_idx in 0..D {
                            a.0[ci][d_idx] += b.0[ci][d_idx];
                        }
                    }
                    a.2 += b.2;
                    if b.3.0 > a.3.0 {
                        a.3 = b.3;
                    }
                    a
                },
            );

        total_dist = dist_sum;
        counts = chunk_counts;
        for ci in 0..k {
            let cnt = counts[ci];
            if cnt == 0 {
                centroids[ci] = farthest.1;
            } else {
                let inv = 1.0 / cnt as f64;
                for d_idx in 0..D {
                    centroids[ci][d_idx] = (chunk_sums[ci][d_idx] * inv) as f32;
                }
            }
        }
    }

    /* 3. Sort centroids ascending by mean EHS/OCHS and remap assignments */
    let mut order: Vec<(usize, f32)> = centroids
        .iter()
        .enumerate()
        .map(|(i, c)| (i, mean_fn(c)))
        .collect();
    order.sort_by(|a, b| a.1.total_cmp(&b.1));

    let mut old_to_new = vec![0u8; k];
    let mut sorted_centroids = Vec::with_capacity(k);
    let mut sorted_means = Vec::with_capacity(k);
    let mut sorted_counts = vec![0usize; k];
    for (new_id, &(old_id, mean_v)) in order.iter().enumerate() {
        old_to_new[old_id] = new_id as u8;
        sorted_centroids.push(centroids[old_id]);
        sorted_means.push(mean_v);
        sorted_counts[new_id] = counts[old_id];
    }
    assignments.par_iter_mut().for_each(|a| {
        *a = old_to_new[*a as usize];
    });

    let min_c = *sorted_counts.iter().min().unwrap_or(&0);
    let max_c = *sorted_counts.iter().max().unwrap_or(&0);
    let empty_c = sorted_counts.iter().filter(|&&c| c == 0).count();
    let report = StreetClusterReport {
        samples: n,
        avg_distortion: total_dist / n as f64,
        min_cluster_count: min_c,
        max_cluster_count: max_c,
        empty_clusters: empty_c,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    };
    (sorted_centroids, sorted_means, assignments, report)
}

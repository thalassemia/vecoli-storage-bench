// Sketch: compaction as a separate per-cell task in vEcoli's Nextflow workflow.
//
// The sim's ZarrEmitter writes its batches to a staging store
// ({publishDir}/{exp}/_staging/...agent_id=X.zarr, ~1,160 objects). This task
// rewrites the finished cell into one object per cell
// ({publishDir}/{exp}/history_zarr/...agent_id=X.zarr.zip) and deletes the
// staging store.
//
// Wiring (runscripts/workflow.py): today every `sim*.out.metadata` channel is
// mixed into `simCh`, which drives analysisSingle and the multi* groupTuple
// channels. Route the mixed channel through compactCell first:
//
//     simGen0.out.metadata.mix(sim_1.out.metadata, sim_2.out.metadata, ...).set { simMetaCh }
//     compactCell(simMetaCh).set { simCh }
//
// - Next generation: unaffected. nextGen0/nextGen1 are separate outputs of
//   `sim`, so daughters start as soon as the mother's sim finishes.
// - Analyses: each cell's metadata tuple only reaches simCh after that cell is
//   compacted, so analysisSingle and every groupTuple (multiGeneration, etc.)
//   waits for compaction. `mix` streams, so compaction starts per cell as soon
//   as its sim ends; it does not wait for the whole generation.
// - Idempotent and retry-safe: compact_cell removes stale outputs first, and
//   the zip is published with a single PUT (cloud) or os.replace (local),
//   so readers never see a partial cell. Staging is only deleted after the
//   publish succeeds, so a failed task can simply be retried.

process compactCell {
    label "compact"            // e.g. cpus 1, memory 2.GB (measured peak ~0.9 GB at 1 thread)
    errorStrategy "retry"
    maxRetries 2

    tag { "variant=${variant}/seed=${lineage_seed}/generation=${generation}/agent_id=${agent_id}" }

    input:
    tuple val(sim_data_uri), val(sim_data_hash), val(experiment_id), val(variant), val(lineage_seed), val(generation), val(agent_id)

    output:
    // Same tuple, unchanged, so downstream analysis wiring does not change.
    tuple val(sim_data_uri), val(sim_data_hash), val(experiment_id), val(variant), val(lineage_seed), val(generation), val(agent_id)

    script:
    def rel = "experiment_id=${experiment_id}/variant=${variant}/lineage_seed=${lineage_seed}/generation=${generation}/agent_id=${agent_id}"
    def src = "${params.publishDir}/${experiment_id}/_staging/${rel}.zarr"
    def dst = "${params.publishDir}/${experiment_id}/history_zarr/${rel}.zarr.zip"
    """
    python -m bench.zarr_compact --src "${src}" --dst "${dst}" --store zip --workers ${task.cpus} --delete-src
    """
}

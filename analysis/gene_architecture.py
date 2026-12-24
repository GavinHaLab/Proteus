"""Held-out accuracy against gene architecture and human-mouse cross-mapping (Validation_Patient/GeneArchitecture)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from analysis import estimands as est
from analysis import plot_utils as plots
from analysis.cohorts import HELD_OUT_PATIENT_COHORTS, PROJECT_ROOT
from analysis.common import RunSettings, write_table
from analysis.comparators import Benchmark, load_benchmark, method_path

__all__ = ["MEASURES", "MOUSE_READS_PATH", "gene_architecture_inputs", "architecture_table", "measure_bins", "run_gene_architecture"]

MANE_PATH = PROJECT_ROOT / "reference" / "MANE.GRCh38.v1.3.UniversalReference.tsv"
EXON_PATH = PROJECT_ROOT / "reference" / "MANE.GRCh38.v1.3.Select.exons.tsv.gz"
# Kluin et al. 2018 (XenofilteR), Additional file 1: reads of three mouse strains that map to each human gene.
MOUSE_READS_PATH = PROJECT_ROOT / "reference" / "12859_2018_2353_MOESM1_ESM_genes.tsv"
_MOUSE_STRAIN_COLUMNS = ("BALB_count$records", "C57BL_count$records", "NOD_S_count$records")
MOUSE_READS = "mouse_reads_per_kb"
# Measure -> axis label, in the order of the figure rows.
MEASURES: Dict[str, str] = {
    "exon_count": "Number of exons, decile",
    "genomic_span_bp": "Transcript length (genomic span), decile",
    "exonic_bp": "mRNA length (total exonic bp), decile",
    "mean_exon_size_bp": "Mean exon size, decile",
    "exonic_fraction": "Exonic fraction of the transcript span, decile",
    MOUSE_READS: "Mouse reads per kb mapping to the human gene (Kluin et al.); none, then quintiles",
}
N_BINS = 10
N_MOUSE_READ_BINS = 5
_METRICS = {"gvw_rho": "\u03c1GVW", "mae": "MAE, log2(CPM+1)"}


def gene_architecture_inputs() -> List[Path]:
    """Files the gene-architecture analysis reads, present or pending."""
    return [MANE_PATH, EXON_PATH, MOUSE_READS_PATH, *[method_path("Proteus", cohort) for cohort in HELD_OUT_PATIENT_COHORTS]]


def _mouse_reads_per_kb(path: Path) -> pd.Series:
    """Mean over the three strains of the mouse reads mapping to each human gene, per kb of the region they were counted over.

    The division by the counted width separates sequence similarity from gene
    length, which has its own rows. A gene listed more than once is pooled
    over its entries.
    """
    table = pd.read_csv(path, sep="\t")
    missing = {"GeneName", "width", *_MOUSE_STRAIN_COLUMNS}.difference(table.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}.")
    columns = ["width", *_MOUSE_STRAIN_COLUMNS]
    pooled = table.groupby("GeneName")[columns].sum(min_count=1)
    pooled = pooled.loc[table[columns].notna().all(axis=1).groupby(table["GeneName"]).all() & pooled["width"].gt(0)]
    return (pooled[list(_MOUSE_STRAIN_COLUMNS)].mean(axis=1) / (pooled["width"] / 1000.0)).rename(MOUSE_READS)


def architecture_table(mane_path: Path = MANE_PATH, mouse_reads_path: Path = MOUSE_READS_PATH,
                       exon_path: Path = EXON_PATH) -> pd.DataFrame:
    """MANE Select GTF coordinates are 1-based inclusive, including untranslated exon bases."""
    table = pd.read_csv(mane_path, sep="\t").set_index("symbol", verify_integrity=True)
    coords = pd.read_csv(exon_path, sep="\t", dtype={"start": int, "end": int}).sort_values(["RefSeq_nuc", "start"])
    groups = coords.groupby("RefSeq_nuc")
    if (coords["start"].lt(1).any() or coords["end"].lt(coords["start"]).any()
            or coords["start"].le(groups["end"].shift()).any()):
        raise ValueError(f"{exon_path}: expected positive, ordered, nonoverlapping MANE exons")
    coords["bp"] = coords["end"] - coords["start"] + 1
    totals = groups.agg(first_bp=("start", "min"), last_bp=("end", "max"), exons=("bp", "size"), bp=("bp", "sum"))
    table = table.join(totals, on="RefSeq_nuc", validate="one_to_one")
    if not (table.first_bp.eq(table.chr_start) & table.last_bp.eq(table.chr_end)).all():
        raise ValueError(f"{exon_path}: missing or mismatched MANE Select transcript coordinates")
    span = table.last_bp - table.first_bp + 1
    exons, exonic = table.exons, table.bp
    measures = pd.DataFrame({
        "exon_count": exons, "genomic_span_bp": span, "exonic_bp": exonic, "mean_exon_size_bp": exonic / exons,
        "exonic_fraction": exonic / span,
    }).rename_axis("gene")
    return measures.join(_mouse_reads_per_kb(mouse_reads_path), how="left")[list(MEASURES)]


def measure_bins(values: pd.Series, measure: str) -> Tuple[pd.Series, List[str]]:
    """Bin label of every gene for one measure, and the bin order.

    Bins are equal-count groups by rank, fixed before any outcome is looked
    at; ties (exon counts repeat) are split in table order so that every bin
    exists. More than half of the genes have no mouse read at all, so that
    measure has a bin of its own for them and quintiles of the rest.
    """
    labels = pd.Series(np.nan, index=values.index, dtype=object)
    if measure == MOUSE_READS:
        order = ["none", *[f"Q{index}" for index in range(1, N_MOUSE_READ_BINS + 1)]]
        positive = values > 0
        labels[values == 0] = "none"
        labels[positive] = pd.qcut(values[positive].rank(method="first"), N_MOUSE_READ_BINS, labels=order[1:]).astype(object)
        return labels, order
    order = [f"D{index}" for index in range(1, N_BINS + 1)]
    finite = values.notna()
    labels[finite] = pd.qcut(values[finite].rank(method="first"), N_BINS, labels=order).astype(object)
    return labels, order


def _bin_accuracy(benchmark: Benchmark, architecture: pd.DataFrame, settings: RunSettings) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """rho-GVW and mean absolute error of Proteus within every bin of every measure, with patient-resampled intervals.

    Each draw recomputes the within-gene correlations and the truth-variance
    weights from its own patients, then averages them within the fixed bins;
    the error of a bin is the per-patient mean absolute error over its genes,
    averaged over patients.
    """
    cohort = benchmark.dataset
    truth, prediction = benchmark.truth, benchmark.scores["Proteus"]
    genes = pd.Index(benchmark.genes, name="gene")
    design = est.cluster_design(benchmark.samples["unit"].to_numpy(), benchmark.samples["stratum"].to_numpy())
    measures = architecture.reindex(genes)

    bins: Dict[str, pd.Series] = {}
    orders: Dict[str, List[str]] = {}
    for measure in MEASURES:
        bins[measure], orders[measure] = measure_bins(measures[measure], measure)
    cells = [(measure, label) for measure in MEASURES for label in orders[measure]]
    rows_of_cell = {cell: np.flatnonzero((bins[cell[0]] == cell[1]).to_numpy()) for cell in cells}
    mouse = bins[MOUSE_READS]
    rows_of_cell.update({
        ("mapping", "all_annotated"): np.flatnonzero(mouse.notna()),
        ("mapping", "exclude_positive_Q5"): np.flatnonzero(mouse.notna() & mouse.ne("Q5")),
        ("mapping", "zero"): np.flatnonzero(mouse.eq("none")),
    })
    # Per-unit error of each cell does not depend on the draw: a draw only reweights the units.
    unit_mae = {
        cell: est.unit_means(est.sample_errors(truth[rows], prediction[rows])["mae"], design) for cell, rows in rows_of_cell.items()
    }

    def statistic(draw: np.ndarray) -> Dict[str, float]:
        columns = est.draw_columns(design, draw)
        drawn_truth = truth[:, columns]
        correlation = est.gene_spearman(drawn_truth, prediction[:, columns]).rho
        weights = est.truth_variance(drawn_truth)
        values: Dict[str, float] = {}
        for cell, rows in rows_of_cell.items():
            key = "|".join(cell)
            values[f"gvw_rho|{key}"] = est.weighted_gene_mean(correlation[rows], weights[rows])
            values[f"mae|{key}"] = float(np.nanmean(unit_mae[cell][draw]))
            if cell[0] == "mapping" and cell[1] != "all_annotated":
                for metric in _METRICS:
                    values[f"delta_{metric}|{key}"] = values[f"{metric}|{key}"] - values[f"{metric}|mapping|all_annotated"]
        return values

    summary = est.paired_cluster_bootstrap(statistic, design, settings.n_draws, settings.seed, settings.n_workers)
    summary[["metric", "measure", "bin"]] = summary["statistic"].str.split("|", expand=True)
    summary["n_genes"] = [len(rows_of_cell[(measure, label)]) for measure, label in zip(summary["measure"], summary["bin"])]
    mapping = summary["measure"].eq("mapping")
    sensitivity = summary.loc[mapping].drop(columns=["statistic", "measure"]).rename(columns={"bin": "gene_set"})
    sensitivity.insert(0, "cohort", cohort)
    summary = summary.loc[~mapping].copy()
    for bound in ("min", "max"):
        summary[f"bin_{bound}"] = [
            measures[measure].iloc[rows_of_cell[(measure, label)]].agg(bound)
            for measure, label in zip(summary["measure"], summary["bin"])
        ]
    summary.insert(0, "cohort", cohort)
    gene_bins = measures.join(pd.DataFrame(bins).add_suffix("_bin")).reset_index()
    gene_bins.insert(0, "cohort", cohort)
    return summary.drop(columns="statistic"), gene_bins, sensitivity


def run_gene_architecture(settings: RunSettings) -> List[str]:
    """Whether held-out accuracy depends on gene architecture or on human-mouse sequence similarity.

    One row per measure, rho-GVW and mean absolute error per bin, the three
    cohorts side by side. The patient cohorts hold no mouse DNA, so an association with the
    cross-species read density would be a trait the model learned from the
    xenograft training data.
    """
    out_dir = settings.section_dir("Validation_Patient/GeneArchitecture")
    architecture = architecture_table()
    populations = [load_benchmark(cohort, ["Proteus"], settings.cache_dir) for cohort in HELD_OUT_PATIENT_COHORTS]
    accuracy, gene_bins, sensitivity = zip(*[_bin_accuracy(population, architecture, settings) for population in populations])
    write_table(pd.concat(sensitivity, ignore_index=True), out_dir / "cross_mapping_sensitivity.tsv")
    table = pd.concat(accuracy, ignore_index=True)
    write_table(pd.concat(gene_bins, ignore_index=True), out_dir / "gene_bins.tsv")
    table["measure_label"] = table["measure"].map(MEASURES)
    table["metric_label"] = table["metric"].map(_METRICS)
    # Tied values may straddle bins. Show observed extrema rather than theoretical quantiles.
    labels = {}
    for (measure, label), group in table.groupby(["measure", "bin"], sort=False):
        ranges = []
        for cohort in HELD_OUT_PATIENT_COHORTS:
            bounds = group.loc[group["cohort"].eq(cohort)].iloc[0]
            low, high = bounds["bin_min"], bounds["bin_max"]
            if pd.isna(low):
                ranges.append("absent")
                continue
            fmt = ".0f" if measure in ("exon_count", "genomic_span_bp", "exonic_bp") else ".3g"
            start, end = (format(value, ".0f" if value >= 1000 else fmt) for value in (low, high))
            ranges.append(start if low == high else f"{start}\u2013{end}")
        labels[measure, label] = "\n".join([label, *(ranges[:1] if len(set(ranges)) == 1 else ranges)])
    table["bin_label"] = [labels[measure, label] for measure, label in zip(table["measure"], table["bin"])]
    row_x_order = {MEASURES[measure]: list(pd.unique(table.loc[table["measure"] == measure, "bin_label"])) for measure in MEASURES}
    plots.interval_grid(
        table, str(out_dir / "accuracy_by_gene_architecture"), row="measure_label",
        row_order=list(MEASURES.values()), column="metric_label", column_order=list(_METRICS.values()), x="bin_label", row_x_order=row_x_order,
        series="cohort", series_order=list(HELD_OUT_PATIENT_COHORTS),
        title="Held-out accuracy by gene architecture (95% CI, patients resampled)",
    )
    matched = int(architecture[MOUSE_READS].notna().sum())
    return [f"{matched:,} of {len(architecture):,} reference genes have a cross-species read count; {int((architecture[MOUSE_READS] == 0).sum()):,} of them have none"]

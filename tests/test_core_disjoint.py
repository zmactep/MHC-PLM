import gzip

from mhc2_plm.core_disjoint import build_core_disjoint


def _write_rows(path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(row + "\n")


def _row(task: str, peptide: str, target: float) -> str:
    return f"{task}\t{peptide}\t{target}\tXXXXXXXXXXXX\tALLELE\tABCDEFGHIJKLMNOP"


def test_build_core_disjoint_filters_shared_nine_mers_and_tracks_fixed_rows(tmp_path) -> None:
    prepared = tmp_path / "prepared"
    train = _row("ba", "ABCDEFGHIJK", 0.9)
    shared = _row("ba", "XXABCDEFGHIYY", 0.8)
    disjoint = _row("ba", "LMNOPQRSTUV", 0.7)
    semantically_duplicate = disjoint.replace("\t0.7\t", "\t0.700000000\t")
    _write_rows(prepared / "partitions/ba/fold2/shard.tsv.gz", [train])
    _write_rows(prepared / "partitions/el/fold2/shard.tsv.gz", [])
    _write_rows(
        prepared / "partitions/ba/fold1/shard.tsv.gz",
        [shared, disjoint, semantically_duplicate],
    )
    _write_rows(prepared / "partitions/el/fold1/shard.tsv.gz", [_row("el", "VWYWVYWVYWV", 1)])
    _write_rows(prepared / "validation-fold1/eval.tsv.gz", [disjoint])

    audit, manifest = build_core_disjoint(
        prepared_root=prepared,
        output_root=prepared / "core-disjoint-fold1",
        audit_output=tmp_path / "audit.json",
    )

    assert audit["shared_9mer_audit"]["test_peptides_with_train_9mer"] == 1
    assert manifest["tasks"]["ba"]["rows"] == 2
    assert manifest["model_selection_exclusion"]["ba"]["rows"] == 2
    assert manifest["tasks"]["ba"]["rows_after_model_selection_exclusion"] == 0

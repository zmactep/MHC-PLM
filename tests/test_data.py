from __future__ import annotations

import csv
import gzip
import tarfile
from pathlib import Path

from mhc2_plm.data import (
    AlleleResolver,
    Example,
    deterministic_gzip_text,
    discover_partitions,
    iter_prepared_file,
    safe_extract,
    serialize_example,
    sha256,
)
from mhc2_plm.dataset import ShardedIterableDataset


def test_discovers_zero_based_netmhciipan_43_folds(tmp_path: Path) -> None:
    for index in range(5):
        for task in ("ba", "el"):
            (tmp_path / f"c{index:03d}_{task}").write_text("row\n", encoding="utf-8")

    partitions = discover_partitions(tmp_path)

    assert partitions["ba"][1].name == "c000_ba"
    assert partitions["el"][5].name == "c004_el"


def test_resolver_handles_samples_aliases_and_deduplication(tmp_path: Path) -> None:
    pseudo = tmp_path / "pseudo.dat"
    pseudo.write_text(
        "DRB1_0101 AAAAAAAAA\nHLA-DPA10103-DPB10201 CCCCCCCCC\n",
        encoding="utf-8",
    )
    allelelist = tmp_path / "allelelist"
    allelelist.write_text(
        "sample DRB1_0101,HLA-DPA10103-DPB10201,DRB1_0101\n",
        encoding="utf-8",
    )
    resolver = AlleleResolver.from_files(pseudo, allelelist)

    names, sequences = resolver.resolve("sample") or ((), ())

    assert names == ("DRB1_0101", "HLA-DPA10103-DPB10201")
    assert sequences == ("AAAAAAAAA", "CCCCCCCCC")
    assert resolver.resolve("HLA-DRB1*01:01") == (("DRB1_0101",), ("AAAAAAAAA",))


def test_prepared_gzip_is_deterministic_and_round_trips(tmp_path: Path) -> None:
    example = Example(
        task="el",
        peptide="ACDEFGHIKLM",
        target=1.0,
        context="NNNNNNCCCCCC",
        allele_names=("DRB1_0101",),
        mhc_sequences=("ACDEFGHIKLMNPQRSTVWY",),
    )
    paths = [tmp_path / "one.tsv.gz", tmp_path / "two.tsv.gz"]
    for path in paths:
        with deterministic_gzip_text(path) as stream:
            csv.writer(stream, delimiter="\t", lineterminator="\n").writerow(
                serialize_example(example)
            )

    assert sha256(paths[0]) == sha256(paths[1])
    assert list(iter_prepared_file(paths[0])) == [example]


def test_safe_extract_accepts_uncompressed_tar_with_gz_suffix(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "c000_ba").write_text("row\n", encoding="utf-8")
    archive = tmp_path / "source.tar.gz"
    with tarfile.open(archive, "w") as bundle:
        bundle.add(source / "c000_ba", arcname="c000_ba")

    root = safe_extract(archive, tmp_path / "extracted")

    assert (root / "c000_ba").read_text(encoding="utf-8") == "row\n"


def test_sharded_eval_dataset_excludes_model_selection_examples(tmp_path: Path) -> None:
    kept = Example(
        task="ba",
        peptide="ACDEFGHIKLM",
        target=0.2,
        context="XXXXXXXXXXXX",
        allele_names=("DRB1_0101",),
        mhc_sequences=("ACDEFGHIKLMNPQRSTVWY",),
    )
    excluded = Example(
        task="ba",
        peptide="LMNPQRSTVWY",
        target=0.8,
        context="XXXXXXXXXXXX",
        allele_names=("DRB1_0101",),
        mhc_sequences=("ACDEFGHIKLMNPQRSTVWY",),
    )
    path = tmp_path / "fold.tsv.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(serialize_example(kept))
        writer.writerow(serialize_example(excluded))

    dataset = ShardedIterableDataset(
        [path],
        seed=1,
        shuffle_buffer=1,
        training=False,
        exclude=frozenset({excluded}),
    )

    assert list(dataset) == [kept]

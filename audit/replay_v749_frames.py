"""Rebuild the masked Census audit's two score frames from published frozen weights."""

import argparse
import csv
import json
import shutil
import tarfile
from pathlib import Path
from zipfile import ZipFile

from prepare_v749 import PROTOCOL, save_frame

import numpy as np


def read_rows(source, requested):
    rows = {}
    with ZipFile(source) as archive, archive.open("census.tar.gz") as compressed:
        with tarfile.open(fileobj=compressed, mode="r|gz") as stream:
            member = stream.next()
            if member.name != "census-income.data":
                raise ValueError("The audit expects the Census training-release member.")
            with stream.extractfile(member) as records:
                for index, row in enumerate(records):
                    if index in requested:
                        fields = next(csv.reader([row.decode("ascii")], skipinitialspace=True))
                        rows[index] = tuple(field.strip() for field in fields)
                        if len(rows) == len(requested):
                            break
    if rows.keys() != requested:
        raise ValueError("One or more frozen evaluation rows are absent.")
    return rows


def frozen_features(fields, dictionary):
    data = np.asarray(fields)
    indicators = {}

    def flag(part):
        column, operator, value = part["source_index"], part["operator"], part["value"]
        key = (column, operator, value)
        if key not in indicators:
            field = data[:, column]
            indicators[key] = field.astype(int) > value if operator == "greater_than" else field == value
        return indicators[key]

    return np.column_stack([
        flag(term["first_component"]) == flag(term["second_component"]) for term in dictionary
    ]).astype(np.int8)


def main(source, destination, frozen):
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    dictionary = json.loads((frozen / "frozen_dictionary.json").read_text(encoding="utf-8"))
    with np.load(frozen / "frozen_v749_weights_and_rows.npz") as data:
        models = dict(zip(data["methods"].tolist(), data["coefficients"], strict=True))
        panels = {panel: tuple(data[f"{panel}_{group}"].tolist() for group in ("controls", "cases"))
                  for panel in ("registered", "disjoint")}
    requested = {index for panel in panels.values() for group in panel for index in group}
    source_rows = read_rows(source, requested)
    expected = json.loads((frozen / "frozen_manifest.json").read_text(encoding="utf-8"))
    codes = ("- 50000.", "50000+.")
    for index, (name, groups) in enumerate(panels.items()):
        for code, group in zip(codes, groups, strict=True):
            if not all(source_rows[row][-1] == code for row in group):
                raise ValueError(f"The labels disagree with the registered class counts for {name}.")
        features = frozen_features([source_rows[row][:-1] for row in groups[0] + groups[1]], dictionary)
        result = save_frame(destination, name, features, groups, models, protocol,
                            protocol["row_shuffle_seed"] + index)
        reference = expected["panels"][name]
        if result["row_role_sha256"] != reference["row_role_sha256"]:
            raise ValueError(f"Evaluation membership differs for {name}.")
        print(f"{name}: rebuilt scores for {len(features)} records", flush=True)
    for name in ("registered_original_auc.json", "frozen_manifest.json"):
        shutil.copyfile(frozen / name, destination / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("census_archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frozen", type=Path, default=Path(__file__).with_name("v749_masked_reveal"))
    arguments = parser.parse_args()
    main(arguments.census_archive, arguments.output, arguments.frozen)

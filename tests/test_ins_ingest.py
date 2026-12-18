from pathlib import Path

import pandas as pd
import pytest

from src.ingest.ins_ingest import load_ins_data

SAMPLE = Path(__file__).resolve().parents[1] / "oxfordrobocar_sample_small/gps/ins.csv"
REQUIRED = [
    "timestamp",
    "velocity_north",
    "velocity_east",
    "velocity_down",
    "roll",
    "pitch",
    "yaw",
]


def test_sample_and_robotcar_positional_headers(tmp_path):
    sample = pd.read_csv(SAMPLE, nrows=2)
    sample.rename(columns={"pitch": "pitch_rad", "timestamp": "timestamp_us"}).to_csv(
        tmp_path / "ins.csv", index=False
    )
    pd.testing.assert_frame_equal(load_ins_data(tmp_path / "ins.csv"), sample[REQUIRED])
    assert list(load_ins_data(SAMPLE).columns) == REQUIRED


@pytest.mark.parametrize("with_extra_columns", [False, True])
def test_missing_required_column_stops_ingestion(tmp_path, with_extra_columns):
    data = pd.read_csv(SAMPLE, nrows=2)[REQUIRED].drop(columns="pitch")
    if with_extra_columns:
        data = data.assign(**{f"extra_{i}": 0 for i in range(10)})
    path = tmp_path / "ins.csv"
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match=r"ins\.csv.*pitch"):
        load_ins_data(path)


def test_read_error_retains_type_and_path(tmp_path):
    path = tmp_path / "broken.csv"
    path.write_text("")
    with pytest.raises(pd.errors.EmptyDataError) as error:
        load_ins_data(path)
    assert any(str(path) in note for note in error.value.__notes__)

    missing = tmp_path / "not-there.csv"
    with pytest.raises(FileNotFoundError) as error:
        load_ins_data(missing)
    assert error.value.filename == str(missing)

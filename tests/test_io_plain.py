"""read_plain, the reader for data not taken on a PPMS."""
import numpy as np
import pytest

import reference
from LongHCPulse.io import read_plain, read_ppms_raw

EXAMPLE_FILE = reference.ROOT / "data" / "NonPPMS" / "YbTi2O7_nonppms_longpulse.dat"

FILE = """\
BEGIN:PULSE:PARAMS
NBinsOn=2
NBinsOff=1
SystemTemp=0.09
Field=1000
END:PULSE:PARAMS
1.0, 0.11, 2E-9
2.0, 0.12, 2E-9
3.0, 0.10, 0

BEGIN:PULSE:PARAMS
SystemTemp=0.5
Field=0
END:PULSE:PARAMS
4.0, 0.6, 3E-9
"""


def read(tmp_path, text=FILE):
    path = tmp_path / "pulses.dat"
    path.write_text(text)
    return read_plain(path)


def test_pulses(tmp_path):
    first, second = read(tmp_path)
    assert first.time.tolist() == [1.0, 2.0, 3.0]
    assert first.recorded_temperature.tolist() == [0.11, 0.12, 0.10]
    assert first.heater_power.tolist() == [2e-9, 2e-9, 0.0]
    assert first.heater_on.tolist() == [True, True, False]
    assert (first.bath_temperature, first.field) == (0.09, 1000.0)
    assert second.time.tolist() == [4.0]
    assert (second.bath_temperature, second.field) == (0.5, 0.0)


def test_no_ppms_specific_content(tmp_path):
    first, _ = read(tmp_path)
    assert first.thermometer_resistance is None
    assert first.ppms_fit is None
    assert first.params == {"NBinsOn": "2", "NBinsOff": "1", "SystemTemp": "0.09", "Field": "1000"}


def test_incomplete_data_line_is_reported(tmp_path):
    with pytest.raises(ValueError, match="time, temperature, heater power"):
        read(tmp_path, text=FILE + "5.0, 0.55\n")


def test_example_agrees_with_the_ppms_file_it_was_made_from():
    # data/NonPPMS holds the same measurement as data/PPMS, exported with the
    # temperature column of the PPMS file in place of thermometer resistance.
    plain = read_plain(EXAMPLE_FILE)
    raw = read_ppms_raw(reference.RAW_FILE)
    assert len(plain) == len(raw) > 0
    for plain_pulse, raw_pulse in zip(plain, raw):
        np.testing.assert_array_equal(plain_pulse.time, raw_pulse.time)
        np.testing.assert_array_equal(plain_pulse.heater_power, raw_pulse.heater_power)
        np.testing.assert_array_equal(plain_pulse.recorded_temperature,
                                      raw_pulse.recorded_temperature)
        assert plain_pulse.bath_temperature == raw_pulse.bath_temperature
        assert plain_pulse.field == raw_pulse.field

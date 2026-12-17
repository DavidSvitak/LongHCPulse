"""The LongHCPulse class filling its arrays from the pulse records."""
import numpy as np
import pytest

import reference
from LongHCPulse import LongHCPulse
from test_io_ppms_raw import PREAMBLE


def write_raw(path, pulse_lengths):
    """Write a .raw file with the given (heating, cooling) point counts per pulse.

    The time stamps count 1, 2, 3, ... through the whole file.
    """
    lines = [PREAMBLE.rstrip("\n")]
    time = 0
    for heating, cooling in pulse_lengths:
        lines += ["0,BEGIN:PULSE:PARAMS", "0,SystemTemp=0.09", "0,Field=1000.03",
                  "0,END:PULSE:PARAMS"]
        for power, count in (("2E-9", heating), ("0", cooling)):
            for _ in range(count):
                time += 1
                lines.append(f"{time},,10000,0.1,{power},0,0")
    path.write_text("\n".join(lines) + "\n")


def test_pulses_of_different_length_are_padded_with_nan(tmp_path):
    path = tmp_path / "pulses.raw"
    write_raw(path, [(6, 5), (5, 5)])
    hc = LongHCPulse(datafile=str(path), calfile=str(reference.CAL_FILE), sampmass=1.0)

    # axes: pulse, (time, temperature, heater power), point, (heating, cooling)
    assert hc.rawdata.shape == (2, 3, 6, 2)
    time = hc.rawdata[:, 0]
    nan = np.nan
    np.testing.assert_array_equal(time[0, :, 0], [1, 2, 3, 4, 5, 6])
    np.testing.assert_array_equal(time[0, :, 1], [7, 8, 9, 10, 11, nan])
    np.testing.assert_array_equal(time[1, :, 0], [12, 13, 14, 15, 16, nan])
    np.testing.assert_array_equal(time[1, :, 1], [17, 18, 19, 20, 21, nan])
    # Temperature and heater power exist for exactly the same points.
    np.testing.assert_array_equal(np.isnan(hc.rawdata[:, 1]), np.isnan(time))
    np.testing.assert_array_equal(np.isnan(hc.rawdata[:, 2]), np.isnan(time))

    assert hc.Tb.tolist() == [0.09, 0.09]
    assert hc.Bfield.tolist() == [1000.0, 1000.0]  # rounded to 10 Oe


def test_file_without_pulses_is_reported(tmp_path):
    path = tmp_path / "empty.raw"
    path.write_text(PREAMBLE)
    with pytest.raises(ValueError, match="no pulses found"):
        LongHCPulse(datafile=str(path), calfile=str(reference.CAL_FILE), sampmass=1.0)

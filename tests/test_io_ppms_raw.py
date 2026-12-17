"""read_ppms_raw, checked on a small hand-written file and on the example."""
import math

import numpy as np

import reference
from LongHCPulse import PPMSFit
from LongHCPulse.io import read_ppms_raw

# Two pulses. The first has 3 heating and 2 cooling points and a full header,
# the second 1 + 1 points and a minimal header.
PREAMBLE = """\
[Header]
TITLE,
BYAPP,HeatCapacity,3.8.14,4.0
[Data]
Time Stamp (Seconds),Comment (),Therm Res (Ohms),Platform Temp (Kelvin),Heater Power (Watts),Platform Temp Fit (Kelvin),Sample Temp Fit (Kelvin)
"""
BODY = """\
100.0,CALFILE: test.cal
100.5,,9999,9.9,1E-9,0,0
101.0,BEGIN:PULSE:PARAMS
101.0,NBinsOn=3
101.0,NBinsOff=2
101.0,SystemTemp=0.09
101.0,Field=-0.001
101.0,OldField=5
101.0,SampleTemp=0.2
101.0,TempRise=0.14
101.0,SampHC=1.75
101.0,SampHCErr=0.2
101.0,AddendaHC=0.0036
101.0,ThermCondWire=1.04E-8
101.0,END:PULSE:PARAMS
102.0,,11000,0.11,2E-9,0,0
103.0,,10000,0.12,2E-9,0,0
104.0,,9000,0.13,2E-9,0,0
105.0,,9500,0.125,0,0,0
105.5,Error: Warning: Current field is 0.5 Oe
106.0,,10500,0.115,0,0,0
107.0,BEGIN:PULSE:PARAMS
107.0,SystemTemp=0.5
107.0,Field=1000.03
107.0,END:PULSE:PARAMS
108.0,,5000,0.6,3E-9,0,0
109.0,,5100,0.55,0,0,0

"""


def read(tmp_path, text=PREAMBLE + BODY):
    path = tmp_path / "pulses.raw"
    path.write_text(text)
    return read_ppms_raw(path)


def test_one_record_per_pulse(tmp_path):
    first, second = read(tmp_path)
    assert first.time.tolist() == [102.0, 103.0, 104.0, 105.0, 106.0]
    assert second.time.tolist() == [108.0, 109.0]


def test_data_columns(tmp_path):
    first, _ = read(tmp_path)
    assert first.thermometer_resistance.tolist() == [11000.0, 10000.0, 9000.0, 9500.0, 10500.0]
    assert first.recorded_temperature.tolist() == [0.11, 0.12, 0.13, 0.125, 0.115]
    assert first.heater_power.tolist() == [2e-9, 2e-9, 2e-9, 0.0, 0.0]
    assert first.heater_on.tolist() == [True, True, True, False, False]


def test_only_data_lines_inside_a_pulse_are_kept(tmp_path):
    times = np.concatenate([pulse.time for pulse in read(tmp_path)])
    assert 100.5 not in times  # data line before the first pulse
    assert 105.5 not in times  # instrument message between data lines


def test_header_values(tmp_path):
    first, second = read(tmp_path)
    assert first.bath_temperature == 0.09
    assert first.field == -0.001
    assert first.ppms_fit == PPMSFit(
        sample_temperature=0.2,
        temperature_rise=0.14,
        sample_heat_capacity=1.75,
        addenda_heat_capacity=0.0036,
        wire_conductance=1.04e-8,
    )
    assert second.bath_temperature == 0.5
    assert second.field == 1000.03


def test_header_keys_are_matched_exactly(tmp_path):
    # "OldField" and "SampHCErr" contain the names "Field" and "SampHC".
    first, _ = read(tmp_path)
    assert first.field == -0.001
    assert first.ppms_fit.sample_heat_capacity == 1.75
    assert first.params["OldField"] == "5"
    assert first.params["SampHCErr"] == "0.2"
    assert first.params["NBinsOn"] == "3"


def test_missing_header_values_are_nan(tmp_path):
    _, second = read(tmp_path)
    assert math.isnan(second.ppms_fit.sample_temperature)
    assert math.isnan(second.ppms_fit.sample_heat_capacity)
    assert math.isnan(second.ppms_fit.wire_conductance)


def test_file_without_multivu_preamble(tmp_path):
    with_preamble = read(tmp_path)
    without = read(tmp_path, text=BODY)
    assert [p.time.tolist() for p in without] == [p.time.tolist() for p in with_preamble]


def test_example_pulses_match_their_own_headers():
    pulses = read_ppms_raw(reference.RAW_FILE)
    assert len(pulses) > 0
    for pulse in pulses:
        assert np.count_nonzero(pulse.heater_on) == int(pulse.params["NBinsOn"])
        assert np.count_nonzero(~pulse.heater_on) == int(pulse.params["NBinsOff"])
        # The heater is switched off once: all heating points come first.
        assert np.all(np.diff(pulse.heater_on.astype(int)) <= 0)
        assert np.all(np.diff(pulse.time) > 0)

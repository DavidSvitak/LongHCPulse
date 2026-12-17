"""read_ppms_cal, checked on a small hand-written file and on the example."""
import numpy as np
import pytest

import reference
from LongHCPulse.io import read_ppms_cal

# One calibration field besides zero field, and two thermometer ranges
# (13 and 14) at zero field. Section layout as written by the PPMS.
FILE = """\
[General]
Title=Test puck
[CalibrationFields]
Count=1
f1=10000.5
[Temp_HtrRes]

XFuncCode=1
YFuncCode=0
XName=Temp
YName=HtrRes
Count=2
1.0,5000
2.0,4000

[Temp_Cond]

XFuncCode=2
YFuncCode=2
XName=Temp
YName=Conductance
Count=3
1.0,1E-9
2.0,2E-9
3.0,4E-9,

[Temp_ThRes13]

XFuncCode=2
YFuncCode=2
XName=Temp
YName=ThRes13
Count=2
2.0,300
3.0,200

[Temp_ThRes14]

XFuncCode=2
YFuncCode=2
XName=Temp
YName=ThRes14
Count=2
0.5,900
1.0,600

[Temp_ThRes13f1]

XFuncCode=2
YFuncCode=2
XName=Temp
YName=ThRes13
Count=2
2.0,310
3.0,205
"""


def read(tmp_path, text=FILE):
    path = tmp_path / "puck.cal"
    path.write_text(text)
    return read_ppms_cal(path)


def test_wire_conductance_and_heater_resistance(tmp_path):
    cal = read(tmp_path)
    # Row 0 is temperature, row 1 the quantity. A trailing comma is tolerated.
    assert cal.wire_conductance.tolist() == [[1.0, 2.0, 3.0], [1e-9, 2e-9, 4e-9]]
    assert cal.heater_resistance.tolist() == [[1.0, 2.0], [5000.0, 4000.0]]


def test_thermometer_tables_per_field(tmp_path):
    cal = read(tmp_path)
    assert list(cal.thermometer_resistance) == [0.0, 10000.5]
    # The zero-field ranges 13 and 14 are joined in file order, unsorted.
    assert cal.thermometer_resistance[0.0].tolist() == [[2.0, 3.0, 0.5, 1.0],
                                                        [300.0, 200.0, 900.0, 600.0]]
    assert cal.thermometer_resistance[10000.5].tolist() == [[2.0, 3.0], [310.0, 205.0]]


def test_section_order_does_not_matter(tmp_path):
    fields_section = "[CalibrationFields]\nCount=1\nf1=10000.5\n"
    moved = FILE.replace(fields_section, "") + "\n" + fields_section
    cal = read(tmp_path, text=moved)
    assert cal.thermometer_resistance[10000.5].tolist() == [[2.0, 3.0], [310.0, 205.0]]


def test_missing_tables(tmp_path):
    cal = read(tmp_path, text="[General]\nTitle=Empty\n")
    assert cal.wire_conductance is None
    assert cal.heater_resistance is None
    assert list(cal.thermometer_resistance) == [0.0]
    assert cal.thermometer_resistance[0.0].shape == (2, 0)


def test_truncated_table_is_reported(tmp_path):
    truncated = FILE[:FILE.index("3.0,205")]
    with pytest.raises(ValueError, match=r"\[Temp_ThRes13f1\] announces 2 rows but has 1"):
        read(tmp_path, text=truncated)


def test_example_calibration():
    cal = read_ppms_cal(reference.CAL_FILE)
    fields = list(cal.thermometer_resistance)
    assert fields[0] == 0.0
    assert fields == sorted(fields)
    tables = [cal.wire_conductance, cal.heater_resistance, *cal.thermometer_resistance.values()]
    for table in tables:
        assert table.shape[0] == 2 and table.shape[1] > 0
        assert np.all(table > 0)

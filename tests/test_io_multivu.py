"""read_multivu splits a MultiVu file into header, column titles and rows."""
from LongHCPulse.io import read_multivu

FILE = """\
[Header]
TITLE,My measurement
BYAPP,HeatCapacity,3.8.14,4.0
[Data]
Time (s),Comment (),Value (K)
1.0,,0.5
2.0,a comment

3.0,,0.7
"""


def test_parts_of_the_file(tmp_path):
    path = tmp_path / "file.dat"
    path.write_text(FILE)
    parsed = read_multivu(path)
    assert parsed.header == ["TITLE,My measurement", "BYAPP,HeatCapacity,3.8.14,4.0"]
    assert parsed.columns == ["Time (s)", "Comment ()", "Value (K)"]
    # The empty line is dropped; rows keep their fields as text.
    assert parsed.rows == [["1.0", "", "0.5"], ["2.0", "a comment"], ["3.0", "", "0.7"]]


def test_file_without_data_marker_is_all_rows(tmp_path):
    path = tmp_path / "file.dat"
    path.write_text("1.0,,0.5\n2.0,,0.6\n")
    parsed = read_multivu(path)
    assert parsed.header == []
    assert parsed.columns == []
    assert parsed.rows == [["1.0", "", "0.5"], ["2.0", "", "0.6"]]


def test_windows_characters_in_comments(tmp_path):
    # MultiVu writes Windows-1252 text: byte B5 is the micro sign and byte 85
    # an ellipsis, which must not be mistaken for a line break.
    path = tmp_path / "file.dat"
    path.write_bytes(b"[Data]\r\nTime,Comment\r\n1.0,5 \xb5J/K\x85\r\n2.0,\r\n")
    parsed = read_multivu(path)
    assert parsed.rows == [["1.0", "5 µJ/K…"], ["2.0", ""]]

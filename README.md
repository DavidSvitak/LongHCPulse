# LongHCPulse
## Installation

You can now install the package locally using `pip`:

```bash
uv pip install LongHCPulse
```

## Reading data files directly

The file readers can be used on their own. They return plain records and do no analysis:

```python
from LongHCPulse.io import read_ppms_raw, read_ppms_cal

pulses = read_ppms_raw("Yb2Ti2O7_longpulse.raw")  # one Pulse per heat pulse
pulse = pulses[0]
heating = pulse.heater_on                          # True while the heater is on
pulse.time[heating], pulse.thermometer_resistance[heating]
pulse.bath_temperature, pulse.field, pulse.ppms_fit

calibration = read_ppms_cal("DRPuck27.cal")        # wire conductance, heater and thermometer tables
```

`LongHCPulse.io.read_plain` reads the plain text format for data not taken on a PPMS, which is described in `data/NonPPMS/Non-PPMS_HeatCapacity.ipynb`.

## Calorimeter and sample

The calibration of the calorimeter and the amount of sample are available as small objects:

```python
from LongHCPulse import Addenda, Sample, Thermometer, WireConductance

thermometer = Thermometer.from_calibration(calibration)
temperature = thermometer.temperature(pulse.thermometer_resistance, pulse.field)  # K

wire = WireConductance.from_calibration(calibration)
wire(0.2)                                            # W/K at 0.2 K
wire.integral(pulse.bath_temperature, temperature)   # W flowing from the platform to the bath

addenda = Addenda.from_pulses(pulses)                # the addenda values stored by the PPMS
addenda(temperature)                                 # J/K

sample = Sample(mass_mg=1.04, formula="Yb2Ti2O7")    # or molar_mass=553.82
sample.per_mole(1.8e-6)                              # J/K to J/(K mol)
```

`Sample` computes the molar mass from the formula with the [periodictable](https://periodictable.readthedocs.io) package. If you give both a formula and a molar mass, they have to agree to within 0.1 %. Without either, `per_mole` raises an error and only `per_gram` is available.

Their tables cannot be changed. To use other values, build a new object, for example `WireConductance(wire.temperature, 0.65 * wire.conductance)`.

## Computing heat capacity

`heat_capacity` turns pulses into heat capacity. It is the calculation behind `LongHCPulse.heatcapacity()` and can be used on its own:

```python
from LongHCPulse import HCOptions, heat_capacity

results = heat_capacity(pulses, thermometer=thermometer, wire=wire, addenda=addenda, sample=sample)
cooling = results[0].cooling                         # the first pulse; .heating is the other curve
cooling.temperature, cooling.heat_capacity, cooling.uncertainty   # K, J/(K mol), J/(K mol)

# Settings are given as HCOptions, for example no static offset and a wider cut near the bath:
options = HCOptions(static_offset=0.0, min_rise=0.05)
results = heat_capacity(pulses, thermometer=thermometer, wire=wire, addenda=addenda, options=options)
```

Each curve has one value per recorded point. Points that are discarded, at the ends of a curve and too close to the bath or to the maximum temperature, are NaN. Without `sample` the result is in J/K. With `addenda=None` nothing is subtracted.

Pulses read with `read_plain` hold temperature instead of thermometer resistance and need no thermometer.

The `LongHCPulse` class builds these objects from its own `Kw`, `AddendaHC`, `sampmass` and `molarmass` each time `heatcapacity()` is called, so changing those arrays in a notebook works as before.

## Running the tests

```bash
uv sync
uv run pytest
```

The tests process the Yb2Ti2O7 example in `data/PPMS` and compare the results with reference values stored in `tests/golden`.

## V. 1.3.3

Code for processing long pulse heat capacity data taken on a Quantum Design PPMS.
Please cite https://doi.org/10.1007/s10909-018-2042-9

The main file here is "PPMS_LongPulse.py". This contains the class LongHCPulse, which computes and plots heat capacity.
This is the file you should import into your python scripts.

"Minimal_Working_Example.ipynb" is an ipython notebook giving a simple introduction to the code and how to use the plotting functions.

"YbTiO_HeatCapacity.ipynb" is an ipython notebook showing how LongHCPulse was used in a more complicated way to process heat capacity data in DOI:10.1103/PhysRevLett.119.127201.

"DRPuck27.cal", "Yb2Ti2O7_longpulse.raw", and "YbTiO_MvsB_100mK.txt" are all data files used in YbtiO_HeatCapacity.ipynb.

A runnable version of YbTiO_HeatCapacity.ipynb can be found at:
[![Binder](http://mybinder.org/badge.svg)](http://mybinder.org:/repo/asche1/longhcpulse)
 [Note: MyBinder.org currently not working 6/30/17]

### Updates in version 1.4.5 (December 17, 2026)
- Fixed a crash on NumPy 1.24 and newer when the data file contains short pulses at more than one field, and a crash of the same kind in plotEntropy.
- Added a test suite, which now runs in CI and before each release.

### Updates in version 1.3.3 (May 7, 2019)
- Fixed bug in recordCalData function so that commas at the end of lines do not produce errors.

### Updates in version 1.3.2 (June 7, 2018)
- Fixed bug in savetraces function so that python closes the file properly.
- Added NonPPMS version of LongHCPulse which can process data without a calibration file, so that LongHCPulse can be used with data not taken on a Quantum Design PPMS.

### Updates in version 1.3.1 (October 16, 2017)
- Updated meshgrid so that heat pulses can be included in the binning (with the command useHeatPulses=True).
- Updated lineplotCombine so that heat pulses can be included in the final data (useHeatPulses=True), or so that heat pulses can be used instead of cooling pulses (onlyHeatPulses=True).

### Updates in version 1.3 (October 4, 2017)
- Re-wrote the combineTraces function so that it averages all overlapping regions of data, instead of concatenating, sorting, and then applying a moving average. The result is fewer jagged discontinuities when combining multiple heating and cooling pulses.

### Updates in version 1.2.1 (August 28, 2017)
- Added option in "lineplot" command to plot heating pulse data as well (using "plotHeatPulses=True")
- Added command to save processed data into a comma-separated text file: "savetraces". This allows further processing using external software.

### Updates in version 1.2 (June 30, 2017): 
- Updated LongHCPulse.py to be compatible with Python 3.6 as well as Python 2.7
- Fixed bug so that code runs properly on Windows
- Added minimal working example that includes an explanation of the plotting functions

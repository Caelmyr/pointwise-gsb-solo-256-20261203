# QuenchMap

QuenchMap turns images of a pressure-sensitive film into native two-dimensional optical pressure readings. It combines 16-bit luminescence gates with independent pressure gauges, film temperature and oxygen mole fraction. It retains the detector masks and exposes when the optical record supports oxygen partial pressure while the total pressure remains unknown.

The included examples are labelled **Synthetic inert chamber observation**. They model three separately sealed gas cells, measured standards, temperature changes, optical fading and a changing pressure tap. All captured observations are procedural. The project runs entirely on local files and contains no physical operating instructions.

## Start

```sh
./start.sh
```

Open [QuenchMap](http://127.0.0.1:20659/). The independent `quenchmap-259-data` volume retains photographs, original gauge/sensor records and saved findings through container replacement. Set `QUENCHMAP_HOST_PORT` or `QUENCHMAP_VOLUME` for a separate instance. `docker compose down` retains the named data volume. The Dockerfile uses locked Python 3.11 dependencies. With compatible wheels in `.wheelhouse` and the pinned base image already available, build using `docker build --network none -t quenchmap:259 .`.

## I. Open an original panel and verify pressure

1. Choose **Three sealed cells · reference panel** and click **Open observation**. The **Recorded state** and **Original exposure** selectors identify actual acquired frames. Click points on **Original detector** to read original values. Switch to the **Oxygen** and **Temperature** families for those independent native readings, and to **Show mask** to examine the actual source support. **Gauge clock** downloads the independently retained pressure readings and their original clocks.
2. Use **Estimate coating quench rate** for the independent 16-bit decay gates, or **Fit pressure calibration from gauges** for the physical model and a held pressure standard. For a separately calibrated result, first open **Pressure standards · independent true gauge steps**, return to the panel and choose that original as **Independent observation** in **Absolute chamber pressure**. The left, middle and right sealed cells report approximately 34, 55 and 80 kPa. Each output map keeps the original field mask.
3. **Separate oxygen and total pressure** uses the independently measured oxygen mole fraction. Open **Equal oxygen pressure · two actual total pressures** for two cells with different absolute pressures at nearly the same oxygen partial pressure. Open its covered-composition counterpart to see the oxygen-only area where no absolute pressure is reported.
4. Open **Same pressure · dimmed film and separate reference channel** and use **Independent two-colour pressure witness**. The receipt distinguishes agreement, measured discrepancy, and a pressure channel without enough independently calibrated support. **Pressure sensitivity to film temperature** compares actual independently observed temperature with a fixed-temperature diagnostic. The diagnostic does not replace the thermometer.
5. **Pressure transient versus film lag** uses **Independent reference tap · actual pressure step**. The gauge pressure and camera share the declared bench clock. The plot can show the pressure tap stepping before its slower coating signal settles. **Independently read returned chamber pressure** compares two truly separate captures, including a real change in the center cell and missing temperature support in a return region.
6. **Save finding** keeps the original hashes, chosen measurement, exact numeric layers and supporting report. Under **Saved findings**, use **Reopen** and **Reproduce**. **Evidence ZIP** verifies original bytes and recalculates the frozen result before restore. **Physical pressure grid** includes the selected pressure layer and true image position in millimetres.

## II. Native sensor records and model

The native archive `quenchmap-observation/1` contains `observation.json` and named C-order NumPy planes at `original/`. A `gates.npy` plane stack contains original unsigned 16-bit optical readings. The gate log binds the original counter, chamber state, recorded camera time, finite shutter bounds in µs and independently recorded relative excitation dose. `red`, `reference`, `dark` and `flat` are also native unsigned 16-bit. The optional `temperature` and `oxygen` arrays are independent sensor records in Celsius and oxygen mole fraction, one same-grid plane per state. Separate binary mask members use `*_support.npy`. `pressure_taps` encodes known absolute kPa, position, uncertainty, actual clock and the role `training`, `witness` or `monitor`. A witness must be an actual excluded original, and may not take part in fitting its own pressure.

The **Import gate files** format `quenchmap-camera-packet/1` uses a `camera-receipt.json` declaration, `optical/` with native lossless 16-bit PNG or TIFF, `sensors/` with actual finite separate `.npy` sensor planes and `masks/` with independent binary camera support. The workbench preserves the exact received packet and revalidates all decoded arrays against the normalized capture. **Gate files** exports the retained packet or builds an explicitly marked derived encoding of the unchanged numeric data.

Rates use the mean exponential over each original finite shutter, with a common nonnegative amplitude and distinct measured dose. The normal teaching relationship is `r = c0 + cT (T−24) + cO pO2 + cTO (T−24) pO2`, where `r` is reciprocal lifetime in µs⁻¹ and `pO2` is oxygen partial pressure in kPa. The independent total pressure is interpreted only where measured oxygen fraction allows `P = pO2 / xO2`. The fitted domain and measured gauge residuals stay visible. Uncertainty is conditional on the stated camera, calibration and separate sensors. The ordinary dynamic model is a first-order response to a gauge-recorded step and is limited to its original supported pressure aperture and schedule.

Original arrays accept a 16–320 pixel native height and width, at most 360 frames in any family, up to 72 states and 245 actual gauge rows, and a 9 million pixel-sample upper bound per array under the 32 MiB stored / 64 MiB expanded archive constraints. These are file and computation limits. The samples use 42×60 physical detector sites. Model parameters or example references do not qualify a real pressure chamber.

The pressure-sensitive paint measurement background and the effect of temperature and oxygen mole fraction are described in [Effect of Oxygen Mole Fraction on Static Properties of Pressure-Sensitive Paint](https://pmc.ncbi.nlm.nih.gov/articles/PMC7913940/). This application uses its own procedural input and optical response model.

## III. Source map

- `quenchmap/native.py`, `camera_files.py`, `sensor_receipts.py` handle native optics, exact source import, real instrument clocks and separate temperature/gas records.
- `quenchmap/detector.py`, `decay.py`, `colour.py` and `gate_quality.py` recover independent optical signals and retain original support.
- `quenchmap/calibration.py`, `pressure.py`, `composition.py`, `reference_domains.py` and `reference_models.py` measure the actual gauged pressure response and its valid independent domain.
- `quenchmap/gauge_check.py`, `thermal_audit.py`, `channel_fusion.py`, `pressure_errors.py`, `stability.py` and `forward_response.py` check independent original pressure and pressure-channel evidence.
- `quenchmap/time_response.py`, `time_comparison.py`, `repeat.py`, `edge_mixture.py` and `spatial_stats.py` handle pressure response histories, independent returns and physically supported spatial observations.
- `quenchmap/operations.py`, `analysis_tools.py`, `web.py`, `storage.py`, `exchange.py` and `pressure_export.py` connect the workbench, exact source and numerical records.
- `quenchmap_examples/teaching.py` creates the public procedural examples and is excluded from the production line count.

For the formal disconnected Python image, unpack the separate matching wheel bundle into the extracted source directory, then use `python3 scripts/offline_env.py path/to/verification.py`. The source archive includes no third-party wheel binaries.

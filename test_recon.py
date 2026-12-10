"""Checks of the reconstruction and the stack writer on synthetic data. CPU only, a few seconds.

    python test_recon.py
"""
import tempfile
from pathlib import Path

import numpy as np
import tifffile
from scipy.interpolate import PchipInterpolator

import recon as R

passed = 0


def check(name, cond, detail=""):
    global passed
    print(f"  {'PASS' if cond else 'FAIL'}  {name}: {detail}")
    assert cond, name
    passed += 1


wl = R.load_wavelength(Path(__file__).with_name(str(R.LAMBDA_CAL_FILE)))
rec = R.Reconstructor(wl, np, threads=1)
rng = np.random.default_rng(1)

f = 3.0e8 / wl
f = f[::-1] if rec.flip else f
y = rng.integers(-3, 4, (R.NUM_K, 48)).astype(float)      # steps, sign changes, flat runs, zeros
y[100:140] = 0
y[500:520] = 7
with np.errstate(all="raise"):
    got = rec._pchip(y)
want = PchipInterpolator(f, y, axis=0)(R.linear_freq_grid(wl))
err = float(np.abs(got - want).max() / np.abs(want).max())
check("the resampling is scipy's PCHIP, to rounding", err < 1e-12, f"{err:.1e} of full scale")

# A reflector at a known depth: a fringe that is a pure tone on the uniform
# frequency grid, sampled where the spectrometer samples it.
depth = 300
flin = R.linear_freq_grid(wl)
phase = 2 * np.pi * depth * (f - flin[0]) / (flin[-1] - flin[0]) * (R.NUM_K - 1) / R.NUM_K
tone = 2000 + 800 * np.cos(phase)
fringe = np.repeat((tone[::-1] if rec.flip else tone)[:, None], R.NUM_A, axis=1)
fringe = (fringe + rng.normal(0, 5, fringe.shape)).astype(np.uint16)
flat = R.Reconstructor(wl, np, subtract_background=False)   # a reflector on every A-line IS background
img = flat.process(fringe, 0.0, 0.0)
peak = int(np.argmax(img[R.DC_CROP_ROWS:].mean(axis=1))) + R.DC_CROP_ROWS
check("a reflector comes out at its depth", peak == depth, f"row {peak}, expected {depth}")
check("the image is the stack's size and type", img.shape == (R.N_DEPTH, R.NUM_A) and img.dtype == np.float32)
blurred = flat.process(fringe, 60.0, 0.0)
check("a wrong dispersion blurs it (the peak falls)", blurred[depth].mean() < img[depth].mean() - 0.3,
      f"log10 peak {img[depth].mean():.2f} -> {blurred[depth].mean():.2f}")
c2, c3 = R.auto_tune_dispersion(flat, fringe)
check("auto-tune finds the dispersion that was put in (none)", abs(c2) < 3 and abs(c3) < 8, f"C2 {c2:+.2f}, C3 {c3:+.2f}")

noise = rng.integers(0, 4096, (R.NUM_K, R.NUM_A)).astype(np.uint16)
one = rec.process(noise, 40.0, -5.0)
check("every CPU thread count gives the same image",
      np.array_equal(one, R.Reconstructor(wl, np, threads=3).process(noise, 40.0, -5.0)))

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    frames = rng.integers(0, 4096, (R.NUM_K, R.NUM_A, 3)).astype(np.uint16)
    (tmp / "tiny.raw").write_bytes(frames.tobytes(order="F"))
    cube, n = R.open_cube(tmp / "tiny.raw")
    seen = []
    written, _ = R.write_stack(cube, n, rec, 12.5, -3.0, tmp / "out" / "tiny.tiff",
                               progress=lambda i, im: seen.append(i))
    stack = tifffile.imread(tmp / "out" / "tiny.tiff")
    check("the stack has a page per frame", n == 3 and written == 3 and stack.shape == (3, R.N_DEPTH, R.NUM_A)
          and seen == [0, 1, 2], f"{stack.shape}")
    check("each page is the reconstruction of its frame",
          np.array_equal(stack[1], rec.process(np.ascontiguousarray(frames[:, :, 1]), 12.5, -3.0)))
    written, _ = R.write_stack(cube, n, rec, 12.5, -3.0, tmp / "out" / "stopped.tiff", stop=lambda: True)
    check("a stop ends the run before the next frame", written == 0)
    check("a stopped run leaves no file behind",
          not any((tmp / "out").glob("stopped.tiff*")), f"{sorted(p.name for p in (tmp / 'out').iterdir())}")

    # Replacing a stack: stopped halfway, or failing halfway, the old one stays.
    good = tmp / "out" / "tiny.tiff"
    before = good.read_bytes()
    calls = []
    written, _ = R.write_stack(cube, n, rec, 0.0, 0.0, good, stop=lambda: len(calls) > 1,
                               progress=lambda i, im: calls.append(i))
    check("a stack stopped while replacing another leaves the old one as it was",
          written == 2 and good.read_bytes() == before and not (tmp / "out" / "tiny.tiff.partial").exists())

    def fail_on_second(i, im):
        if i == 1:
            raise OSError("No space left on device")
    try:
        R.write_stack(cube, n, rec, 0.0, 0.0, good, progress=fail_on_second); raised = False
    except OSError:
        raised = True
    check("a write that fails midway raises, keeps the old stack and leaves no partial file",
          raised and good.read_bytes() == before and not (tmp / "out" / "tiny.tiff.partial").exists())

    margin = R.DISK_MARGIN_BYTES
    R.DISK_MARGIN_BYTES = 1 << 62                       # pretend the disk is too small
    try:
        R.write_stack(cube, n, rec, 0.0, 0.0, tmp / "out" / "big.tiff"); refused = False
    except R.UnusableFile as e:
        refused = "disk space" in str(e)
    finally:
        R.DISK_MARGIN_BYTES = margin
    check("a stack the disk has no room for is refused before writing",
          refused and not any((tmp / "out").glob("big.tiff*")))
    (tmp / "bad.raw").write_bytes(b"\0" * 1000)
    try:
        R.open_cube(tmp / "bad.raw"); refused = False
    except R.UnusableFile:
        refused = True
    check("a file that is not whole frames is refused in plain words", refused)
    del cube

    # A capture with the oct-engine JSON beside it (the fields it writes),
    # 64 active A-lines, lead-in and flyback saved, 5 B-scans described but
    # only 4 and a half in the file (a stopped acquisition).
    import json
    meta = {"format": "oct-engine-raw-capture", "format_version": 1,
            "raw_filename": "cap.raw", "volumes": 1, "y_steps_per_volume": 5, "b_scans_per_y_step": 1,
            "b_scans_per_volume": 5, "total_b_scans": 5, "spectral_samples_per_a_line": R.NUM_K,
            "active_a_lines_per_b_scan": 64, "lead_in_samples": 3, "flyback_a_lines": 5,
            "physical_a_lines_per_camera_frame": 72, "saved_lead_in": True, "saved_flyback": True,
            "raw_storage_type": "uint16", "camera_bit_depth": 10, "dispersion_c2": 40,
            "dispersion_c3": 0, "calibration_path": "/nowhere/CCv2.csv",
            "layout": "volume, b_scan, active_a_line, spectral_sample"}
    full = rng.integers(0, 1024, (R.NUM_K, 72, 5)).astype(np.uint16)
    (tmp / "cap.raw").write_bytes(full.tobytes(order="F")[: full.nbytes * 9 // 10])
    (tmp / "capture_meta.json").write_text(json.dumps(meta))      # found by raw_filename
    layout = R.read_layout(tmp / "cap.raw")
    check("the capture JSON beside a raw file is found and read",
          layout.sidecar == tmp / "capture_meta.json" and layout.spectral == R.NUM_K
          and layout.a_lines == 64 and layout.stored_a_lines == 72 and layout.first_a_line == 3,
          f"{layout}")
    cube, n = R.open_cube(tmp / "cap.raw", layout)
    check("a stopped capture gives the whole frames it holds", n == 4 and cube.shape == (R.NUM_K, 64, 4),
          f"{n} frames, {cube.shape}")
    check("lead-in and flyback A-lines are cut off", np.array_equal(R.load_frame(cube, 2), full[:, 3:67, 2]))
    img = rec.process(R.load_frame(cube, 2), 0.0, 0.0)
    check("a frame of the capture's size reconstructs", img.shape == (R.N_DEPTH, 64))
    del cube

    (tmp / "cap.json").write_text(json.dumps(dict(meta, layout="volume, b_scan, spectral_sample, active_a_line")))
    try:
        R.read_layout(tmp / "cap.raw"); refused = False      # <stem>.json wins over the scan
    except R.UnusableFile:
        refused = True
    check("a layout this reader cannot handle is refused", refused)

    bad_values = []
    for key, value in (("format_version", None), ("total_b_scans", "many"), ("total_b_scans", 0),
                       ("physical_a_lines_per_camera_frame", "n/a"),("active_a_lines_per_b_scan", [1024])):
        try:
            R.layout_from_metadata(dict(meta, **{key: value}))
            bad_values.append(f"{key}={value!r} accepted")
        except R.UnusableFile:
            pass
        except Exception as e:                          # noqa: BLE001 - the failure under test
            bad_values.append(f"{key}={value!r} raised {type(e).__name__}")
    check("a JSON value of the wrong kind is refused in plain words", not bad_values, "; ".join(bad_values))

    # The JSON exactly as oct-engine saved it for oct_capture_20230315_172209
    # (from a photo of the file): no closing brace, so not strict JSON. Saved
    # under a name the raw file's own does not predict, it has to be found by
    # its raw_filename. The raw file holds 3 B-scans of 1024 A-lines; read as
    # the old 2048-wide format it would show two B-scans side by side.
    engine_json = """{
  "format": "oct-engine-raw-capture",
  "format_version": 1,
  "timestamp": "2023-03-15T17:22:09Z",
  "raw_filename": "oct_capture_20230315_172209.raw",
  "volumes": 1,
  "y_steps_per_volume": 1024,
  "b_scans_per_y_step": 1,
  "b_scans_per_volume": 1024,
  "total_b_scans": 1024,
  "spectral_samples_per_a_line": 2048,
  "active_a_lines_per_b_scan": 1024,
  "lead_in_samples": 100,
  "flyback_a_lines": 150,
  "physical_a_lines_per_camera_frame": 1274,
  "saved_lead_in": false,
  "saved_flyback": false,
  "raw_storage_type": "uint16",
  "camera_bit_depth": 10,
  "camera_a_line_rate_hz": null,
  "x_min_volts": -1.2,
  "x_max_volts": 1.2,
  "y_amplitude_volts": 1,
  "x_offset_volts": 0,
  "y_offset_volts": 0,
  "dispersion_c2": 40,
  "dispersion_c3": 0,
  "calibration_path": "/home/octlab/oct-engine/calibration/CCv2.csv",
  "engine_name": "oct-engine",
  "engine_version": "0.1.0",
  "first_frame_id": 1025,
  "layout": "volume, b_scan, active_a_line, spectral_sample"
"""
    eng = tmp / "engine"
    eng.mkdir()
    bscans = rng.integers(0, 1024, (2048, 1024, 3)).astype(np.uint16)
    (eng / "oct_capture_20230315_172209.raw").write_bytes(bscans.tobytes(order="F"))
    (eng / "capture_settings.json").write_text(engine_json)
    layout = R.read_layout(eng / "oct_capture_20230315_172209.raw")
    check("oct-engine's JSON, missing its closing brace, is found and read",
          layout.sidecar == eng / "capture_settings.json" and (layout.spectral, layout.a_lines,
          layout.stored_a_lines, layout.frames, layout.dtype) == (2048, 1024, 1024, 1024, "uint16"),
          f"{layout}")
    cube, n = R.open_cube(eng / "oct_capture_20230315_172209.raw", layout)
    check("its raw file reads as 1024-A-line B-scans, one per frame",
          n == 3 and cube.shape == (2048, 1024, 3) and np.array_equal(R.load_frame(cube, 1), bscans[:, :, 1]),
          f"{n} frames of {cube.shape[:2]}")
    del cube
    check("a JSON chosen by hand is used", R.read_layout(eng / "oct_capture_20230315_172209.raw",
                                                         eng / "capture_settings.json").a_lines == 1024)

    # A CSV calibration: a header, an index column, wavelengths in nm.
    (tmp / "cal.csv").write_text("pixel,wavelength_nm\n" +
                                 "".join(f"{i},{w * 1e9:.6f}\n" for i, w in enumerate(wl)))
    got = R.load_wavelength(tmp / "cal.csv")
    check("a CSV calibration reads as the same wavelengths", got.shape == wl.shape and
          np.allclose(got, wl, rtol=0, atol=1e-14), f"{np.abs(got - wl).max():.1e} m")
    small = R.Reconstructor(np.linspace(800e-9, 880e-9, 1024), np, threads=1)
    out = small.process(rng.integers(0, 1024, (1024, 32)).astype(np.uint16), 0.0, 0.0)
    check("a 1024-sample calibration gives a 512-deep image", out.shape == (512, 32))

print(f"\n{passed}/{passed} passed")

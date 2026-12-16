# colorimetry-checker
# Iron in Water Check: phone-photo colorimetric screening

A computer-vision tool that estimates dissolved iron (Fe) in drinking water from a
smartphone photo of a reacted water sample placed on a printed reference card. It
screens the reading against **BIS IS 10500:2012**: **0.3 mg/L** acceptable limit and
**1.0 mg/L** permissible limit when no alternate source is available.

Built solo for HackOdisha 6.0.

> **Status: working prototype, calibrated on simulated data.**
> No chemistry lab or printer was available during the hackathon, so the calibration
> curve and every accuracy number below come from **simulated card photos**
> (`generate_synthetic_data.py`). They show that the full pipeline (card detection,
> white balance, CIELAB extraction, calibration and prediction) works end to end.
> They are **not** measurements of real water. The simulated colors follow a formula
> I wrote, so a good fit only shows that the code recovers a known relationship.
> The next step is to replace the simulated photos with real standards made with the
> 1,10-phenanthroline method.

| Checked so far (on simulated photos) | Not checked yet |
|---|---|
| Marker detection and perspective mapping on tilted, rotated photos | Real water samples and a real reagent reaction |
| White balance under warm and cool light | Real phone cameras (tone curves, auto white balance, glare) |
| CIELAB color extraction and the uneven-sample check | A printed card, and liquid in a real container |
| Calibration curve fitting and prediction on held-out photos | Interference from other substances in real water |
| Out-of-range handling and clear error messages for bad photos | Accuracy on real samples against a lab reference |

---

## How it works

1. **Reaction (intended protocol).** A water sample is mixed with an iron reagent, for
   example the 1,10-phenanthroline method (hydroxylamine to reduce Fe(III) to Fe(II),
   acetate buffer), so iron forms an orange-red complex whose color deepens with
   concentration.
2. **Find the card** (`vision/card_detect.py`). Locates the `DICT_4X4_50` ArUco marker
   (ID 0) and builds a perspective transform, so the gray patch and the sample window
   are found at moderate tilt and distance.
3. **Correct the lighting** (`vision/color_correct.py`). Scales the photo so the gray
   patch reads a fixed neutral value, which reduces the effect of warm or cool light
   and of exposure differences. Photos with a too dark, overexposed or strongly
   colored gray patch are rejected with a message.
4. **Measure the color** (`vision/sample_color.py`). Takes the median CIELAB color of
   the sample window and checks the spread, to flag bubbles, glare or uneven mixing.
5. **Calibrate and predict** (`model/calibrate.py`, `model/predict.py`). The color
   distance (delta E) from the 0 mg/L blank is fitted to concentration with a
   degree 1 or 2 polynomial, chosen by leave-one-out error. A new sample is converted
   to mg/L, given an error estimate, flagged if it is close to a limit, and flagged as
   out of range if it is outside the calibrated standards.
6. **Web app** (`app.py`). A Streamlit page with camera and upload, the estimated
   value, a status banner, an overlay showing what was detected, and diagnostics.

---

## Results (simulated validation)

Calibration standards: [list the concentrations from `config.py`] mg/L, 3 simulated
photos each, with random tilt (up to 4 degrees), light color cast and sensor noise.

| Quantity | Value |
|---|---|
| Calibrated range | 0 to 2 mg/L |
| R² (calibration) | 0.9956 |
| Leave-one-out error | 0.054 mg/L (optimistic, replicates are correlated) |
| Error on held-out simulated photos | 0.054 mg/L, n =  4 |

Held-out photos (generated separately, never used in calibration):

| True (mg/L) | Measured (mg/L) | Error | Results |
|---|---|---|---|
|  0.05     0.040   -0.010  acceptable/not_detected
    0.25     0.173   -0.077  acceptable/ok
    0.55     0.551   +0.001  permissible/ok
    1.40     1.474   +0.074  exceeds/ok
    2.50         -        -  above_range (outside calibrated range) |

The 2.5 mg/L photo is above the calibrated range, so the app should report "above the
calibrated range" instead of a number.

These photos come from the same simulator as the calibration photos, so the real
accuracy on real water is expected to be worse.

---

## Limitations

- It is a **screening** tool, not a lab result. Anything near or above a limit should
  be confirmed by an accredited lab.
- Everything above was **tested on simulated photos only**.
- It is meant for **clear water**. Cloudy or colored samples change the color and
  would give wrong numbers.
- Interference from other substances in real water has **not been tested**. Check the
  interferences listed for the reagent you use.
- The same container and the same liquid depth must be used for the standards and for
  unknown samples, because depth changes the color strength.
- Perspective mapping uses a single marker, so accuracy drops at steep angles or far
  from the marker. Keep the card flat and photograph it from straight above.
- A calibration only applies to the reagent batch, container and lighting range it was
  made with. Changing any of them needs a new calibration.
- The calibrated range is 0 to [2] mg/L. Above it, the sample should be diluted and
  measured again.

---

## Run it

```bash
pip install -r requirements.txt
python generate_synthetic_data.py   # simulated photos only
python -m model.calibrate
python evaluate_fresh.py
streamlit run app.py
```

To switch to real data later, remove the simulated files first so they can't mix with
real photos, then add your own photos named `<conc>_<n>.jpg` in `data/standards/`:

```bash
rm data/standards/* data/calibration.json data/standards_lab.npy
python -m model.calibrate
```

The printable card is `assets/reference_card.pdf`. Print it at 100% scale on matte
paper and check that the line on the sheet measures 50 mm. If you change a patch size
in `config.py`, run `python make_card.py` to make a new card.

---

## Project structure

```text
├── app.py                      # Streamlit web UI
├── config.py                   # Card geometry, BIS limits, calibration settings
├── generate_synthetic_data.py  # Simulated card photos (standards and held-out)
├── evaluate_fresh.py           # Accuracy table for the held-out photos
├── make_card.py                # Makes assets/reference_card.pdf from config.py
├── requirements.txt
├── vision/
│   ├── card_detect.py          # ArUco marker detection and perspective mapping
│   ├── color_correct.py        # Gray-patch white balance
│   └── sample_color.py         # CIELAB color extraction and spread check
├── model/
│   ├── calibrate.py            # Curve fitting and leave-one-out error
│   └── predict.py              # Concentration estimate and limit check
├── assets/
│   └── reference_card.pdf      # Printable reference card
└── data/
    ├── standards/              # Calibration photos, named <conc>_<n>.jpg
    ├── fresh_test/             # Held-out photos for validation
    ├── standards_lab.npy       # Extracted colors (written by calibrate.py)
    └── calibration.json        # Fitted curve and valid range (written by calibrate.py)
```

---

## What's next

When I have lab access again, I'll make real iron standards with the phenanthroline
method, photograph them on the printed card and replace the simulated data. After
that I want to test a few real groundwater samples against a lab reading, and try
the app on different phones and lighting.
# SHOULDER-SHIFT v4

**Offline video-based screening of candidate two-wheeler shoulder-to-carriageway transitions**  
**Hackathon theme:** Protecting Two-Wheeler Riders and Pedestrians

## Project summary
SHOULDER-SHIFT v4 is an offline video-audit prototype that screens road footage for **candidate** two-wheeler shoulder-to-carriageway transitions. It combines Ultralytics YOLO11s object detection (`yolo11s.pt`), BoT-SORT tracking (`botsort_shoulder_shift.yaml`), road-edge estimation or operator calibration, trajectory checks, frame-wise audit logging and exportable review artefacts.

The tool supports human video triage. It is not a real-time rider-warning system, automated enforcement system, collision predictor or crash-risk estimator.

## Confirmed user test
The user reports that `SHOULDER_SHIFT_v4_FINAL_FIXED.py` was run successfully on a 434-frame clip. The run processed **434 frames and produced 0 candidate events**. The user also reports that all four outputs were downloaded and opened successfully in the same session:
- `shoulder_shift_v4_candidates.csv`
- `shoulder_shift_v4_frame_audit.csv`
- `shoulder_shift_road_safety_action_report.txt`
- `shoulder_shift_v4_annotated.mp4`

This is documented as a **user-tested no-event run** only. It does not validate positive-event detection or establish accuracy.

## Dataset and video attribution

**Dataset:** SIDDI — STRC@IIITS Driving Dataset for India  
**Institution/group:** Smart Transportation Research Group / Smart Transportation Research Centre, IIIT Sri City  
**Video used:** `v1.mp4` (as identified by the project team)  
**Test segment:** 02:09–02:25 of the source video; the test clip used for the reported run contains 434 frames.  
**Dataset information:** https://iiits.ac.in/research/research-groups/smart-transportation-group/  
**Dataset download location published by IIIT Sri City:** https://drive.google.com/drive/folders/1roseEnOTW7dPQ_dtyIUZb5bVYuCyiRKW?usp=sharing

The IIIT Sri City Smart Transportation Group describes SIDDI as an India-specific driving dataset collected across small towns and outskirts in South India, and states that the dataset is made available for further investigation and testing. The institute page does not, in the material reviewed here, specify a named licence for this particular video. Accordingly, this project records the dataset source and the stated academic/non-commercial evaluation purpose, but does not assert a particular licence or redistribution permission. Confirm the applicable terms with the dataset provider before redistributing the source video or derived footage.

**Project use note:** The 434-frame segment was used for academic, non-commercial research-prototype evaluation for the road-safety hackathon. The reported test produced 0 candidate events; it is a no-event run, not positive-event validation.

## Technical stack and credits
- **Detector:** Ultralytics YOLO11s weights, `yolo11s.pt`. The user identifies the model distribution/licence as **AGPL-3.0**; verify the exact applicable model and software licence terms and include the required attribution.
- **Tracker:** BoT-SORT through Ultralytics, configured by `botsort_shoulder_shift.yaml`.
- **Application:** Python and Streamlit.
- **Video/image processing:** OpenCV and NumPy.
- **Tabular outputs:** pandas.
- Add exact package versions from the tested environment (`pip freeze`) before final public release.


### Model Selection Note
- **Application default model:** `yolo11n.pt`
- **Benchmark model selected for the reported 434-frame run:** `yolo11s.pt`
- Users can select any supported model (`yolo11n.pt`, `yolo11s.pt`, or `yolov8n.pt`) from the application sidebar dropdown.

## Setup (Windows PowerShell)
Place `SHOULDER_SHIFT_v4_FINAL_FIXED.py` and `botsort_shoulder_shift.yaml` in the same folder, then run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install streamlit opencv-python-headless numpy pandas ultralytics
python -m streamlit run SHOULDER_SHIFT_v4_FINAL_FIXED.py
```

Use the exact tested model weights `yolo11s.pt`. If the weights are downloaded on first use, retain the corresponding model/licence information and note the exact version used.

## Outputs
1. Candidate event CSV.
2. Frame-wise audit CSV.
3. Road-safety action report TXT.
4. Annotated MP4.

## Measurement and interpretation limits
- Every automatically flagged event is a candidate requiring manual review.
- The foot-point proxy is the detection bounding-box bottom-centre, not a measured tyre/wheel contact point.
- Road-edge-relative and nearby-vehicle distances are image-space pixels, not metres.
- The application does not estimate speed, TTC, collision probability or crash likelihood.
- Zero candidate events do not prove that a road segment is safe.

## Validation status
Confirmed user-reported test: 434 frames processed, 0 candidate events, four output files downloaded and opened. A manually verified positive event and an independently annotated ground-truth evaluation set have not yet been established. Precision, recall, false-positive rate, false-negative rate and generalisation performance are therefore **not claimed**.

## Limitations and next work
Road-edge estimation may fail on unmarked roads, glare, shadows, occlusion, curves or changing camera viewpoints. Object detection and tracking may miss or switch identities. Results depend on video quality, camera geometry, model and settings. Validate against manually annotated positive and negative clips before any operational use.

## Responsible-use disclaimer
Research prototype only. Candidate outputs must be checked against original footage and, where appropriate, a physical site inspection. Do not use automated outputs alone for enforcement, rider warnings, infrastructure decisions or claims of crash reduction.


## Demo and Pitch Links
- **SHOULDER_SHIFT_v4_Demo Video.mp4:** <https://drive.google.com/file/d/1WVdVZN9t4gKNsxzQHOAfZYf-5KoVMXOz/view?usp=sharing>
- **SHOULDER_SHIFT_PITCH_DECK_FINAL.pdf:** <https://docs.google.com/presentation/d/1C5qQ9ZYQdtMxLfj1pnySql7JNavv6iO1/edit?usp=sharing&ouid=100557429312693044100&rtpof=true&sd=true>
- **SHOULDER_SHIFT_IDEA_BRIEF_FINAL_DRAFT.pdf:** <https://drive.google.com/file/d/1JnQ02GgFZjyH8kzvsUW0G9kYsO2thGeC/view?usp=sharing>

- **GitHub Repository:** <https://github.com/LuvBiloniya123/shoulder-shift-v4.git>
- **Live Audit System Portal (Open Directly):** <https://shoulder-shift-v4-akk5cbnhltebtqv3gwzsdw.streamlit.app>


## Team
- **Luv Biloniya** — Solo Participant & Math Engineer (Bachelor of Science ( Honours With Research ) Mathematics - 4 Years , Deen Dayal Upadhyaya College, University of Delhi)

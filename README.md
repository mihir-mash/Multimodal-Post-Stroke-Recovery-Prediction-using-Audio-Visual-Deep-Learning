# Evaluating Multimodal Features for Post-Stroke Orofacial Assessment Under Subject-Independent Validation

Mihir Mashruwala, Lokesh Sahuji, Kirtan Gosalia, Ketan Gaikwad and Shruti Mathur

Dwarkadas J. Sanghvi College of Engineering, Mumbai, India

The study evaluates how well facial movement, speech, clinical metadata and task context estimate clinician ratings of orofacial function after stroke. This repository contains the facial landmark experiments, their statistical audits and exploratory audio and video pipelines.

## Study design

The video experiments use 105 recordings from 14 participants performing nine tasks in the post-stroke subset of the Toronto NeuroFace Database. Two speech-language pathologists (SLPs) rated symmetry, range of motion (ROM), speed, variability and fatigue. Each component is averaged across the two raters. The total score sums the five component means and ranges from 5 to 25.

Leave-one-subject-out (LOSO) validation holds out all recordings from one participant in each of 14 folds. The temporal models use 68 manually annotated 2D landmarks per selected frame. They combine face-width-normalized coordinates with displacement rates computed from the original frame indices and video frame rate.

The paper reports a mean absolute error (MAE) of 2.1898 for the total-score BiLSTM ensemble and 1.9163 for the task-mean baseline. For the five components, the corresponding macro MAEs were 0.5985 and 0.5859. None of the 120 facial-motion associations survived false discovery rate correction after wild cluster bootstrapping.

The paper also evaluates Ridge regression on 42 matched audio-video observations from the same participants across three speech tasks. The repository includes audio feature extraction and fusion examples. The matched-subset Ridge analysis, nested validation and permutation test have no dedicated implementation here.

## Run the notebooks in Google Colab

1. Upload the repository to Google Drive and open the notebook you want to run in Colab.
2. Mount Drive using the notebook's first code cell. In a fresh runtime, install the notebook dependencies in a separate cell. The full [requirements.txt](requirements.txt) also covers the exploratory scripts.

   ```python
   %pip install "numpy>=1.24,<2" "pandas>=2,<3" "openpyxl>=3.1" scipy scikit-learn matplotlib "statsmodels>=0.14" wildboottest "opencv-contrib-python>=4.8,<4.12"
   ```

   Use Colab's PyTorch installation. Restart the runtime if prompted, then mount Drive again.

3. Replace `Path("path")` in the notebook with the directory containing the inputs below. For example, use `Path("/content/drive/MyDrive/Neuroface IPD/stroke")`. Check `BASE` in 1A and 1B, `BASE_1C` in the motion analysis and `BASE_1CVAL` in the audits. Both 1B notebooks include a separate motion analysis with a hard-coded `BASE_1C` path.
4. Run the cells in order. Each analysis writes a timestamped output directory under its configured base directory.

## Required data

Obtain the Toronto NeuroFace data through the dataset provider. The repository requires a separately prepared PyTorch file containing the timestamped annotations. The data, prepared file and model checkpoints are outside this repository.

```text
stroke/
├── VideoInfoFile_PS.xlsx
├── SLP_Assessment_PS.xlsx
└── Processing files/
    └── stroke_landmark_dataset_v3_timestamped.pt
```

- **Landmark file** — A dictionary with 105 aligned entries in each of `subjects`, `tasks`, `filenames`, `landmarks` and `frame_ids`. Each recording needs a finite array of shape `(T, 68, 2)` and `T` strictly increasing original frame indices, with at least two frames. The total-score notebook also reads `labels_raw_tot_avg`, the mean of the two raters' total scores.
- **Video workbook** — One row per recording with a unique `File Name` and a positive `Framerate (fps)`.
- **SLP workbook** — Required for component scores, the four-component total and motion analyses. Match `File Name` to the landmark file and video workbook. Use paired columns such as `Symmetry (SLP1)` and `Symmetry (SLP2)` for each component, with `ROM` as the range-of-motion column prefix.

## Experiments

| Notebook | Analysis | Main results |
| --- | --- | --- |
| [1A · Total score](Experiment_1A/Experiment1_Temporal_Facial_Landmark_LOSO.ipynb) | Temporal BiLSTM with attention and task embeddings, compared with task means and facial-summary Ridge regression | `oof_predictions_105.csv`, `overall_metrics.csv` |
| [1A · Total without fatigue](Experiment_1A/Experiment1_Total4_NoFatigue_LOSO.ipynb) | Sensitivity analysis using the sum of the four remaining component means, ranging from 4 to 20 | `oof_predictions_105.csv`, `overall_metrics.csv` |
| [1B · Five components](Experiment_1B/Experiment1B_Multitask_SLP_Assessment_LOSO.ipynb) | Multi-output BiLSTM and baselines for all five SLP dimensions | `oof_predictions_105_multitarget.csv`, `overall_metrics_by_dimension.csv` |
| [1B · Four components](Experiment_1B/Experiment1B_Multitask_4D_NoFatigue_LOSO.ipynb) | Multi-output sensitivity analysis excluding fatigue | `oof_predictions_105_multitarget.csv`, `overall_metrics_by_dimension.csv` |
| [1C · Face width](Experiment_1C/Experiment1C_FaceWidth_Colab.ipynb) | Regional motion associations using face-width normalization, including a balanced subset of 84 recordings across six tasks | `balanced_comparison.csv`, `wild_cluster_bootstrap_associations.csv` |

The 1A and 1B models average predictions across seeds 17, 29 and 43. Their run directories also contain fold checkpoints, training logs, task- and subject-level metrics, bootstrap summaries and `run_config.json`.

## Reproduce the paper's facial-motion analysis

1. Run the final Experiment 1C section of the [five-component notebook](Experiment_1B/Experiment1B_Multitask_SLP_Assessment_LOSO.ipynb). It centers landmarks at the midpoint between the eyes and scales by interocular distance, as in the paper. It saves `analysis_dataset_105.csv` and `subject_task_adjusted_associations.csv` in `Experiment1C_FacialMotion_Associations_*`.
2. Open the [revised validation audit](Experiment_1C/Experiment1C_Validation_Audit_FIXED_v2.ipynb). Set `EXP1C_FOLDER_OVERRIDE` to the full path of that run or leave it as `None` to select the most recently modified matching directory. The [earlier audit](Experiment_1C/Experiment1C_Validation_Audit.ipynb) uses the same input convention.
3. For the landmark overlay, place the original recording under the data directory or set `VIDEO_PATH_FOR_OVERLAY` to the video corresponding to `OVERLAY_RECORD_INDEX`. Check the numbered landmarks against the annotation documentation before setting `TOPOLOGY_CONFIRMED = True`.
4. Review `feature_rebuild_comparison.csv` and `original_statistics_reproduction.csv` before interpreting `wild_cluster_bootstrap_associations.csv`. The audit tests 24 motion features against five dimensions with 9,999 bootstrap replications per test. It also saves leave-one-subject-out sensitivity summaries.

The standalone face-width notebook runs its own bootstrap and sensitivity checks in `Experiment1C_FaceWidth_*`. The validation audits rebuild features using interocular distance, so use the 1B output for the paper's analysis.

## Exploratory BiLSTM code

[BiLSTM_Codes](BiLSTM_Codes/) contains Colab exports with notebook commands, placeholder file paths and steps that share session state. Run the relevant sections in Colab after supplying your inputs and saved weights.

| Files | Purpose |
| --- | --- |
| `landmarks+task.py` | RealSense recordings, dlib landmark extraction and landmark/task encoders |
| `audio_encoder.py` | WAV processing, Wav2Vec2 experiments, acoustic features and scaler export |
| `metadata_encoder.py` | Clinical CSV processing and metadata embeddings |
| `vidmultimodal.py`, `multimodal.py` | Fusion experiments using saved features and encoders |
| `video_only_pipeline.py`, `audio_video_pipeline.py` | MediaPipe video and audio-video inference examples |

For the full dependency set, use Python 3.11 in a fresh environment and run `python -m pip install -r requirements.txt`. Building dlib from source requires CMake and a C++ compiler. The landmark script also needs `shape_predictor_68_face_landmarks.dat`. The audio-video pipeline needs the trained model and its matching scaler.

Use the versions in the requirements file in place of the exported install and upgrade commands. MediaPipe 0.10.21 supports the scripts' `mp.solutions.face_mesh` API, and MoviePy 1.x provides `moviepy.editor`. Colab supplies `google.colab` for Drive mounting and uploads.

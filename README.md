# AgeSense v3 - Numeric Age & Gender Detection (Streamlit)

## What's inside
- `app.py` - Premium-styled Streamlit app (gradient hero header, glassmorphism cards,
  numeric age display, gender confidence meter, multi-face support).
- `AgeSense_v3_UTKFace_Numeric_Age_Gender.ipynb` - Colab notebook: connects to Kaggle,
  downloads UTKFace, trains both models, and saves `models/agesense_models.pkl`.
- `requirements.txt` - dependencies for Streamlit Cloud.
- `models/` - EMPTY in this package. Run the notebook once to generate
  `models/agesense_models.pkl`, then drop that file into this folder before deploying.

## Why there's no .pkl file yet
`agesense_models.pkl` has to be trained on the real ~23,000-image UTKFace dataset
from Kaggle, using your own Kaggle username/API key. That training step only happens
when you run the notebook - there's no way to hand you a genuinely trained model
without running that step first.

## Steps to get a working app
1. Open `AgeSense_v3_UTKFace_Numeric_Age_Gender.ipynb` in Google Colab.
2. Run all cells top to bottom; paste your Kaggle username + API key when prompted.
3. The notebook downloads a `agesense_streamlit_app.zip` at the end containing
   `models/agesense_models.pkl` already in place alongside app.py and requirements.txt
   - you can use that zip's contents directly, or copy just the models/agesense_models.pkl
   file into this folder.
4. Create a new GitHub repository at github.com.
5. Use "Add file -> Upload files" to upload app.py, requirements.txt, README.md, and the
   models/ folder (containing agesense_models.pkl), keeping this same folder structure.
6. Go to share.streamlit.io, sign in with GitHub.
7. Click "New app", choose your repo/branch, set main file to app.py, click "Deploy".

## Notes
- agesense_models.pkl is a plain scikit-learn pickle (RandomForestRegressor +
  LogisticRegression pipelines) - small, and uploads to GitHub with no issues.
- MobileNetV2 ImageNet weights download automatically the first time the app runs
  (Streamlit Cloud has internet access), so they don't need to be committed to the repo.
- To improve accuracy, increase MAX_SAMPLES in the notebook (or set it to None to use
  the entire dataset) and re-run the training + save steps.

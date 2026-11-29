# Streamlit Community Cloud deployment

**User-supplied app:** https://defectvision-xyfnftbfgeeg9gysw9ws4p.streamlit.app/ .
Live health/full updated-inference verification is pending from this restricted environment.

This is prepared for a CPU Streamlit process; training is offline. No dataset is needed in the hosted app.
Sites hosting uses static/Worker outputs and does not run this Python ML server; use the requested
Streamlit Community Cloud architecture. Publishing is not authorized merely by generating this project.

1. In a working Python 3.11 environment install `requirements-train.txt`, prepare the full dataset,
   train, evaluate, run engineering/UI tests and regenerate submission files.
   PyArrow is pinned to 19.0.1 to remain compatible with the project's NumPy 1.26 environment.
2. Run `python -m scripts.check_submission`. Resolve every training/evaluation/readiness failure.
   Inspect `results/artifact_sizes.json`: each file must be below GitHub's regular 100 MiB hard limit;
   the checker warns at 50 MiB and flags a 200 MiB model bundle budget. These are project budgets,
   not a guarantee of hosting RAM. ResNet18 is about 45 MB; actual saved sizes must be measured.
3. Keep only trusted `models/registry.json`, its 60 `.joblib` files, the local pretrained `.pth`,
   `src/`, `app.py`, `requirements.txt`, `.streamlit/config.toml`, `results/metrics.json`,
   `results/curves.json`, result CSVs and relevant docs in the deployment repo. Retain notices.
   Raw data, archives, feature caches, credentials and environments stay out of Git.
   `python -m scripts.build_deployment` prepares `dist/streamlit_deployment` and
   `dist/DefectVision_Streamlit_deployment.zip` from an explicit allowlist after full evaluation.
   Run `python -m scripts.verify_deployment` to exercise the prepared folder in an isolated process:
   model/demo checksums, all five pages, real inference and history, with no raw dataset present.
   It includes only the small, attributed demonstration assets, not the raw dataset or instructor templates.
   The command packages local files and does not publish them.
4. Authenticate to GitHub yourself, create a repository, and review the proposed files. For a new repo:

   ```text
   cd dist/streamlit_deployment
   git init
   git add .
   git status
   git commit -m "Implement DefectVision semester project"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/DefectVision.git
   git push -u origin main
   ```

   Run these commands from the prepared deployment folder, after reviewing its files and authorizing
   publication. It excludes instructor templates and raw data; its small demonstration assets retain
   their explicit attribution/license notice. A private GitHub repo may be appropriate; review the
   cloud app's sharing settings separately. Authenticate through GitHub/Git Credential Manager yourself;
   do not send passwords or access tokens in chat.
5. Sign in at https://share.streamlit.io with your GitHub account, authorize repository access and
   choose **Create app**. Select repository, branch `main`, entrypoint `app.py`, and Python **3.11**
   in advanced settings. No secrets are required by this app. Click Deploy only after authorizing it.
6. Read build logs. If an estimator version warning occurs, train and serve with the same
   scikit-learn/joblib versions; do not ignore it. The app caches one active inspector to limit backbone
   memory use. Switching categories/models incurs a cold load; measure the host's actual memory use.
7. Verify the real URL: inspect a normal and defective local test example with a known category,
   compare its scores against notebook inference, visit all five pages, and download history CSV.
   An HTTP health response alone is not a full inference acceptance test.
8. Run `python -m scripts.set_deployment_url https://YOUR-REAL-APP.streamlit.app` from a network-enabled
   environment. It checks the Streamlit health endpoint before writing the URL into the notebook first
   cell, `deployment.json` and README. Keep the notebook's separate deployment-verification cell for
   the Colab record. Regenerate the source bundle and presentation afterwards.

If credentials or authorization are missing, those account steps are manual. Never put tokens in source,
terminal command arguments, model files, screenshots or the notebook.

Official guide: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app
Review current host resource limits before publication; no cloud account or capacity has been verified here.

## Spatial update

After `scripts.train_localization` and `scripts.report_localization` complete, packaging includes the
15 additional trusted banks, spatial registry and actual image/pixel result metadata. Run the updated
deployment smoke test, commit the prepared folder and use Publish_DefectVision.bat from your normal
Windows session. The inspection default becomes patch_nn for its requested map output, with the
original core candidate retained for the four-experiment study. Test the actual cable/leather examples,
fixed-scale map, analytics and history after the cloud update. Do not claim every example is correct.

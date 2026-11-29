# DefectVision AI — Streamlit deployment package

Entry point: `app.py`. Use Python 3.11 and `requirements.txt`.
Contains the 60 core category models, actual full-dataset results and the local frozen backbone.
If present, models/localization contains 15 separately evaluated exploratory patch-neighbor models
with genuine spatial maps; results/localization documents their image and 224-square pixel metrics.
No raw dataset, feature caches, instructor templates, credentials or training environment is included.
The small, attributed resized demonstration set has its own CC BY-NC-SA 4.0 license notice.
See docs/deployment.md for setup. The app URL remains pending until cloud deployment and inference are verified.

Academic prototype; not certified industrial safety equipment. Dataset attribution: MVTec Software GmbH,
Bergmann et al., CVPR 2019 / IJCV 2021, original MVTec AD, CC BY-NC-SA 4.0 (noncommercial).
https://www.mvtec.com/research-teaching/datasets/mvtec-ad
https://creativecommons.org/licenses/by-nc-sa/4.0/
Torchvision ImageNet ResNet18 is used for fixed pretrained features; preserve upstream notices.

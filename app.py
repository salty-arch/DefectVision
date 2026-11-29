"""DefectVision AI — run with: streamlit run app.py"""
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from PIL import UnidentifiedImageError
from src.config import ROOT, CATEGORIES, EXPERIMENTS
from src.inference import Inspector, read_registry
from src.preprocessing import load_rgb
from src.demo import demo_reference
from src.localization import read_spatial_registry, SpatialInspector, anomaly_overlay

st.set_page_config(page_title='DefectVision AI', page_icon='🔬', layout='wide')
st.markdown('''<style>
.block-container{max-width:1300px;padding-top:2rem}
h1{letter-spacing:-.035em} div[data-testid="stMetric"]{background:#122236;
padding:1.2rem;border:1px solid #29435a;border-radius:12px}
div[data-testid="stSidebar"]{border-right:1px solid #29435a}
.eyebrow{color:#22d3ee;letter-spacing:.2em;font-size:.78rem;font-weight:700}
.intro{color:#a8b9cc;max-width:850px;font-size:1.1rem}
</style>''', unsafe_allow_html=True)


@st.cache_resource(max_entries=1)
def inspector(category, experiment, registry_stamp, model_dir, baseline_mode):
    if experiment=='patch_nn':
        return SpatialInspector(category,Path(model_dir),ROOT/'results')
    return Inspector(category, experiment, Path(model_dir), allow_baseline=baseline_mode)


def read_results(model_dir, result_dir, baseline_mode):
    path = result_dir/'metrics.json'
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding='utf-8'))
    expected_status = 'baseline_complete' if baseline_mode else 'complete'
    expected_rows = 30 if baseline_mode else 60
    if payload.get('status') != expected_status or len(payload.get('metrics', [])) != expected_rows:
        return None
    # Do not display results from an old model registry.
    from src.dataset import sha256_file
    registry_file = model_dir/'registry.json'
    if not registry_file.exists() or sha256_file(registry_file) != payload['registry_sha256']:
        return None
    return payload


model_dir, result_dir, baseline_mode = ROOT/'models', ROOT/'results', False
try:
    registry = read_registry()
    if registry is None and (ROOT/'models/baseline/registry.json').exists():
        model_dir, result_dir, baseline_mode = ROOT/'models/baseline', ROOT/'results/baseline', True
        registry = read_registry(model_dir, allow_baseline=True)
    result_data = read_results(model_dir, result_dir, baseline_mode)
except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
    st.error(f'Artifacts need attention: {exc}')
    registry, result_data = None, None
    baseline_mode = False

st.sidebar.markdown('## ◈ DefectVision **AI**')
st.sidebar.caption('INDUSTRIAL QUALITY INSPECTION')
page = st.sidebar.radio('Workspace', ['Dashboard', 'Product Inspection', 'Model Analytics',
                                      'Inspection History', 'About and Methodology'], key='workspace_page')
st.sidebar.divider()
st.sidebar.success(f'{len(registry["artifacts"])} core detectors available') if registry else st.sidebar.warning('Models unavailable')
st.sidebar.caption('AIC354 · COMSATS Lahore · Fall 2026')
st.sidebar.caption('Academic prototype. Not a certified industrial safety system.')
st.session_state.setdefault('history', [])
st.markdown('<p class="eyebrow">DEFECTVISION / QUALITY INTELLIGENCE</p>', unsafe_allow_html=True)
available_experiments = ([e for e in EXPERIMENTS if all(f'{e}/{c}' in registry['artifacts'] for c in CATEGORIES)]
                         if registry else list(EXPERIMENTS))
core_experiments = available_experiments.copy()
try:
    spatial_registry = read_spatial_registry() if not baseline_mode else None
except (ValueError,OSError,KeyError,json.JSONDecodeError):
    spatial_registry = None
if spatial_registry is not None:
    available_experiments = core_experiments+['patch_nn']
    st.sidebar.caption('15 spatial detectors available with evaluated anomaly maps.')
if baseline_mode:
    st.warning('HOG baseline only: both traditional experiments cover all 15 categories. '
               'ResNet experiments and final model are pending; this is not the completed four-model comparison.')

if page == 'Dashboard':
    st.title('A closer look. A smarter inspection.')
    st.markdown('<p class="intro">Inspect industrial products with category-specific anomaly detectors. '
                'Compare classical vision with frozen deep features, with traceable decisions and evaluation.</p>',
                unsafe_allow_html=True)
    stats = st.columns(4)
    stats[0].metric('Benchmark images', '5,354')
    stats[1].metric('Product categories', '15')
    stats[2].metric('Trained / required core experiments', f'{len(core_experiments) if registry else 0} / 4')
    stats[3].metric('Core detectors', len(registry['artifacts']) if registry else 'Pending')
    st.caption('Benchmark specifications above describe official MVTec AD; they are not a claim of locally loaded data.')
    if spatial_registry:
        st.info('Additional spatial inspection is available: 15 evaluated patch-neighbor detectors with real anomaly maps. '
                'This exploratory extension is separate from the four core experiments.')
    if registry:
        st.success(f"Validated full dataset: {registry['dataset']['total_images']:,} images. "
                   f"Predeclared core candidate: {registry.get('final_model') or 'Pending — ResNet18+kNN'}.")
    else:
        st.warning('Training has not completed. Prepare the full dataset, train all four experiments, '
                   'then evaluate. See README.md for commands. Inspection is disabled until artifacts are ready.')
    left, right = st.columns([3, 2])
    with left:
        st.subheader('Supported product lines')
        st.write(' · '.join(c.replace('_', ' ').title() for c in CATEGORIES))
        st.subheader('From image to inspection')
        st.write('Select a category → upload an image → extract visual features → score against normal references '
                 '→ compare with a calibrated threshold → review the recommendation.')
        st.info('Open Product Inspection or Model Analytics from the workspace navigation.')
    with right:
        st.subheader('Measured performance')
        if result_data:
            macro = pd.DataFrame(result_data['macro'])
            if baseline_mode:
                st.dataframe(macro[['experiment','auroc','average_precision','f1']], hide_index=True)
                st.caption('Measured HOG baselines. These are not final-model results.')
            else:
                row = macro[macro.experiment == result_data['selected_model']].iloc[0]
                st.metric('Core candidate · macro AUROC', f'{row.auroc:.3f}')
                st.metric('Core candidate · macro average precision', f'{row.average_precision:.3f}')
            st.caption('Equal-weight means over 15 categories on the unchanged official test split.')
        else:
            st.caption('Full evaluation results are pending. No estimated performance is displayed.')

elif page == 'Product Inspection':
    st.title('Product inspection')
    st.write('Choose the correct product category before inspection. Scores are model-specific, not probabilities.')
    st.caption('Predictions can miss defects and raise false alarms. Dataset demo reference labels are shown separately after inspection.')
    if spatial_registry:
        st.info('Choose patch_nn for spatial inspection and a model-generated anomaly heatmap. '
                'The four original models provide image-level decisions.')
    a, b = st.columns(2)
    category = a.selectbox('Product category', CATEGORIES, format_func=lambda x: x.replace('_', ' ').title(), key='inspection_category')
    # Default chosen for the requested map capability, before extension test results.
    # The original core study's predeclared candidate/metrics remain unchanged.
    selected = 'patch_nn' if spatial_registry else (registry.get('final_model') if registry else None)
    default = available_experiments.index(selected) if selected in available_experiments else 0
    experiment = b.selectbox('Detection model', available_experiments, index=default, key='inspection_model')
    source = st.radio('Image source', ['Upload image', 'Demo image'], horizontal=True, key='inspection_source')
    image_source, data_root = None, None
    if source == 'Upload image':
        image_source = st.file_uploader('JPG, JPEG or PNG · up to 10 MB and 16 megapixels', type=['jpg', 'jpeg', 'png'])
    else:
        location = ROOT/'data/processed/dataset_location.json'
        if location.exists():
            data_root = Path(json.loads(location.read_text())['root'])
            examples = sorted((data_root/category/'test').glob('*/*.png'))
        else:
            data_root, examples = None, []
        # Optional deployment assets must be explicitly prepared with attribution.
        examples += sorted((ROOT/'assets/examples'/category).glob('*.png'))
        if examples:
            def label_example(path):
                defect = path.stem.rsplit('_',1)[0] if path.parent.name==category else path.parent.name
                label = 'Normal example' if defect=='good' else f'Defect example: {defect.replace("_"," ")}'
                return f'{label} · {path.name}'
            image_source = st.selectbox('Example with known reference label', examples,
                                       format_func=label_example, key='inspection_example')
            st.caption('Packaged demo images are resized MVTec AD derivatives under CC BY-NC-SA 4.0. '
                       'Live scores on resized images may differ from original-image benchmark scores.')
        else:
            st.info('No licensed examples installed. Upload your own product image, or use a local prepared dataset.')
    if image_source is not None:
        try:
            if hasattr(image_source, 'size') and not isinstance(image_source, Path) and image_source.size > 10*1024*1024:
                raise ValueError('Upload exceeds 10 MB')
            image = load_rgb(image_source)
            preview, output = st.columns([1, 1])
            preview.image(image, caption=f'{category.replace("_", " ").title()} · input image', use_container_width=True)
            with output:
                if st.button('Run inspection', type='primary', disabled=registry is None, use_container_width=True, key='run_inspection'):
                    try:
                        started = time.perf_counter()
                        with st.spinner('Running inspection…'):
                            registry_path = model_dir/('localization/registry.json' if experiment=='patch_nn' else 'registry.json')
                            stamp = registry_path.stat().st_mtime_ns
                            detector = inspector(category, experiment, stamp, str(model_dir), baseline_mode)
                            if experiment=='patch_nn':
                                report, raw_map = detector.inspect_with_map(image)
                            else:
                                report, raw_map = detector.inspect(image), None
                        report['inspection_total_ms'] = 1000*(time.perf_counter()-started)
                        report['timestamp_utc'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
                        report['filename'] = getattr(image_source, 'name', 'uploaded-image')
                        reference = demo_reference(image_source,category,data_root)
                        if reference:
                            report.update(reference)
                            report['matches_reference'] = int(report['defective'])==reference['reference_label']
                        st.session_state['history'].insert(0, report)
                        st.session_state['history'] = st.session_state['history'][:200]
                        if report['defective']:
                            st.error(report['prediction'])
                        else:
                            st.success(report['prediction'])
                        c, d = st.columns(2)
                        c.metric('Anomaly score', f'{report["anomaly_score"]:.6f}')
                        d.metric('Decision threshold', f'{report["threshold"]:.6f}')
                        st.caption(f'Potentially defective when score > threshold · '
                                   f'Inspection completed in {report["inspection_total_ms"]/1000:.2f} s '
                                   f'(image processing: {report["inference_ms"]:.1f} ms).')
                        st.info(report['recommendation'])
                        if reference:
                            truth = 'Defective' if reference['reference_label'] else 'Normal'
                            st.caption(f'Dataset reference: {truth} ({reference["reference_defect"].replace("_"," ")}). '
                                       'The annotation is not an input to the detector.')
                            if not report['matches_reference']:
                                kind = 'missed defect' if reference['reference_label'] else 'false alarm on a normal example'
                                st.warning(f'Model error on this known example: {kind}. This is an actual limitation; '
                                           'the prediction has not been changed to match the annotation.')
                        if raw_map is not None:
                            overlay, heatmap = anomaly_overlay(image,raw_map,report['map_scale'])
                            preview.image(overlay,caption='Spatial anomaly overlay: actual distances to normal reference patches',use_container_width=True)
                            preview.image(heatmap,caption='Fixed category scale: blue = low distance, red = at/above normal-calibration 99.5th percentile',use_container_width=True)
                            st.caption('Exploratory patch-neighbor model; not a full PatchCore reproduction. '
                                       'Map colors are feature distances, not defect probabilities. Pixel metrics use 224 x 224 masks.')
                        else:
                            st.caption('This detector uses global image features. Choose patch_nn for a spatial map.' if spatial_registry
                                       else 'Spatial detector training/evaluation is not installed; this model provides an image-level decision.')
                    except Exception as exc:
                        st.error(f'Inspection failed: {type(exc).__name__}: {exc}')
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            st.error(f'Cannot read image: {exc}')

elif page == 'Model Analytics':
    st.title('Model analytics')
    if not result_data:
        st.info('Actual full-dataset evaluation is pending. Run python -m scripts.evaluate_models after training.')
    else:
        metrics = pd.DataFrame(result_data['metrics'])
        macro = pd.DataFrame(result_data['macro'])
        measure = st.selectbox('Comparison metric', ['auroc','average_precision','f1','accuracy','precision','recall'])
        st.plotly_chart(px.bar(macro, x='experiment', y=measure, color='experiment',
                        title=f'Macro {measure}: equal weight per category', range_y=[0, 1]), use_container_width=True)
        category = st.selectbox('Category', CATEGORIES)
        subset = metrics[metrics.category == category]
        st.dataframe(subset, hide_index=True, use_container_width=True)
        st.plotly_chart(px.bar(subset, x='experiment', y=measure, color='experiment', range_y=[0, 1]), use_container_width=True)
        experiment = st.selectbox('Inspect curves and confusion matrix', core_experiments)
        row = subset[subset.experiment == experiment].iloc[0]
        confusion = [[int(row.tn), int(row.fp)], [int(row.fn), int(row.tp)]]
        st.plotly_chart(px.imshow(confusion, x=['Normal','Defect'], y=['Normal','Defect'], text_auto=True,
                            labels={'x':'Predicted','y':'Actual','color':'Count'}, color_continuous_scale='Blues'),
                        use_container_width=True)
        curves = json.loads((result_dir/'curves.json').read_text())
        c = curves[f'{experiment}/{category}']
        left, right = st.columns(2)
        roc = go.Figure(go.Scatter(x=c['fpr'], y=c['tpr'], mode='lines', name=experiment))
        roc.add_shape(type='line', x0=0,y0=0,x1=1,y1=1,line={'dash':'dash','color':'gray'})
        roc.update_layout(title='ROC', xaxis_title='False positive rate', yaxis_title='True positive rate')
        left.plotly_chart(roc, use_container_width=True)
        pr = go.Figure(go.Scatter(x=c['recall'], y=c['precision'], mode='lines', name=experiment))
        pr.update_layout(title='Precision-recall', xaxis_title='Recall', yaxis_title='Precision')
        right.plotly_chart(pr, use_container_width=True)
        st.download_button('Download reported results CSV', metrics.to_csv(index=False), 'defectvision_metrics.csv','text/csv')
    st.subheader('Evaluation protocol')
    if spatial_registry:
        spatial_results = json.loads((ROOT/'results/localization/metrics.json').read_text(encoding='utf-8'))
        st.subheader('Exploratory spatial extension')
        spatial_frame=pd.DataFrame(spatial_results['metrics'])
        st.dataframe(spatial_frame,hide_index=True,use_container_width=True)
        spatial_measure=st.selectbox('Spatial comparison metric',['auroc','f1','pixel_auroc','pixel_average_precision'],key='spatial_comparison_metric')
        st.plotly_chart(px.bar(spatial_frame,x='category',y=spatial_measure,range_y=[0,1],
            title=f'Exploratory spatial model: {spatial_measure}'),use_container_width=True)
        spatial_category=st.selectbox('Spatial curves and confusion category',CATEGORIES,key='spatial_curve_category')
        spatial_row=spatial_frame[spatial_frame.category==spatial_category].iloc[0]
        st.plotly_chart(px.imshow([[int(spatial_row.tn),int(spatial_row.fp)],[int(spatial_row.fn),int(spatial_row.tp)]],
            x=['Normal','Defect'],y=['Normal','Defect'],text_auto=True,
            labels={'x':'Predicted','y':'Actual'},color_continuous_scale='Blues'),use_container_width=True)
        spatial_curve=json.loads((ROOT/'results/localization/curves.json').read_text(encoding='utf-8'))[spatial_category]
        l,r=st.columns(2)
        l.plotly_chart(go.Figure(go.Scatter(x=spatial_curve['fpr'],y=spatial_curve['tpr'],mode='lines')).update_layout(
            title='Spatial model: image-level ROC',xaxis_title='False positive rate',yaxis_title='True positive rate'),use_container_width=True)
        r.plotly_chart(go.Figure(go.Scatter(x=spatial_curve['recall'],y=spatial_curve['precision'],mode='lines')).update_layout(
            title='Spatial model: image-level precision-recall',xaxis_title='Recall',yaxis_title='Precision'),use_container_width=True)
        st.caption('Follow-up developed after observing core benchmark results. Fixed normal-only fitting/calibration; '
                   'image and pixel metrics are exploratory reporting, not a new untouched test or a test-selected core replacement. '
                   'Pixel scores use 224 x 224 masks, including zero masks for normal images.')
    st.write('Official training images are all normal. Within each category, a seeded 60/20/20 split supplies '
             'fit, threshold calibration and independent normal audit sets. Scaling sees only fit data. '
             'Thresholds use a normal-only split-conformal upper quantile targeting 10% false positives. '
             'The unchanged test split is used only for final reporting. ResNet18+kNN was predeclared, '
             'not chosen by its test performance. Normal-only validation cannot establish defect recall.')

elif page == 'Inspection History':
    st.title('Inspection history')
    st.caption('Most recent 200 inspections in this browser session. Images are not retained. Refreshing/restarting may clear history.')
    history = pd.DataFrame(st.session_state['history'])
    if history.empty:
        st.info('Run a product inspection to start a report.')
    else:
        st.dataframe(history, hide_index=True, use_container_width=True)
        st.download_button('Download inspection report', history.to_csv(index=False), 'inspection_history.csv','text/csv')
        if st.button('Clear this session history'):
            st.session_state['history'] = []
            st.rerun()

else:
    st.title('About DefectVision AI')
    st.write('AIC354 Machine Learning Fundamentals semester project · COMSATS University Islamabad, Lahore Campus · Fall 2026.')
    st.subheader('Dataset and features')
    st.write('MVTec AD has 5,354 industrial images across 15 categories: 3,629 normal training images, '
             '467 normal test images and 1,258 defective test images. Pixel masks support evaluation of the separate spatial extension. '
             'The dataset is released under CC BY-NC-SA 4.0 by MVTec Software GmbH.')
    st.markdown('[Official MVTec AD dataset](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)')
    st.write('HOG encodes local edge orientation at 128×128 pixels into 1,764 features. Frozen ImageNet ResNet18 '
             'maps RGB images resized to 224×224 and normalized with ImageNet statistics to 512 features. '
             'The final classification layer is removed; no large network is trained from scratch.')
    if spatial_registry:
        st.subheader('Spatial inspection')
        st.write('The patch_nn option compares local CNN descriptors with normal reference patches. '
                 'Its genuine distance map highlights unusual regions and uses a fixed normal-calibration color scale. '
                 'Its own image threshold is calibrated on normal images. Colors are not defect probabilities. '
                 'Image and 224-square pixel evaluation are reported separately as an exploratory follow-up.')
    for title, explanation in [
        ('Isolation Forest', 'Random partitions isolate unusual observations with shorter paths. Used with HOG and ResNet18.'),
        ('One-Class SVM', 'An RBF boundary encloses typical normal HOG descriptors after training-only standardization.'),
        ('kNN distance', 'Mean Euclidean distance to five normal reference embeddings after training-only standardization. Larger distances suggest anomalies.')]:
        st.markdown(f'**{title}.** {explanation}')
    st.subheader('Reading the metrics')
    st.write('AUROC measures the probability that a random defective image receives a higher anomaly score than a '
             'random normal image. Average precision summarizes precision-recall performance across score cutoffs '
             'and depends on defect prevalence. Accuracy, precision, recall and F1 use the fixed normal-calibrated '
             'threshold. No score is a calibrated probability of a defect.')
    st.subheader('Limitations and appropriate use')
    st.write('Academic prototype, not a certified industrial safety system. Category selection is manual. '
             'Lighting, camera angle, unseen materials and domain shifts can cause errors. Global image features '
             'may miss small defects. Spatial maps are available only with the separately evaluated patch_nn extension. '
             'There is no defect-type classifier or guarantee of safety. '
             'Review suspect products with a human inspector. A normal prediction does not certify a product.')

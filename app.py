"""Local PIE replay by default; original slider demo lives under Experiments."""
from pathlib import Path
import json
import runpy
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from src.data.load_pie_annotations import load_config

st.set_page_config(page_title='Adaptive AVAS · PIE Replay',layout='wide',initial_sidebar_state='collapsed')
cfg=load_config()
views=['Dashcam replay','Experiments','Evaluation']
requested_view=st.query_params.get('view','Dashcam replay')
view=st.sidebar.radio('View',views,index=views.index(requested_view) if requested_view in views else 0)
if view=='Experiments':
    runpy.run_path('src/demo/experiments.py',run_name='__main__')
elif view=='Evaluation':
    st.title('Held-out observed crossing forecasts')
    path=Path(cfg['crossing']['report_dir'])/'metrics.csv'
    if path.exists():
        st.dataframe(pd.read_csv(path),hide_index=True)
        st.image(str(Path(cfg['models']['figures_dir'])/'crossing_comparison.png'))
        st.caption('Thresholds and model sizes selected on validation recordings. All methods use the same eligible test windows. Lead time is conditional on detected events within the 1 s forecast horizon. False escalations count false-positive runs; exposure is pedestrian time, not driving time.')
    else:
        st.info('Run python -m src.crossing.train to generate measured evaluation.')
else:
    st.markdown('''<style>
    .block-container {padding-top:2.5rem;padding-bottom:0.5rem;max-width:1480px}
    [data-testid="stMainBlockContainer"] {gap:0.5rem}
    h2 {font-size:1.55rem!important;padding-top:0!important;padding-bottom:0!important}
    [data-testid="stVerticalBlock"] {gap:0.6rem}
    </style>''',unsafe_allow_html=True)
    directory=Path(cfg['crossing']['output_dir'])/'replays'
    manifest=directory/'manifest.json'
    if not manifest.exists():
        st.warning('Replay bundles are not built. Run python -m src.crossing.train, then python -m src.crossing.replay.')
    else:
        from src.crossing.replay import component_html
        clips=json.loads(manifest.read_text())
        display_labels={c['name']:c.get('display_label',c['name'].replace('_',' ').title()) for c in clips}
        if 'crossing' in display_labels:
            closeup=json.loads((directory/'crossing.json').read_text())
            display_labels['crossing']=f"Crossing close-up · {len(closeup['rows'])/closeup['fps']:.2f} s"
        title,scenario=st.columns([3,1])
        with title:
            st.markdown('## Adaptive AVAS')
            st.caption('Recorded streets. Observed crossing. Adaptive warning.')
        with scenario:
            selected=st.selectbox('Observed scenario',[c['name'] for c in clips],format_func=display_labels.get,label_visibility='collapsed')
        bundle=json.loads((directory/f'{selected}.json').read_text())
        if bundle['video'] is None:
            st.warning('Real PIE dashcam video is missing locally. This view replays real annotations and vehicle telemetry on a blank canvas. Add the matching source video at the documented path and rebuild to enable dashcam footage.')
        html=component_html(bundle,directory)
        if hasattr(st,'iframe'):
            st.iframe(html,height=610)
        else:
            components.html(html,height=610,scrolling=True)

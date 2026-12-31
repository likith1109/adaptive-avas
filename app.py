"""Local PIE replay by default; original slider demo lives under Experiments."""
from pathlib import Path
import json
from html import escape
import runpy
from textwrap import dedent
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
    st.title('Held-out evaluation')
    st.caption('Crossing onset forecast · next 1 second · same test windows across methods')
    path=Path(cfg['crossing']['report_dir'])/'metrics.csv'
    if path.exists():
        names={
            'lstm':'Temporal LSTM',
            'mlp':'Single-frame MLP',
            'raw_ttc':'Raw TTC',
            'smoothed_ttc':'Smoothed TTC',
        }
        metrics=pd.read_csv(path).set_index('model')
        comparison=metrics.reindex(names).dropna(subset=['f1'])
        if 'lstm' in comparison.index:
            lstm=comparison.loc['lstm']
            score,coverage,misses=st.columns(3)
            score.metric('LSTM window F1',f"{lstm['f1']:.3f}",border=True)
            coverage.metric('Crossings warned in time',f"{int(lstm['detected_crossings'])} / {int(lstm['eligible_crossings'])}",border=True)
            misses.metric('Missed advance warnings',int(lstm['missed_crossings']),border=True)
        if not comparison.empty:
            st.subheader('F1 by method')
            st.caption('Window-level score · bars use the full 0–1 scale')
            html_rows=[]
            for key,row in comparison.iterrows():
                value=float(row['f1'])
                color='#5dbfa6' if key=='lstm' else '#7d91aa'
                html_rows.append(dedent(f"""
                    <div class="avas-result-row">
                        <span>{escape(names[key])}</span>
                        <span class="avas-result-track" aria-hidden="true">
                            <span style="width:{value:.3%};background:{color}"></span>
                        </span>
                        <strong>{value:.3f}</strong>
                    </div>""").strip())
            st.markdown(dedent("""
                <style>
                .avas-result-row{display:grid;grid-template-columns:minmax(100px,10rem) 1fr 4ch;
                    gap:12px;align-items:center;padding:0.45rem 0;font-variant-numeric:tabular-nums}
                .avas-result-track{display:block;height:10px;background:#808a962e;border-radius:8px;overflow:hidden}
                .avas-result-track>span{display:block;height:100%;border-radius:8px}
                </style>""").strip()+'\n'+'\n'.join(html_rows),unsafe_allow_html=True)
        st.subheader('Test metrics')
        table=metrics.rename(index={**names,'crossing_aware':'Crossing-aware (same LSTM gate)'})
        st.dataframe(table.rename_axis('Method').reset_index(),hide_index=True)
        st.caption('Lead time is measured on detected events within the one-second forecast horizon. False escalations count runs of false positives. Exposure is measured in pedestrian seconds.')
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

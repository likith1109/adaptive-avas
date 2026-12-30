"""Streamlit script smoke check; browser media behavior requires separate checking."""
import json
from pathlib import Path
from streamlit.testing.v1 import AppTest

app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=90).run()
assert not app.exception, str(app.exception)
assert app.sidebar.radio[0].value=='Dashcam replay'
assert app.selectbox[0].value=='crossing_scene'
app.selectbox[0].select('crossing').run()
assert not app.exception,str(app.exception)
app.selectbox[0].select('sidewalk_pass').run()
assert not app.exception,str(app.exception)
app.sidebar.radio[0].set_value('Evaluation').run()
assert not app.exception,str(app.exception)
assert len(app.dataframe)==1
app.sidebar.radio[0].set_value('Experiments').run()
assert not app.exception,str(app.exception)
assert any(s.label=='EV speed (km/h)' for s in app.slider)
next(s for s in app.slider if s.label=='EV speed (km/h)').set_value(15.0).run()
assert not app.exception,str(app.exception)
app.selectbox[0].select('MLP').run()
assert not app.exception,str(app.exception)
Path('reports/checkpoints/app-smoke.json').write_text(json.dumps(dict(passed=True,checks=['default replay','crossing and sidewalk selection','evaluation table','original Experiments sliders','speed change','MLP selection'],browser_media_tested=False),indent=2))
print('Streamlit AppTest passed: replay, evaluation, and original sliders')

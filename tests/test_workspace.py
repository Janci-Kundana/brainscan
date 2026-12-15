"""API contract checks. Live inference requires the seven local release checkpoints."""
import base64
import csv
import io
import unittest
from unittest.mock import patch
import torch
import numpy as np
from backend.inference import combine, LABELS
from backend.reliability import decision, policy

from fastapi.testclient import TestClient
from PIL import Image

from backend.app import app, LIMIT, MODELS, ROOT, SAMPLE
from src.models.checkpoints import CHECKSUMS, DIRECTORY

client = TestClient(app)
headers = {"Content-Type": "image/jpeg"}


def post(path, data):
    return client.post('/api/' + path, content=data, headers=headers)


def test_summary():
    assert set(client.get('/api/results/summary').json()) == set(MODELS)
    assert client.get('/api/health').json()['status'] == 'ok'


def test_validation():
    assert post('predict?model=invalid', b'x').status_code == 422
    assert post('compare', b'bad').status_code == 422
    assert post('compare', b'x' * (LIMIT + 1)).status_code == 413
    assert client.post('/api/compare', json={}).status_code == 415
    blank = io.BytesIO()
    Image.new('L', (224, 224)).save(blank, format='JPEG')
    assert post('compare', blank.getvalue()).status_code == 422


@unittest.skipUnless(SAMPLE.exists() and all((DIRECTORY / f).exists() for f in CHECKSUMS),
                     'Requires the test image and release checkpoints')
def test_live_comparison():
    data = SAMPLE.read_bytes()
    result = post('compare', data).json()
    rows = result['models']
    assert [row['id'] for row in rows] == list(MODELS)
    for row in rows:
        path = ROOT / 'results/predictions' / f"kaggle_{row['id']}_unique_clean_s42_f0.csv"
        with path.open() as stream:
            saved = next(r for r in csv.DictReader(stream) if r['image_id']=='kaggle_training_glioma_Tr-gl_1022')
        assert row['calibrated']
        if row['abstained']:
            assert row['overlay'] is None and row['label'] is None and row['probabilities'] is None
            continue
        assert row['label'] == LABELS[int(saved['pred'])]
        assert abs(sum(row['probabilities'].values()) - 1) < 1e-6
        assert row['confidence'] >= row['threshold']
        with Image.open(io.BytesIO(base64.b64decode(row['overlay']))) as im:
            assert im.size == (224, 224)
            im.verify()
    single = post('predict?model=cnn', data).json()['models'][0]
    assert single['probabilities'] == rows[0]['probabilities']


def test_profile_rejects_before_loading():
    buffer = io.BytesIO()
    grid = np.indices((224, 224)).sum(0) % 2
    Image.fromarray((grid * 255).astype('uint8')).save(buffer, format='PNG')
    with patch('backend.inference.load') as load:
        response = client.post('/api/compare', content=buffer.getvalue(), headers={'Content-Type':'image/png'})
        assert response.status_code == 422
        assert response.json()['detail']['reason'] == 'outside_profile'
        load.assert_not_called()


def test_uncertain_outputs_are_hidden():
    row, p = decision(torch.zeros(4), policy()['cnn'], LABELS)
    assert row['reason']=='low_confidence' and row['abstained']
    assert row['label'] is None and row['probabilities'] is None
    assert row['confidence']==.25
    assert p.sum()==1


def test_disagreement_and_consensus():
    a, b = torch.eye(4, dtype=torch.float64)[:2]
    row = combine([a]*4+[b]*3)
    assert row['reason']=='model_disagreement' and row['label'] is None
    assert row['agreement']==4
    accepted = combine([a]*7)
    assert accepted['label']==LABELS[0] and not accepted['abstained']


def test_scaling():
    scores=torch.tensor([4.,0.,1.,2.])
    row, p = decision(scores, {'temperature':2., 'threshold':.5}, LABELS)
    assert torch.allclose(p, (scores.double()/2).softmax(0))
    assert row['label']==LABELS[0] and row['confidence'] < scores.softmax(0).max()


def test_colour_and_transparency_are_screened():
    for color in [(255, 0, 0, 255), (1, 1, 1, 0)]:
        buf = io.BytesIO()
        Image.new('RGBA', (128, 128), color).save(buf, format='PNG')
        result = client.post('/api/compare', content=buf.getvalue(), headers={'Content-Type':'image/png'})
        assert result.status_code == 422
        assert result.json()['detail']['reason'] == 'outside_profile'

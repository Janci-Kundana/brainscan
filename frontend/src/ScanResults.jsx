import React from 'react';

const labels = { glioma: 'Glioma', meningioma: 'Meningioma', notumor: 'No tumour', pituitary: 'Pituitary' };
function pct(x) {
  if (x >= 0.999) return '≥99.9%';
  if (x < 0.001) return '<0.1%';
  return (x * 100).toFixed(1) + '%';
}

function Distribution({ result }) {
  if (result.abstained) {
    return <p role="status" className="withheld">
      {result.reason === 'model_disagreement'
        ? 'The ensemble requires at least ' + result.min_agreement + ' models to agree.'
        : 'Top score ' + pct(result.confidence) + ' falls below the ' + pct(result.threshold) + ' cutoff.'}
    </p>;
  }
  return <div className="distribution">
    {Object.entries(result.probabilities).map(([key, value]) =>
      <div key={key} className={result.label === key ? 'leading' : ''}>
        <span>{labels[key]}</span><meter aria-label={labels[key]} min="0" max="1" value={value} />
        <span>{pct(value)}</span>
      </div>)}
  </div>;
}

export default function ScanResults({ results, selected, select, names }) {
  const { ensemble, models } = results;
  const current = models.find(row => row.id === selected) || models[0];
  return <section className="scan-results" aria-label="Inference results">
    <p className="score-warning"><strong>Z-score {results.zscore ? 'on (experimental)' : 'off'}</strong> · Image profile passed · Scores were calibrated on validation slices and may be overconfident on other datasets. Research only.</p>
    {ensemble && <div className="mean-result">
      <div><p className="eyebrow">Calibrated ensemble</p><h2>{ensemble.abstained ? 'Prediction withheld' : labels[ensemble.label]}</h2>
        <p>{ensemble.agreement} of {models.length} models agreed on the leading class before individual cutoffs.</p></div>
      <Distribution result={ensemble} />
    </div>}
    <div className="result-grid">
      <div>
        <h3>{ensemble ? 'Compare models' : 'Model output'}</h3>
        <p>{ensemble ? 'Select a model to inspect its result. The ensemble averages all seven score distributions.' : 'CPU time covers the forward pass.'}</p>
        {models.map(row => <button type="button" key={row.id} className="result-row"
          aria-pressed={row.id === current.id} onClick={() => select(row.id)}>
          <span>{names[row.id]}<small>{row.inference_ms} ms · CPU</small></span>
          <span>{row.abstained ? 'Withheld' : labels[row.label]}</span><strong>{row.abstained ? '—' : pct(row.confidence)}</strong>
        </button>)}
      </div>
      <div>
        <p className="eyebrow">{names[current.id]}</p>
        <h3>{current.abstained ? 'Prediction withheld' : labels[current.label]}</h3>
        <Distribution result={current} />
        <p>The image screen can miss unrelated uploads. Do not use these results for medical decisions.</p>
      </div>
    </div>
  </section>;
}

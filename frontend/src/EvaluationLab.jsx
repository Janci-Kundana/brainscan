import React, { useEffect, useState } from 'react';
import './evaluation.css';

const base = '/evaluation/';
const labelName = (label) => label === 'notumor' ? 'No tumour' : label;
const percent = (value) => value == null ? '—' : `${(100 * value).toFixed(1)}%`;

function useReport(url) {
  const [state, setState] = useState({ loading: true });
  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      try {
        const response = await fetch(url, { signal: controller.signal, cache: 'no-store' });
        const type = response.headers.get('content-type') ?? '';
        if (response.status === 404 || (response.ok && type.includes('text/html'))) {
          setState({ loading: false });
        } else {
          if (!response.ok) throw new Error('Report request failed');
          const data = await response.json();
          if (!controller.signal.aborted) setState({ data, loading: false });
        }
      } catch {
        if (!controller.signal.aborted) setState({ loading: false, error: true });
      }
    }
    void load();
    return () => controller.abort();
  }, [url]);
  return state;
}

function Coverage({ evidence }) {
  return <p>{evidence.answered} of {evidence.total} answered ({percent(evidence.coverage)} coverage).
    {' '}Accuracy among answered cases {percent(evidence.accepted_accuracy)}.</p>;
}

function ErrorExplorer({ evidence, labels, modelNames, release }) {
  const names = Object.keys(evidence);
  const [name, setName] = useState(names[0]);
  const [cell, setCell] = useState(null);
  const run = evidence[name];
  const selected = cell && run.examples.filter((row) => row.true === cell.truth && row.predicted === cell.prediction);
  return (
    <section aria-labelledby="error-explorer-title">
      <h3 id="error-explorer-title">Classification error explorer</h3>
      <label htmlFor="evaluation-model">Evaluation model</label>
      <select id="evaluation-model" value={name} onChange={(event) => { setName(event.target.value); setCell(null); }}>
        {names.map((model) => <option key={model} value={model}>{modelNames[model] ?? model}</option>)}
      </select>
      {release && <p>The confusion matrix uses the original benchmark predictions before screening and abstention.</p>}
      <p>Accuracy {percent(run.accuracy)} · Macro-F1 {percent(run.macro_f1)}</p>
      <div className="evaluation-table"><table>
        <caption>Per-class performance</caption>
        <thead><tr><th scope="col">Class</th><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1</th><th scope="col">Cases</th></tr></thead>
        <tbody>{run.per_class.map((row) => <tr key={row.label}><th scope="row">{labelName(row.label)}</th>
          <td>{percent(row.precision)}</td><td>{percent(row.recall)}</td><td>{percent(row.f1)}</td><td>{row.support}</td></tr>)}</tbody>
      </table></div>
      <div className="evaluation-table"><table>
        <caption>Confusion matrix · rows are true labels, columns are predictions</caption>
        <thead><tr><th scope="col">True label</th>{labels.map((label) => <th scope="col" key={label}>{labelName(label)}</th>)}</tr></thead>
        <tbody>{run.confusion.map((row, i) => <tr key={labels[i]}><th scope="row">{labelName(labels[i])}</th>
          {row.map((count, j) => <td key={labels[j]}>{count ? (
            <button type="button" aria-pressed={cell?.truth === labels[i] && cell?.prediction === labels[j]}
              aria-label={`${count} cases: ${labelName(labels[i])} predicted as ${labelName(labels[j])}`}
              onClick={() => setCell({ truth: labels[i], prediction: labels[j] })}>{count}</button>
          ) : 0}</td>)}</tr>)}</tbody>
      </table></div>
      {selected && <div aria-live="polite">
        <h4>{labelName(cell.truth)} predicted as {labelName(cell.prediction)}</h4>
        <div className="lab-cards">{selected.map((row) => <article key={row.id}>
          <h5>{row.id}</h5><p>True label: {labelName(row.true)}. Prediction: {labelName(row.predicted)}.</p>
          <p>{(row.unsure || row.status === 'low_confidence') ? 'Prediction withheld · ' : ''}
            {row.status === 'outside_profile' ? 'Image screened out · ' : ''}
            {release ? 'Original benchmark score' : 'Confidence'} {percent(row.confidence)}</p>
          {row.overlay ? <img loading="lazy" src={row.overlay.startsWith('/') ? row.overlay : base + row.overlay} alt="MedCAM overlay for this test case" /> : <p>MedCAM overlay unavailable for this case.</p>}
        </article>)}</div>
      </div>}
      <h4>Confidence-based abstention</h4>
      <p>Predictions below {percent(run.threshold)} are withheld. The threshold was selected on Kaggle validation data.</p>
      {release && <p>Coverage includes image screening. {run.selective.screen_rejected} inputs failed the image screen.</p>}
      <Coverage evidence={run.selective} />
    </section>
  );
}

function ChallengeSet({ evidence }) {
  if (!evidence) return <p>External evaluation is awaiting a sourced case manifest and model predictions.</p>;
  const cohorts = { real_mri: 'Labelled real MRI', synthetic: 'Synthetic MRI stress tests', unsuitable: 'Unsuitable input stress tests' };
  return <>
    <p>Model: {evidence.model}. Cases with detected image matches are excluded from scoring. A clean image audit does not establish patient independence.</p>
    {evidence.real && <Coverage evidence={evidence.real} />}
    {Object.entries(cohorts).map(([kind, title]) => <div key={kind}>
      <h4>{title}</h4>
      <ul>{evidence.cases.filter((row) => row.kind === kind).map((row) => (
        <li key={row.id}>
          <strong>{row.id}</strong> · {row.source}
          {row.label && ` · Recorded label: ${labelName(row.label)} (${row.label_evidence})`}
          {row.exclusion ? ` · Excluded: ${row.exclusion}`
            : ` · ${row.unsure ? 'Unsure' : labelName(row.predicted)} · ${percent(row.confidence)} top score`}
        </li>
      ))}</ul>
    </div>)}
  </>;
}

export default function EvaluationLab({ names }) {
  const evaluation = useReport(base + 'evaluation.json');
  const release = useReport('/api/results/evaluation');
  const ablation = useReport(base + 'ablation.json');
  const data = release.data ?? evaluation.data;
  const comparison = data?.ensemble ?? evaluation.data?.ensemble;
  const crop = ablation.data;
  return <div className="evaluation-lab">
    {data && Object.keys(data.models).length ? <ErrorExplorer key={data.release ? "release" : "local"} evidence={data.models} labels={data.labels} modelNames={names} release={data.release} />
      : <p role="status">{evaluation.loading || release.loading ? 'Checking for verified evaluation results…'
        : evaluation.error || release.error ? 'The evaluation report could not be read.'
          : 'The error explorer and abstention metrics are awaiting completed checkpoints.'}</p>}
    <section aria-labelledby="ensemble-title">
      <h3 id="ensemble-title">Two-model ensemble</h3>
      {comparison ? <>
        <p>The validation-selected pair is {comparison.pair.map((model) => names[model] ?? model).join(' + ')}. The single-model baseline is {names[comparison.baseline] ?? comparison.baseline}.</p>
        {comparison.candidates && <p>Models evaluated for selection: {comparison.candidates.map((model) => names[model] ?? model).join(', ')}.</p>}
        <div className="evaluation-table"><table>
          <thead><tr><th scope="col">Test metric</th><th scope="col">Baseline</th><th scope="col">Ensemble</th></tr></thead>
          <tbody><tr><th scope="row">Macro-F1</th><td>{percent(comparison.baseline_macro_f1)}</td><td>{percent(comparison.macro_f1)}</td></tr>
            <tr><th scope="row">Recall · {labelName(comparison.weakest_class)}</th><td>{percent(comparison.baseline_recall)}</td><td>{percent(comparison.recall)}</td></tr></tbody>
        </table></div>
      </> : <p>Requires two completed models evaluated on the same split and seed.</p>}
    </section>
    {evaluation.data?.external && <section aria-labelledby="challenge-title">
      <h3 id="challenge-title">External scan challenge set</h3>
      <ChallengeSet evidence={evaluation.data.external} />
    </section>}
    <section aria-labelledby="ablation-title">
      <h3 id="ablation-title">Margin-crop ablation</h3>
      {crop ? <>
        <p>{crop.model}, seed {crop.seed}, with {percent(crop.margin)} cropped per edge in the crop variant.</p>
        <p>Validation macro-F1 · baseline {percent(crop.validation.baseline)} · crop {percent(crop.validation.crop)}.</p>
        <p>The selected {crop.selected} checkpoint achieved {percent(crop.test.macro_f1)} macro-F1 on the held-out test set.</p>
      </> : <p>Awaiting matched baseline and crop runs. Validation selects the checkpoint for the held-out test.</p>}
    </section>
  </div>;
}

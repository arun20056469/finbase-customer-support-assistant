import React, { useEffect, useState } from 'react';
import { fetchHealth } from '../services/api.js';

const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '');

export default function EvaluationDashboard() {
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetch(`${API_BASE}/api/evaluation`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error('Evaluation report not available'))))
      .then(setData)
      .catch(() => fetch('/evaluation/report.json').then((r) => (r.ok ? r.json() : Promise.reject(new Error('Evaluation report not available')))))
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
    fetchHealth().catch(() => {});
  }, []);

  if (loading) return <div className="panel-placeholder">Loading evaluation results…</div>;
  if (error || !data) return <div className="panel-placeholder">{error || 'No evaluation results found.'}</div>;

  const best = [...(data.retrieval?.configs || [])].sort((a, b) => b.mrr - a.mrr)[0];
  const ans = data.answers || {};

  return (
    <div className="eval-page">
      <div className="eval-header">
        <h2>RAG Evaluation Report</h2>
        <p>Measured against a 32-question answer key built from the six FinBase PDFs — including unanswerable and prompt-injection prompts.</p>
      </div>

      <div className="metric-grid">
        <Metric label="Answer correctness" value={ans.answer_correctness} />
        <Metric label="Groundedness" value={ans.groundedness} />
        <Metric label="Citation accuracy" value={ans.citation_accuracy} />
        <Metric label="Hallucination rate" value={ans.hallucination_rate} inverse />
      </div>

      {best && (
        <div className="eval-note">
          <strong>Best retrieval configuration:</strong> {best.label} — Precision@{data.retrieval.top_k || 4}:{' '}
          {best.precision_at_k.toFixed(3)}, MRR: {best.mrr.toFixed(3)}, Source hit: {(best.source_hit_rate * 100).toFixed(1)}%,
          Abstention: {(best.abstention_rate * 100).toFixed(1)}%
        </div>
      )}

      <h3>Retrieval configuration comparison</h3>
      <div className="table-wrap">
        <table>
          <thead>
            <tr><th>Configuration</th><th>Precision@K</th><th>Source Recall@K</th><th>MRR</th><th>Source Hit</th><th>Section Hit</th><th>Abstention</th></tr>
          </thead>
          <tbody>
            {(data.retrieval?.configs || []).map((c) => (
              <tr key={c.label} className={best && c.label === best.label ? 'best-row' : ''}>
                <td>{c.label}</td>
                <td>{c.precision_at_k.toFixed(3)}</td>
                <td>{c.source_recall_at_k.toFixed(3)}</td>
                <td>{c.mrr.toFixed(3)}</td>
                <td>{(c.source_hit_rate * 100).toFixed(1)}%</td>
                <td>{(c.section_hit_rate * 100).toFixed(1)}%</td>
                <td>{(c.abstention_rate * 100).toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {ans.rows && (
        <>
          <h3>Answer-level results</h3>
          <div className="table-wrap">
            <table>
              <thead><tr><th>ID</th><th>Question</th><th>Correct</th><th>Citations</th><th>Grounded</th></tr></thead>
              <tbody>
                {ans.rows.map((r) => (
                  <tr key={r.id}>
                    <td>{r.id}</td>
                    <td>{r.question}</td>
                    <td>{r.correct ? '✅' : '❌'}</td>
                    <td>{r.citation_accurate ? '✅' : '❌'}</td>
                    <td>{r.grounded ? 'Yes' : 'No'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}

function Metric({ label, value, inverse }) {
  const pct = value === undefined ? 0 : value * 100;
  return (
    <div className={`metric-card ${inverse ? 'inverse' : ''}`}>
      <div className="metric-value">{pct.toFixed(1)}%</div>
      <div className="metric-label">{label}</div>
    </div>
  );
}

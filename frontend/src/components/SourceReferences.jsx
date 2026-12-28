import React, { useState } from 'react';

export default function SourceReferences({ sources }) {
  const [expanded, setExpanded] = useState({});
  if (!sources || sources.length === 0) return null;

  return (
    <div className="sources-block">
      <div className="sources-heading">
        <span className="sources-icon" aria-hidden="true">▤</span>
        <span>Sources ({sources.length})</span>
        <span className="sources-note">Constructed from retrieved document metadata</span>
      </div>
      <div className="source-list">
        {sources.map((s, idx) => {
          const key = `${s.document}-${s.page}-${idx}`;
          const open = !!expanded[key];
          return (
            <div className="source-card" key={key}>
              <button className="source-toggle" onClick={() => setExpanded((p) => ({ ...p, [key]: !p[key] }))} aria-expanded={open}>
                <span className="source-doc">{s.document}</span>
                <span className="source-meta">p. {s.page} · {s.section}</span>
                <span className="source-score" title="Semantic similarity">{(s.score * 100).toFixed(0)}% match</span>
                <span className="chevron">{open ? '▾' : '▸'}</span>
              </button>
              <div className="source-tags">
                <span className="tag">{s.category_label || s.category}</span>
                {s.clause && <span className="tag clause">{s.clause}</span>}
                {s.effective_date && <span className="tag">Effective {s.effective_date}</span>}
              </div>
              {open && <div className="source-excerpt">{s.excerpt}{s.excerpt.length >= 320 ? '…' : ''}</div>}
            </div>
          );
        })}
      </div>
    </div>
  );
}

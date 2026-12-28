import React from 'react';

export default function Header({ activeTab, onTabChange, healthy, indexedChunks }) {
  return (
    <header className="app-header">
      <div className="brand">
        <div className="brand-mark" aria-hidden="true">F</div>
        <div>
          <div className="brand-name">FinBase <span>Support</span></div>
          <div className="brand-subtitle">AI-powered financial assistance · Grounded in official policy</div>
        </div>
      </div>
      <nav className="header-nav" aria-label="Main navigation">
        <button
          className={`nav-tab ${activeTab === 'chat' ? 'active' : ''}`}
          onClick={() => onTabChange('chat')}
        >Assistant</button>
        <button
          className={`nav-tab ${activeTab === 'evaluation' ? 'active' : ''}`}
          onClick={() => onTabChange('evaluation')}
        >Evaluation</button>
      </nav>
      <div className="status-pill" title="Knowledge base status">
        <span className={`status-dot ${healthy ? 'online' : 'offline'}`} />
        <span>{healthy ? `Online · ${indexedChunks || '—'} indexed chunks` : 'Connecting…'}</span>
      </div>
    </header>
  );
}

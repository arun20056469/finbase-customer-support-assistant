import React from 'react';

export default function LoadingIndicator() {
  return (
    <div className="message-row assistant loading-row" aria-live="polite">
      <div className="avatar" aria-hidden="true">F</div>
      <div className="message-body">
        <div className="typing">
          <span /> <span /> <span />
          <em>Searching FinBase knowledge base…</em>
        </div>
      </div>
    </div>
  );
}

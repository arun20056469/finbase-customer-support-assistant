import React from 'react';
import SourceReferences from './SourceReferences.jsx';

export default function ChatMessage({ message }) {
  const isUser = message.role === 'user';
  return (
    <div className={`message-row ${isUser ? 'user' : 'assistant'}`}>
      <div className="avatar" aria-hidden="true">{isUser ? 'You' : 'F'}</div>
      <div className="message-body">
        <div className="message-meta">
          <strong>{isUser ? 'You' : 'FinBase Assistant'}</strong>
          {!isUser && message.grounded !== undefined && (
            <span className={`ground-badge ${message.grounded ? 'grounded' : 'abstained'}`}>
              {message.grounded ? '✓ Grounded in policy' : '⚠ No supporting policy found'}
            </span>
          )}
        </div>
        <div className={`message-text ${isUser ? 'user-text' : ''}`}>{message.content}</div>
        {!isUser && message.sources && <SourceReferences sources={message.sources} />}
        {!isUser && message.confidence !== undefined && message.sources?.length > 0 && (
          <div className="message-footnote">Retrieval confidence: {(message.confidence * 100).toFixed(0)}% · {message.latency_ms} ms</div>
        )}
      </div>
    </div>
  );
}

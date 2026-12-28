import React, { useEffect, useRef } from 'react';
import ChatMessage from './ChatMessage.jsx';
import LoadingIndicator from './LoadingIndicator.jsx';

export default function ChatWindow({ messages, loading, onNewChat }) {
  const endRef = useRef(null);
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages.length, loading]);

  return (
    <div className="chat-window">
      <div className="chat-toolbar">
        <div>
          <strong>FinBase Assistant</strong>
          <span className="toolbar-sub">Answers are sourced from six official FinBase policy PDFs</span>
        </div>
        <button className="reset-button" onClick={onNewChat} disabled={loading}>New conversation</button>
      </div>
      <div className="chat-scroll" role="log" aria-live="polite">
        {messages.length === 0 && (
          <div className="welcome-card">
            <div className="welcome-icon">◈</div>
            <h1>Hello! Ask me anything about FinBase's financial products and services.</h1>
            <p>I retrieve the exact policy clause before answering and show you the source document, section and page.</p>
            <div className="welcome-example">
              <small>Example customer question</small>
              <strong>What is the foreclosure charge for a personal loan?</strong>
            </div>
          </div>
        )}
        {messages.map((m, idx) => <ChatMessage key={idx} message={m} />)}
        {loading && <LoadingIndicator />}
        <div ref={endRef} />
      </div>
    </div>
  );
}

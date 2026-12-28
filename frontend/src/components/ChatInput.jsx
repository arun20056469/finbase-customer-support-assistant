import React, { useState } from 'react';

export default function ChatInput({ onSend, disabled }) {
  const [value, setValue] = useState('');
  const trimmed = value.trim();

  const submit = (e) => {
    e.preventDefault();
    if (!trimmed || disabled) return;
    onSend(trimmed);
    setValue('');
  };

  return (
    <form className="chat-input-bar" onSubmit={submit}>
      <input
        type="text"
        value={value}
        onChange={(e) => setValue(e.target.value)}
        placeholder="Ask your question about FinBase products and policies…"
        maxLength={1000}
        aria-label="Ask your question"
        disabled={disabled}
      />
      <button type="submit" disabled={disabled || !trimmed} className="send-button">
        {disabled ? '…' : 'Send →'}
      </button>
    </form>
  );
}

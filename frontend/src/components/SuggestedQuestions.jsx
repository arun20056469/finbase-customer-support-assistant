import React from 'react';

export const CATEGORIES = [
  { id: 'fixed_deposits_wealth', label: 'Fixed Deposits', hint: 'Interest rates & maturity', icon: '◈' },
  { id: 'payments_upi', label: 'Payments & UPI', hint: 'Limits & auto-reversal', icon: '⇄' },
  { id: 'credit_cards', label: 'Credit Cards', hint: 'Fees & cashback', icon: '▤' },
  { id: 'savings_banking', label: 'Savings Accounts', hint: 'Interest slabs & ATM', icon: '◉' },
  { id: 'personal_loans', label: 'Personal Loans', hint: 'EMI & foreclosure', icon: '◇' },
  { id: 'kyc_security', label: 'KYC & Security', hint: 'Verification & fraud', icon: '⬡' },
];

export const EXAMPLE_QUESTIONS = [
  'What is the minimum fixed deposit amount?',
  'What happens when a UPI payment fails after the amount is debited?',
  'What are the foreclosure charges for a personal loan?',
  'What documents are required for Video KYC?',
  'Does FinBase offer a 30-year home loan?',
];

export default function SuggestedQuestions({ onSelect, selectedCategory, onCategoryChange }) {
  return (
    <aside className="sidebar">
      <div className="sidebar-section">
        <h2 className="sidebar-title">How can we help you?</h2>
        <p className="sidebar-copy">Ask questions about FinBase financial products and services. Every answer is grounded in the policy documents.</p>
        <div className="category-grid">
          {CATEGORIES.map((c) => (
            <button
              key={c.id}
              className={`category-card ${selectedCategory === c.id ? 'selected' : ''}`}
              onClick={() => onCategoryChange(selectedCategory === c.id ? null : c.id)}
              title={`Filter retrieval to ${c.label}`}
            >
              <span className="category-icon" aria-hidden="true">{c.icon}</span>
              <span className="category-text">
                <strong>{c.label}</strong>
                <small>{c.hint}</small>
              </span>
            </button>
          ))}
        </div>
        {selectedCategory && (
          <button className="clear-filter" onClick={() => onCategoryChange(null)}>
            Clear category filter ×
          </button>
        )}
      </div>

      <div className="sidebar-section">
        <h3 className="sidebar-subtitle">Try asking</h3>
        <div className="example-list">
          {EXAMPLE_QUESTIONS.map((q) => (
            <button key={q} className="example-question" onClick={() => onSelect(q)}>
              <span className="example-arrow" aria-hidden="true">→</span> {q}
            </button>
          ))}
        </div>
      </div>

      <div className="sidebar-footer">
        <span className="badge">RAG</span> 6 official FinBase PDFs · Semantic + keyword retrieval · Citations on every answer
      </div>
    </aside>
  );
}

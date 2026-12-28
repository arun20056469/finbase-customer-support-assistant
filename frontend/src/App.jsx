import React, { useState } from 'react';
import Header from './components/Header.jsx';
import SuggestedQuestions from './components/SuggestedQuestions.jsx';
import ChatWindow from './components/ChatWindow.jsx';
import ChatInput from './components/ChatInput.jsx';
import ErrorMessage from './components/ErrorMessage.jsx';
import EvaluationDashboard from './components/EvaluationDashboard.jsx';
import { clearConversation, fetchHealth, sendQuestion } from './services/api.js';

export default function App() {
  const [activeTab, setActiveTab] = useState('chat');
  const [messages, setMessages] = useState([]);
  const [conversationId, setConversationId] = useState(null);
  const [selectedCategory, setSelectedCategory] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [health, setHealth] = useState({ healthy: false, chunks: 0 });

  React.useEffect(() => {
    fetchHealth()
      .then((d) => setHealth({ healthy: d.status === 'ok', chunks: d.indexed_chunks }))
      .catch(() => setHealth({ healthy: false, chunks: 0 }));
  }, []);

  const handleSend = async (question) => {
    setError('');
    setLoading(true);
    setMessages((prev) => [...prev, { role: 'user', content: question }]);
    try {
      const res = await sendQuestion(question, conversationId, selectedCategory);
      setConversationId(res.conversation_id);
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: res.answer,
          sources: res.sources || [],
          grounded: res.grounded,
          confidence: res.confidence,
          latency_ms: res.latency_ms,
        },
      ]);
    } catch (e) {
      setError(e.message || 'Something went wrong. Please try again.');
    } finally {
      setLoading(false);
    }
  };

  const handleNewChat = async () => {
    if (conversationId) {
      clearConversation(conversationId).catch(() => {});
    }
    setConversationId(null);
    setMessages([]);
    setError('');
  };

  return (
    <div className="app-shell">
      <Header
        activeTab={activeTab}
        onTabChange={setActiveTab}
        healthy={health.healthy}
        indexedChunks={health.chunks}
      />
      <ErrorMessage message={error} onDismiss={() => setError('')} />
      {activeTab === 'chat' ? (
        <main className="chat-layout">
          <SuggestedQuestions
            onSelect={(q) => !loading && handleSend(q)}
            selectedCategory={selectedCategory}
            onCategoryChange={setSelectedCategory}
          />
          <section className="chat-main">
            <ChatWindow messages={messages} loading={loading} onNewChat={handleNewChat} />
            <ChatInput onSend={handleSend} disabled={loading} />
            <div className="disclaimer">
              FinBase Assistant uses retrieval-augmented generation over official policy PDFs. Always verify time-sensitive figures against the cited source.
            </div>
          </section>
        </main>
      ) : (
        <EvaluationDashboard />
      )}
    </div>
  );
}

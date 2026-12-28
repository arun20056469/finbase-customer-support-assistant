const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '');

async function request(path, options = {}) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 60000);
  try {
    const response = await fetch(`${API_BASE}${path}`, {
      ...options,
      headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
      signal: controller.signal,
    });
    let data = null;
    try {
      data = await response.json();
    } catch {
      data = null;
    }
    if (!response.ok) {
      throw new Error(data?.detail || `Request failed (${response.status})`);
    }
    return data;
  } catch (error) {
    if (error.name === 'AbortError') {
      throw new Error('The request timed out. The backend may be waking up — please try again.');
    }
    throw error;
  } finally {
    clearTimeout(timeout);
  }
}

export const sendQuestion = (question, conversationId, category) =>
  request('/api/chat', {
    method: 'POST',
    body: JSON.stringify({ question, conversation_id: conversationId, category: category || undefined }),
  });

export const fetchHealth = () => request('/health');
export const fetchCategories = () => request('/api/categories');
export const clearConversation = (id) => request(`/api/conversations/${encodeURIComponent(id)}`, { method: 'DELETE' });

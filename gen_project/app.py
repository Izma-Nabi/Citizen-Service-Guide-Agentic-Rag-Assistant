"""
Citizen Service Guide - Standalone Web Chat Application
Part of Track 3: Citizen Service Guide (Option 1) - Part 3

Zero-dependency HTTP server delivering a modern, responsive web application
connecting citizens directly to the RAG Agent.
"""

import os
import json
import urllib.parse
from http.server import HTTPServer, BaseHTTPRequestHandler

from src.agentic_rag import AgenticCitizenServiceAgent

PORT = int(os.environ.get("PORT", 8080))
agent = AgenticCitizenServiceAgent()

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Pakistan Citizen Service Guide AI</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
  <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
  <style>
    :root {
      --primary: #047857;
      --primary-hover: #065f46;
      --primary-light: #d1fae5;
      --accent: #10b981;
      --bg: #f8fafc;
      --surface: #ffffff;
      --text: #0f172a;
      --text-muted: #64748b;
      --border: #e2e8f0;
      --shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1);
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Plus Jakarta Sans', sans-serif;
      background: var(--bg);
      color: var(--text);
      display: flex;
      flex-direction: column;
      height: 100vh;
    }
    header {
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 1rem 1.5rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
      box-shadow: 0 1px 2px 0 rgb(0 0 0 / 0.05);
    }
    .header-title { display: flex; align-items: center; gap: 0.75rem; }
    .header-title .logo-badge {
      background: var(--primary);
      color: white;
      font-weight: 700;
      font-size: 1.1rem;
      padding: 0.4rem 0.75rem;
      border-radius: 8px;
    }
    .header-title h1 { font-size: 1.25rem; font-weight: 700; color: var(--text); }
    .header-title p { font-size: 0.8rem; color: var(--text-muted); }
    .badge-status {
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      background: var(--primary-light);
      color: var(--primary-hover);
      font-size: 0.75rem;
      font-weight: 600;
      padding: 0.35rem 0.75rem;
      border-radius: 9999px;
    }
    .badge-dot { width: 8px; height: 8px; background: var(--accent); border-radius: 50%; }

    main {
      flex: 1;
      max-width: 900px;
      width: 100%;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      overflow: hidden;
      padding: 1rem;
    }
    #chat-container {
      flex: 1;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 1.25rem;
      padding: 1rem 0.5rem;
    }
    .message {
      display: flex;
      gap: 0.75rem;
      max-width: 85%;
      animation: fadeIn 0.25s ease;
    }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }
    .message.user { align-self: flex-end; flex-direction: row-reverse; }
    .message.bot { align-self: flex-start; }
    .avatar {
      width: 36px;
      height: 36px;
      border-radius: 50%;
      display: flex;
      align-items: center;
      justify-content: center;
      font-weight: 700;
      font-size: 0.85rem;
      flex-shrink: 0;
    }
    .message.user .avatar { background: #3b82f6; color: white; }
    .message.bot .avatar { background: var(--primary); color: white; }
    .bubble {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1rem 1.25rem;
      box-shadow: 0 1px 3px 0 rgb(0 0 0 / 0.05);
      line-height: 1.6;
      font-size: 0.92rem;
    }
    .message.user .bubble {
      background: var(--primary);
      color: white;
      border: none;
      border-bottom-right-radius: 2px;
    }
    .message.bot .bubble { border-bottom-left-radius: 2px; }
    .bubble h3 { font-size: 1rem; margin-top: 0.75rem; margin-bottom: 0.35rem; color: var(--primary-hover); }
    .bubble ul, .bubble ol { margin-left: 1.25rem; margin-top: 0.35rem; margin-bottom: 0.5rem; }
    .bubble p { margin-bottom: 0.5rem; }
    .bubble a { color: var(--primary); font-weight: 600; text-decoration: underline; }
    .sources-box {
      margin-top: 0.75rem;
      padding: 0.65rem 0.85rem;
      background: #f1f5f9;
      border-radius: 8px;
      border-left: 3px solid var(--accent);
      font-size: 0.8rem;
    }

    .quick-prompts {
      display: flex;
      gap: 0.5rem;
      overflow-x: auto;
      padding: 0.5rem 0;
      margin-bottom: 0.5rem;
    }
    .prompt-pill {
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text);
      font-size: 0.78rem;
      font-weight: 500;
      padding: 0.4rem 0.8rem;
      border-radius: 9999px;
      cursor: pointer;
      white-space: nowrap;
      transition: all 0.15s ease;
    }
    .prompt-pill:hover {
      background: var(--primary-light);
      border-color: var(--accent);
      color: var(--primary-hover);
    }

    #input-form {
      display: flex;
      gap: 0.6rem;
      background: var(--surface);
      padding: 0.75rem;
      border: 1px solid var(--border);
      border-radius: 12px;
      box-shadow: var(--shadow);
    }
    #query-input {
      flex: 1;
      border: none;
      outline: none;
      font-family: inherit;
      font-size: 0.95rem;
      padding: 0.25rem 0.5rem;
    }
    #category-select {
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.3rem 0.6rem;
      font-family: inherit;
      font-size: 0.8rem;
      color: var(--text-muted);
      background: white;
    }
    #send-btn {
      background: var(--primary);
      color: white;
      border: none;
      border-radius: 8px;
      padding: 0.6rem 1.25rem;
      font-weight: 600;
      font-family: inherit;
      cursor: pointer;
      transition: background 0.15s;
    }
    #send-btn:hover { background: var(--primary-hover); }
    #send-btn:disabled { background: #94a3b8; cursor: not-allowed; }
  </style>
</head>
<body>
  <header>
    <div class="header-title">
      <div class="logo-badge">🇵🇰 CSG</div>
      <div>
        <h1>Pakistan Citizen Service Guide AI</h1>
        <p>Track 3 (Option 1) • Verified 30-Service Open Knowledge Base</p>
      </div>
    </div>
    <div class="badge-status">
      <div class="badge-dot"></div>
      <span>LangGraph + CRAG Active</span>
    </div>
  </header>

  <main>
    <div id="chat-container">
      <div class="message bot">
        <div class="avatar">AI</div>
        <div class="bubble">
          <strong>Assalam-o-Alaikum! Welcome to the Citizen Service Guide Assistant.</strong><br>
          I provide authentic, step-by-step guidance, fees, eligibility criteria, and required documents for 30 official Pakistan public services.
          <br><br>
          <em>Ask a question below or click a quick topic to begin!</em>
        </div>
      </div>
    </div>

    <div class="quick-prompts">
      <button class="prompt-pill" onclick="sendPrompt('How can I renew my expired CNIC online?')">🪪 Renew CNIC Online</button>
      <button class="prompt-pill" onclick="sendPrompt('What is the fee and process for an urgent 10 year passport?')">🛂 Urgent Passport Fee</button>
      <button class="prompt-pill" onclick="sendPrompt('What is the 42 days waiting rule for learner driving license?')">🚗 Driving License Test</button>
      <button class="prompt-pill" onclick="sendPrompt('How to register NTN on FBR IRIS as a salaried individual?')">📝 NTN Registration</button>
      <button class="prompt-pill" onclick="sendPrompt('How to get a police character certificate for study abroad?')">🚓 Police Clearance</button>
      <button class="prompt-pill" onclick="sendPrompt('Who is eligible for BISP Kafalat cash stipend?')">💰 BISP Kafalat</button>
      <button class="prompt-pill" onclick="sendPrompt('How to apply for a new electricity meter on ENC?')">⚡ New Electricity Meter</button>
      <button class="prompt-pill" onclick="sendPrompt('What are the rules for biometric car transfer?')">🚙 Vehicle Biometrics</button>
    </div>

    <form id="input-form" onsubmit="handleSubmit(event)">
      <select id="category-select">
        <option value="">All Categories</option>
        <option value="Civil Identity & Registration">Civil Identity</option>
        <option value="Travel & Passports">Passports</option>
        <option value="Transport & Driving Licensing">Driving & Transport</option>
        <option value="Excise & Vehicle Administration">Excise & Vehicles</option>
        <option value="Taxation & Revenue">FBR Taxes</option>
        <option value="Local Governance & Civil Status">Local Government</option>
        <option value="Public Safety & Police Services">Police & Safety</option>
        <option value="Social Welfare & Healthcare">Social Welfare</option>
        <option value="Public Utilities & Consumer Grievances">Utilities</option>
        <option value="Overseas Employment & Immigration">Overseas Emigration</option>
      </select>
      <input type="text" id="query-input" placeholder="Type your citizen question here (e.g., fee for urgent passport, driving license)..." required autocomplete="off" />
      <button type="submit" id="send-btn">Send</button>
    </form>
  </main>

  <script>
    const chatContainer = document.getElementById('chat-container');
    const queryInput = document.getElementById('query-input');
    const categorySelect = document.getElementById('category-select');
    const sendBtn = document.getElementById('send-btn');

    function appendMessage(sender, htmlContent) {
      const msgDiv = document.createElement('div');
      msgDiv.className = `message ${sender}`;
      msgDiv.innerHTML = `
        <div class="avatar">${sender === 'user' ? 'Me' : 'AI'}</div>
        <div class="bubble">${htmlContent}</div>
      `;
      chatContainer.appendChild(msgDiv);
      chatContainer.scrollTop = chatContainer.scrollHeight;
      return msgDiv;
    }

    async function sendPrompt(text) {
      queryInput.value = text;
      handleSubmit(new Event('submit'));
    }

    async function handleSubmit(e) {
      e.preventDefault();
      const query = queryInput.value.trim();
      if (!query) return;

      appendMessage('user', query);
      queryInput.value = '';
      sendBtn.disabled = true;

      // Loading indicator
      const loadingDiv = appendMessage('bot', '<em>Routing through tools, Chroma retrieval and answer verification...</em>');

      try {
        const category = categorySelect.value;
        const resp = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query: query, category: category || null })
        });
        const data = await resp.json();

        let sourcesHtml = '';
        if (data.sources && data.sources.length > 0) {
          sourcesHtml = '<div class="sources-box"><strong>📚 Grounded Citations & Sources:</strong><ul>';
          const seen = new Set();
          for (const s of data.sources) {
            if (!seen.has(s.doc_id)) {
              seen.add(s.doc_id);
              sourcesHtml += `<li><strong>${s.doc_id}</strong>: ${s.doc_title} (<a href="${s.url}" target="_blank">Official Portal</a>)</li>`;
            }
          }
          sourcesHtml += '</ul></div>';
        }

        const formatted = marked.parse(data.answer) + sourcesHtml;
        loadingDiv.querySelector('.bubble').innerHTML = formatted;
      } catch (err) {
        loadingDiv.querySelector('.bubble').innerHTML = `<span style="color:red">Error communicating with service assistant: ${err.message}</span>`;
      } finally {
        sendBtn.disabled = false;
        queryInput.focus();
        chatContainer.scrollTop = chatContainer.scrollHeight;
      }
    }
  </script>
</body>
</html>
"""


class CitizenRequestHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_TEMPLATE.encode("utf-8"))
        elif self.path == "/api/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "healthy", "service": "CitizenServiceGuideAI"}).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/api/chat":
            content_length = int(self.headers.get("Content-Length", 0))
            post_data = self.rfile.read(content_length).decode("utf-8")
            try:
                body = json.loads(post_data)
                query = body.get("query", "")
                category = body.get("category")
                result = agent.answer(query, top_k=3, category_filter=category)

                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(json.dumps(result, ensure_ascii=False).encode("utf-8"))
            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        # Clean logging
        pass


def run_server(port: int = PORT):
    server = HTTPServer(("0.0.0.0", port), CitizenRequestHandler)
    print("=" * 70)
    print(f"🇵🇰 Pakistan Citizen Service Guide AI Server Running")
    print(f"👉 Local Access: http://localhost:{port}")
    print("=" * 70)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down web server.")
        server.server_close()


if __name__ == "__main__":
    run_server()

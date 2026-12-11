(function () {
  "use strict";

  const chatMessages = document.getElementById("chatMessages");
  const chatForm = document.getElementById("chatForm");
  const messageInput = document.getElementById("messageInput");
  const sendBtn = document.getElementById("sendBtn");
  const clearBtn = document.getElementById("clearBtn");
  const emergencyCheck = document.getElementById("emergencyCheck");
  const loadingRow = document.getElementById("loadingRow");
  const errorBanner = document.getElementById("errorBanner");
  const statusBadge = document.getElementById("statusBadge");
  const statusText = document.getElementById("statusText");
  const suggestionButtons = document.querySelectorAll(".suggestion-btn");

  const sessionUserId = "web_pilgrim_" + Math.random().toString(36).slice(2, 8);
  let msgCounter = 0;
  let isSubmitting = false;

  function setStatus(isOnline) {
    statusBadge.classList.toggle("online", isOnline);
    statusBadge.classList.toggle("offline", !isOnline);
    statusText.textContent = isOnline ? "Online" : "Offline";
  }

  async function checkBackendHealth() {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 4000);
    try {
      const res = await fetch("/health", { signal: controller.signal });
      setStatus(res.ok);
    } catch (_) {
      setStatus(false);
    } finally {
      clearTimeout(timer);
    }
  }

  function showError(msg) {
    errorBanner.textContent = msg;
    errorBanner.classList.remove("hidden");
  }

  function clearError() {
    errorBanner.textContent = "";
    errorBanner.classList.add("hidden");
  }

  function setLoading(active) {
    isSubmitting = active;
    sendBtn.disabled = active;
    messageInput.disabled = active;
    loadingRow.classList.toggle("hidden", !active);
  }

  function scrollToBottom() {
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  function appendUserBubble(text) {
    const row = document.createElement("div");
    row.className = "message-row user";

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;

    row.appendChild(bubble);
    chatMessages.appendChild(row);
    scrollToBottom();
  }

  function buildMetaStrip(data) {
    const strip = document.createElement("div");
    strip.className = "meta-strip";

    // Honest origin tag based on exact backend fields
    const originTag = document.createElement("span");
    if (data.cache_hit === true) {
      originTag.className = "meta-tag cache";
      originTag.textContent = "Source: FAQ Cache";
    } else if (data.used_external_llm === true) {
      originTag.className = "meta-tag llm";
      originTag.textContent = "Source: External LLM (Gemini) + RAG";
    } else if (data.fallback_used === true) {
      originTag.className = "meta-tag fallback";
      originTag.textContent = "Source: Local Fallback";
    } else {
      originTag.className = "meta-tag";
      originTag.textContent = "Source: Agent Tool";
    }
    strip.appendChild(originTag);

    if (data.intent) {
      const tag = document.createElement("span");
      tag.className = "meta-tag";
      tag.textContent = "Intent: " + data.intent;
      strip.appendChild(tag);
    }

    if (data.tool_used) {
      const tag = document.createElement("span");
      tag.className = "meta-tag";
      tag.textContent = "Tool: " + data.tool_used;
      strip.appendChild(tag);
    }

    if (typeof data.grounded === "boolean") {
      const tag = document.createElement("span");
      tag.className = "meta-tag";
      tag.textContent = data.grounded ? "Grounded: Yes" : "Grounded: No";
      strip.appendChild(tag);
    }

    if (Array.isArray(data.sources) && data.sources.length > 0) {
      const tag = document.createElement("span");
      tag.className = "meta-tag";
      tag.textContent = "KB: " + data.sources.join(", ");
      strip.appendChild(tag);
    }

    if (typeof data.actual_llm_requests === "number") {
      const tag = document.createElement("span");
      tag.className = "meta-tag";
      tag.textContent = "API Calls: " + data.actual_llm_requests;
      strip.appendChild(tag);
    }

    return strip;
  }

  function appendAgentBubble(data) {
    const row = document.createElement("div");
    row.className = "message-row agent";

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = data.answer || "No response received from backend.";
    row.appendChild(bubble);

    row.appendChild(buildMetaStrip(data));
    chatMessages.appendChild(row);
    scrollToBottom();
  }

  async function sendQuestion(rawText) {
    if (isSubmitting) {
      return;
    }
    const text = (rawText || "").trim();
    if (!text) {
      showError("Please enter a question before sending.");
      return;
    }

    clearError();
    appendUserBubble(text);
    messageInput.value = "";
    setLoading(true);

    msgCounter += 1;
    const payload = {
      message_id: "ui_" + Date.now() + "_" + msgCounter,
      user_id: sessionUserId,
      text: text,
      is_emergency: Boolean(emergencyCheck.checked),
      bypass_cache: false,
    };

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 20000);

    try {
      const res = await fetch("/webhook", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      let body = null;
      try {
        body = await res.json();
      } catch (_) {
        throw new Error("Backend returned an invalid JSON response (HTTP " + res.status + ").");
      }

      if (!res.ok) {
        const detail = body && body.detail ? String(body.detail) : "Request failed with HTTP " + res.status;
        throw new Error(detail);
      }

      setStatus(true);
      appendAgentBubble(body);
    } catch (err) {
      if (err && err.name === "AbortError") {
        showError("Request timed out waiting for the backend queue. Please try again.");
      } else {
        setStatus(false);
        showError("Unable to reach Shree Kshetra backend: " + (err && err.message ? err.message : "Network failure"));
      }
    } finally {
      clearTimeout(timer);
      setLoading(false);
      messageInput.focus();
    }
  }

  chatForm.addEventListener("submit", function (event) {
    event.preventDefault();
    sendQuestion(messageInput.value);
  });

  suggestionButtons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      const q = btn.getAttribute("data-question");
      if (q && !isSubmitting) {
        sendQuestion(q);
      }
    });
  });

  clearBtn.addEventListener("click", async function () {
    if (isSubmitting) {
      return;
    }
    chatMessages.innerHTML = "";
    clearError();
    try {
      await fetch("/api/clear", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user_id: sessionUserId }),
      });
    } catch (_) {
      // Safe to clear local view even if offline
    }
  });

  checkBackendHealth();
  setInterval(checkBackendHealth, 15000);
})();

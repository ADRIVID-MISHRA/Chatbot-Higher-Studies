const sendBtn = document.getElementById("sendBtn");
const userInput = document.getElementById("userInput");
const chatWindow = document.getElementById("chatWindow");

const API_URL = "http://127.0.0.1:5000/chat";

// Add chat message to window
function addMessage(message, sender = "user") {
  const bubble = document.createElement("div");
  bubble.classList.add("flex", sender === "user" ? "justify-end" : "justify-start");

  const msgDiv = document.createElement("div");
  msgDiv.classList.add(
    "max-w-[75%]",
    "px-4", "py-2", "rounded-xl", "text-sm"
  );

  if (sender === "user") {
    msgDiv.classList.add("bg-blue-600", "text-white", "rounded-br-none");
  } else {
    msgDiv.classList.add("bg-gray-200", "text-gray-800", "rounded-bl-none");
  }

  msgDiv.textContent = message;

  bubble.appendChild(msgDiv);
  chatWindow.appendChild(bubble);
  chatWindow.scrollTop = chatWindow.scrollHeight;
}

// Handle sending message
async function sendMessage() {
  const message = userInput.value.trim();
  if (!message) return;

  // Display user message
  addMessage(message, "user");
  userInput.value = "";

  // Add a temporary loading bubble
  const loadingBubble = document.createElement("div");
  loadingBubble.classList.add("flex", "justify-start");
  loadingBubble.innerHTML = `<div class="bg-gray-200 text-gray-600 px-4 py-2 rounded-xl text-sm animate-pulse">Typing...</div>`;
  chatWindow.appendChild(loadingBubble);
  chatWindow.scrollTop = chatWindow.scrollHeight;

  try {
    const response = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        user_input: message,
        session_id: "string",
      }),
    });

    const data = await response.json();
    loadingBubble.remove();

    if (data.reply) {
      addMessage(data.reply, "bot");
    } else {
      addMessage("⚠️ No response received from AI.", "bot");
    }
  } catch (error) {
    loadingBubble.remove();
    addMessage("❌ Error connecting to server.", "bot");
    console.error("Error:", error);
  }
}

// Event listeners
sendBtn.addEventListener("click", sendMessage);
userInput.addEventListener("keypress", (e) => {
  if (e.key === "Enter") sendMessage();
});

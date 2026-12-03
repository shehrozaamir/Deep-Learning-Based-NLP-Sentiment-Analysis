const reviewInput = document.getElementById("reviewInput");
const predictBtn = document.getElementById("predictBtn");
const clearBtn = document.getElementById("clearBtn");
const errorBox = document.getElementById("errorBox");
const resultBox = document.getElementById("resultBox");
const sentimentBadge = document.getElementById("sentimentBadge");
const confidenceText = document.getElementById("confidenceText");
const posBar = document.getElementById("posBar");
const negBar = document.getElementById("negBar");
const posPct = document.getElementById("posPct");
const negPct = document.getElementById("negPct");

const SAMPLES = {
  positive: "An absolute masterpiece! The performances were deeply moving, the cinematography was breathtaking, and the ending left me speechless.",
  negative: "A complete waste of time. The plot made no sense, the dialogue was cringe-worthy, and I wanted to walk out halfway through."
};

document.querySelectorAll(".sample-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    reviewInput.value = SAMPLES[btn.dataset.sample];
    errorBox.classList.add("hidden");
  });
});

clearBtn.addEventListener("click", () => {
  reviewInput.value = "";
  resultBox.classList.add("hidden");
  errorBox.classList.add("hidden");
});

predictBtn.addEventListener("click", async () => {
  const review = reviewInput.value.trim();
  errorBox.classList.add("hidden");

  if (!review) {
    errorBox.textContent = "Please enter a movie review first.";
    errorBox.classList.remove("hidden");
    return;
  }

  predictBtn.disabled = true;
  predictBtn.textContent = "Analyzing...";

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ review })
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Prediction failed.");
    }

    const pos = Math.round(data.probabilities.positive * 100);
    const neg = Math.round(data.probabilities.negative * 100);
    const conf = Math.round(data.confidence * 100);

    sentimentBadge.textContent = data.sentiment;
    sentimentBadge.className = `sentiment-badge ${data.sentiment}`;
    confidenceText.textContent = `Confidence: ${conf}%`;

    posBar.style.width = `${pos}%`;
    negBar.style.width = `${neg}%`;
    posPct.textContent = `${pos}%`;
    negPct.textContent = `${neg}%`;

    resultBox.classList.remove("hidden");
  } catch (err) {
    errorBox.textContent = err.message;
    errorBox.classList.remove("hidden");
  } finally {
    predictBtn.disabled = false;
    predictBtn.textContent = "Analyze Sentiment";
  }
});

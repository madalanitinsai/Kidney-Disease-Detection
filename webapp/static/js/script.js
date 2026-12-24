(() => {
  "use strict";

  const classes = ["Cyst", "Normal", "Stone", "Tumor"];
  const imageInput = document.getElementById("image-input");
  const browseButton = document.getElementById("browse-button");
  const dropZone = document.getElementById("drop-zone");
  const emptyUpload = document.getElementById("empty-upload");
  const preview = document.getElementById("image-preview");
  const scanOverlay = document.getElementById("scan-overlay");
  const imageMeta = document.getElementById("image-meta");
  const dropHint = document.getElementById("drop-hint");
  const uploadStatus = document.getElementById("upload-status");
  const predictButton = document.getElementById("predict-button");
  const resetButton = document.getElementById("reset-button");
  const buttonLabel = predictButton.querySelector(".button-label");
  const spinner = predictButton.querySelector(".spinner");
  const resultContent = document.getElementById("result-content");
  const resultEmpty = document.getElementById("result-empty");
  const predictedClass = document.getElementById("predicted-class");
  const confidence = document.getElementById("confidence");
  const confidenceBar = document.getElementById("confidence-bar");
  const probabilityList = document.getElementById("probability-list");
  let selectedFile = null;
  let previewUrl = null;
  let isPredicting = false;

  const setStatus = (message, kind = "") => {
    uploadStatus.textContent = message;
    uploadStatus.classList.toggle("is-error", kind === "error");
    uploadStatus.classList.toggle("is-success", kind === "success");
  };

  const clearResults = () => {
    resultContent.hidden = true;
    resultEmpty.hidden = false;
    predictedClass.textContent = "—";
    confidence.textContent = "—";
    confidenceBar.style.width = "0%";
    document.querySelectorAll(".class-card").forEach((card) => {
      card.querySelector("strong").textContent = "—";
      card.querySelector(".mini-track i").style.width = "0%";
      card.classList.remove("is-predicted");
      card.hidden = true;
    });
    probabilityList.replaceChildren();
    const empty = document.createElement("p");
    empty.className = "probability-empty";
    empty.textContent = "Class probabilities will appear after analysis.";
    probabilityList.append(empty);
  };

  const clearPreviewUrl = () => {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      previewUrl = null;
    }
  };

  const reset = () => {
    if (isPredicting) return;
    selectedFile = null;
    imageInput.value = "";
    clearPreviewUrl();
    preview.removeAttribute("src");
    preview.hidden = true;
    emptyUpload.hidden = false;
    scanOverlay.hidden = true;
    imageMeta.hidden = true;
    predictButton.disabled = true;
    setStatus("No scan selected");
    clearResults();
  };

  const selectFile = (file) => {
    if (isPredicting) return;
    if (!file) return;
    const allowed = ["image/jpeg", "image/png"];
    if (!allowed.includes(file.type) || !/\.(jpe?g|png)$/i.test(file.name)) {
      reset();
      setStatus("Choose a JPG, JPEG, or PNG image.", "error");
      return;
    }
    if (file.size === 0) {
      reset();
      setStatus("The selected file is empty.", "error");
      return;
    }
    if (file.size > 16 * 1024 * 1024) {
      reset();
      setStatus("The image must be smaller than 16 MB.", "error");
      return;
    }
    selectedFile = file;
    clearPreviewUrl();
    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    preview.hidden = false;
    emptyUpload.hidden = true;
    scanOverlay.hidden = false;
    imageMeta.textContent = `ORIGINAL CT SLICE · ${file.name}`;
    imageMeta.hidden = false;
    predictButton.disabled = false;
    setStatus("Scan ready for analysis", "success");
    clearResults();
  };

  const showResults = (data) => {
    if (!classes.every((name) => Number.isFinite(data.probabilities?.[name]))) {
      throw new Error("The server returned incomplete class probabilities.");
    }
    if (!classes.includes(data.predicted_class) || !Number.isFinite(data.confidence)) {
      throw new Error("The server returned an invalid prediction.");
    }

    resultEmpty.hidden = true;
    resultContent.hidden = false;
    predictedClass.textContent = data.predicted_class;
    confidence.textContent = `${(data.confidence * 100).toFixed(1)}%`;
    confidenceBar.style.width = `${Math.max(0, Math.min(100, data.confidence * 100))}%`;

    const predictedCard = data.predicted_class;
    document.querySelectorAll(".class-card").forEach((card) => {
      const score = data.probabilities[card.dataset.class];
      card.querySelector("strong").textContent = `${(score * 100).toFixed(1)}%`;
      card.querySelector(".mini-track i").style.width = `${Math.max(0, Math.min(100, score * 100))}%`;
      card.classList.toggle("is-predicted", card.dataset.class === predictedCard);
      card.hidden = card.dataset.class === predictedCard;
    });

    probabilityList.replaceChildren();
    [...classes]
      .sort((a, b) => data.probabilities[b] - data.probabilities[a])
      .forEach((name) => {
        const score = data.probabilities[name];
        const row = document.createElement("div");
        row.className = `probability-row${name === predictedCard ? " is-predicted" : ""}`;
        const label = document.createElement("span");
        label.className = "probability-name";
        label.textContent = name;
        const track = document.createElement("span");
        track.className = "probability-track";
        const fill = document.createElement("i");
        fill.style.width = `${Math.max(0, Math.min(100, score * 100))}%`;
        track.append(fill);
        const value = document.createElement("strong");
        value.className = "probability-value";
        value.textContent = `${(score * 100).toFixed(1)}%`;
        row.append(label, track, value);
        probabilityList.append(row);
      });
  };

  const analyze = async () => {
    if (!selectedFile || isPredicting) return;
    isPredicting = true;
    predictButton.disabled = true;
    buttonLabel.textContent = "Analyzing";
    spinner.hidden = false;
    setStatus("Running the trained model…");
    try {
      const formData = new FormData();
      formData.append("image", selectedFile);
      const response = await fetch("/api/predict", { method: "POST", body: formData });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "The scan could not be analyzed.");
      showResults(data);
      setStatus("Analysis complete", "success");
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "The scan could not be analyzed.", "error");
    } finally {
      isPredicting = false;
      predictButton.disabled = !selectedFile;
      buttonLabel.textContent = "Analyze scan";
      spinner.hidden = true;
    }
  };

  browseButton.addEventListener("click", () => imageInput.click());
  imageInput.addEventListener("change", () => selectFile(imageInput.files?.[0]));
  predictButton.addEventListener("click", analyze);
  resetButton.addEventListener("click", reset);

  ["dragenter", "dragover"].forEach((eventName) => {
    dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      if (!isPredicting) dropZone.classList.add("is-dragging");
    });
  });
  ["dragleave", "drop"].forEach((eventName) => {
    dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropZone.classList.remove("is-dragging");
    });
  });
  dropZone.addEventListener("drop", (event) => selectFile(event.dataTransfer?.files?.[0]));

  document.querySelectorAll(".nav-button").forEach((button) => {
    button.addEventListener("click", () => {
      document.querySelectorAll(".nav-button").forEach((item) => item.classList.remove("is-active"));
      button.classList.add("is-active");
      const target = document.getElementById(button.dataset.target);
      target?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });

  window.addEventListener("beforeunload", clearPreviewUrl);
})();

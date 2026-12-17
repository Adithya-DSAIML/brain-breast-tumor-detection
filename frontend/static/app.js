
const fileInput = document.getElementById("fileInput");
const removeButton = document.getElementById("removeButton");
const dropzone = document.getElementById("dropzone");

const analyzeButton = document.getElementById("analyzeButton");
const analyzeButtonText = document.getElementById("analyzeButtonText");

const uploadPlaceholder = document.getElementById("uploadPlaceholder");
const previewContainer = document.getElementById("previewContainer");
const previewImage = document.getElementById("previewImage");

const fileDetails = document.getElementById("fileDetails");
const fileName = document.getElementById("fileName");
const fileMetadata = document.getElementById("fileMetadata");
const uploadError = document.getElementById("uploadError");

const emptyResult = document.getElementById("emptyResult");
const loadingResult = document.getElementById("loadingResult");
const errorMessage = document.getElementById("errorMessage");
const predictionResult = document.getElementById("predictionResult");

const predictedClass = document.getElementById("predictedClass");
const confidenceValue = document.getElementById("confidenceValue");
const confidenceCircle = document.getElementById("confidenceCircle");
const confidenceBar = document.getElementById("confidenceBar");
const classScores = document.getElementById("classScores");

const visualizationSection = document.getElementById("visualizationSection");

const viewerOriginal = document.getElementById("viewerOriginal");
const viewerOverlay = document.getElementById("viewerOverlay");
const viewerHeatmap = document.getElementById("viewerHeatmap");

const viewerFileName = document.getElementById("viewerFileName");
const viewerDimensions = document.getElementById("viewerDimensions");

const currentViewTitle = document.getElementById("currentViewTitle");
const currentViewDescription = document.getElementById("currentViewDescription");
const viewerGuidance = document.getElementById("viewerGuidance");

const viewTabs = document.querySelectorAll(".view-tab");

const opacityControl = document.getElementById("opacityControl");
const opacitySlider = document.getElementById("opacitySlider");
const opacityValue = document.getElementById("opacityValue");

const heatmapLegend = document.getElementById("heatmapLegend");
const downloadButton = document.getElementById("downloadButton");
const zoomButton = document.getElementById("zoomButton");

const imageDialog = document.getElementById("imageDialog");
const dialogTitle = document.getElementById("dialogTitle");
const closeImageDialog = document.getElementById("closeImageDialog");

const zoomOriginal = document.getElementById("zoomOriginal");
const zoomOverlay = document.getElementById("zoomOverlay");
const zoomHeatmap = document.getElementById("zoomHeatmap");

const newAnalysisButton = document.getElementById("newAnalysisButton");

const backendStatus = document.getElementById("backendStatus");
const statusText = document.getElementById("statusText");

const stepUpload = document.getElementById("stepUpload");
const stepAnalyze = document.getElementById("stepAnalyze");
const stepExplore = document.getElementById("stepExplore");


const MAX_FILE_SIZE = 15 * 1024 * 1024;

const ALLOWED_TYPES = [
    "image/jpeg",
    "image/png"
];

const ALLOWED_EXTENSIONS = [
    ".jpg",
    ".jpeg",
    ".png"
];


let selectedFile = null;
let previewUrl = null;
let currentResult = null;
let currentView = "original";
let isAnalyzing = false;
let imageDimensions = null;


/* --------------------------------------------------
   UTILITIES
-------------------------------------------------- */

function formatFileSize(bytes) {

    if (bytes < 1024) {
        return `${bytes} bytes`;
    }

    if (bytes < 1024 * 1024) {
        return `${(bytes / 1024).toFixed(1)} KB`;
    }

    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;

}


function getFileExtension(filename) {

    return filename
        .slice(filename.lastIndexOf("."))
        .toLowerCase();

}


function setUploadError(message) {

    uploadError.textContent = message;
    uploadError.classList.remove("hidden");

}


function clearUploadError() {

    uploadError.textContent = "";
    uploadError.classList.add("hidden");

}


/* --------------------------------------------------
   WORKFLOW
-------------------------------------------------- */

function updateWorkflow(stage) {

    stepUpload.classList.toggle("active", stage >= 1);
    stepAnalyze.classList.toggle("active", stage >= 2);
    stepExplore.classList.toggle("active", stage >= 3);

}


/* --------------------------------------------------
   BACKEND HEALTH
-------------------------------------------------- */

async function checkBackendHealth() {

    try {

        const response = await fetch("/health");

        if (!response.ok) {
            throw new Error("Backend unavailable");
        }

        const data = await response.json();

        if (data.status === "ok" && data.model_loaded) {

            backendStatus.classList.add("ready");
            backendStatus.classList.remove("offline");

            statusText.textContent = "Model ready";

        } else {

            throw new Error("Model not loaded");

        }

    } catch (error) {

        backendStatus.classList.remove("ready");
        backendStatus.classList.add("offline");

        statusText.textContent = "Service unavailable";

    }

}


/* --------------------------------------------------
   RESULT STATES
-------------------------------------------------- */

function clearResults() {

    emptyResult.classList.remove("hidden");

    loadingResult.classList.add("hidden");
    errorMessage.classList.add("hidden");
    predictionResult.classList.add("hidden");

    visualizationSection.classList.add("hidden");

    currentResult = null;

    downloadButton.disabled = true;
    zoomButton.classList.add("hidden");

    updateWorkflow(1);

}


function showLoading() {

    emptyResult.classList.add("hidden");
    errorMessage.classList.add("hidden");
    predictionResult.classList.add("hidden");
    visualizationSection.classList.add("hidden");

    loadingResult.classList.remove("hidden");

    updateWorkflow(2);

}


function setAnalysisError(message) {

    emptyResult.classList.add("hidden");
    loadingResult.classList.add("hidden");
    predictionResult.classList.add("hidden");
    visualizationSection.classList.add("hidden");

    errorMessage.textContent = message;
    errorMessage.classList.remove("hidden");

    updateWorkflow(1);

}


/* --------------------------------------------------
   FILE SELECTION AND VALIDATION
-------------------------------------------------- */

async function selectFile(file) {

    if (!file || isAnalyzing) {
        return;
    }

    clearUploadError();

    const extension = getFileExtension(file.name);

    const validExtension = ALLOWED_EXTENSIONS.includes(extension);

    const validMimeType = ALLOWED_TYPES.includes(file.type);

    const validType = validMimeType || (
        file.type === "" && validExtension
    );

    if (!validType || !validExtension) {

        setUploadError(
            "Please select a valid JPG, JPEG or PNG image."
        );

        return;
    }

    if (file.size === 0) {

        setUploadError("The selected file is empty.");

        return;
    }

    if (file.size > MAX_FILE_SIZE) {

        setUploadError(
            "Image size exceeds 15 MB. Please choose a smaller image."
        );

        return;
    }

    const newPreviewUrl = URL.createObjectURL(file);

    const testImage = new Image();

    testImage.src = newPreviewUrl;

    try {

        await testImage.decode();

    } catch (error) {

        URL.revokeObjectURL(newPreviewUrl);

        setUploadError(
            "This image could not be opened. Please choose another file."
        );

        return;

    }

    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
    }

    previewUrl = newPreviewUrl;
    selectedFile = file;

    imageDimensions = {
        width: testImage.naturalWidth,
        height: testImage.naturalHeight
    };

    previewImage.src = previewUrl;

    fileName.textContent = file.name;

    fileMetadata.textContent =
        `${imageDimensions.width} × ${imageDimensions.height} · ${formatFileSize(file.size)}`;

    viewerFileName.textContent = file.name;

    viewerDimensions.textContent =
        `${imageDimensions.width} × ${imageDimensions.height}`;

    uploadPlaceholder.classList.add("hidden");

    previewContainer.classList.remove("hidden");

    fileDetails.classList.remove("hidden");

    analyzeButton.disabled = false;

    clearResults();

}


/* --------------------------------------------------
   RESET
-------------------------------------------------- */

function removeFile() {

    if (isAnalyzing) {
        return;
    }

    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
    }

    selectedFile = null;
    previewUrl = null;
    imageDimensions = null;

    fileInput.value = "";

    previewImage.src = "";

    viewerOriginal.src = "";
    viewerOverlay.src = "";
    viewerHeatmap.src = "";

    zoomOriginal.src = "";
    zoomOverlay.src = "";
    zoomHeatmap.src = "";

    fileDetails.classList.add("hidden");
    previewContainer.classList.add("hidden");

    uploadPlaceholder.classList.remove("hidden");

    analyzeButton.disabled = true;

    clearUploadError();
    clearResults();

}


function resetApplication() {

    if (isAnalyzing) {
        return;
    }

    removeFile();

    document.querySelector(".upload-panel").scrollIntoView({
        behavior: "smooth",
        block: "center"
    });

}


/* --------------------------------------------------
   CLASS SCORE DISTRIBUTION
-------------------------------------------------- */

function renderClassScores(scores) {

    classScores.replaceChildren();

    Object.entries(scores).forEach(([name, score]) => {

        const percentage = Math.max(
            0,
            Math.min(100, Number(score) * 100)
        );

        const item = document.createElement("div");
        item.className = "score-item";

        const label = document.createElement("div");
        label.className = "score-label";

        const nameElement = document.createElement("span");
        nameElement.textContent = name;

        const valueElement = document.createElement("span");
        valueElement.className = "score-value";
        valueElement.textContent = `${percentage.toFixed(2)}%`;

        label.append(nameElement, valueElement);

        const track = document.createElement("div");
        track.className = "score-track";

        const bar = document.createElement("div");
        bar.style.width = `${percentage}%`;

        track.appendChild(bar);

        item.append(label, track);

        classScores.appendChild(item);

    });

}


/* --------------------------------------------------
   PREDICTION DISPLAY
-------------------------------------------------- */

function displayResults(data) {

    predictedClass.textContent = data.predicted_class;

    const confidence = Math.max(
        0,
        Math.min(100, Number(data.confidence) * 100)
    );

    confidenceValue.textContent = `${confidence.toFixed(2)}%`;

    confidenceBar.style.width = `${confidence}%`;

    confidenceCircle.style.background =
        `conic-gradient(#4E9A79 ${confidence}%, #E3EFE4 ${confidence}% 100%)`;

    renderClassScores(data.class_probabilities);

    loadingResult.classList.add("hidden");
    emptyResult.classList.add("hidden");
    errorMessage.classList.add("hidden");

    predictionResult.classList.remove("hidden");
    visualizationSection.classList.remove("hidden");

    updateWorkflow(3);

    setViewerMode("overlay");

    visualizationSection.scrollIntoView({
        behavior: "smooth",
        block: "nearest"
    });

}


/* --------------------------------------------------
   VIEWER MODES
-------------------------------------------------- */

function setViewerMode(mode) {

    if (!currentResult || !previewUrl) {
        return;
    }

    currentView = mode;

    viewTabs.forEach((tab) => {

        const active = tab.dataset.view === mode;

        tab.classList.toggle("active", active);

        tab.setAttribute(
            "aria-pressed",
            String(active)
        );

    });

    viewerOriginal.classList.add("hidden");
    viewerOverlay.classList.add("hidden");
    viewerHeatmap.classList.add("hidden");

    opacityControl.classList.add("hidden");
    heatmapLegend.classList.add("hidden");


    if (mode === "original") {

        viewerOriginal.classList.remove("hidden");

        currentViewTitle.textContent = "Original scan";

        currentViewDescription.textContent =
            "The image provided to the classification model.";

        viewerGuidance.textContent =
            "The original scan is shown without a heatmap. Use it as the reference for the other views.";

    }


    if (mode === "overlay") {

        viewerOriginal.classList.remove("hidden");
        viewerOverlay.classList.remove("hidden");

        opacityControl.classList.remove("hidden");

        viewerOverlay.style.opacity =
            Number(opacitySlider.value) / 100;

        currentViewTitle.textContent = "Grad-CAM overlay";

        currentViewDescription.textContent =
            "The heatmap blended with the original scan.";

        viewerGuidance.textContent =
            "Warmer colours indicate regions with greater relative influence on the selected class score. This is not a tumor boundary.";

    }


    if (mode === "heatmap") {

        viewerHeatmap.classList.remove("hidden");

        heatmapLegend.classList.remove("hidden");

        currentViewTitle.textContent = "Grad-CAM heatmap";

        currentViewDescription.textContent =
            "The standalone colour-coded activation map.";

        viewerGuidance.textContent =
            "This displays relative model activation without the underlying anatomy. It is an explanation, not a segmentation.";

    }


    zoomButton.classList.remove("hidden");

    downloadButton.disabled = false;

}


/* --------------------------------------------------
   RESPONSE VALIDATION
-------------------------------------------------- */

function validatePredictionResponse(data) {

    const requiredFields = [
        "predicted_class",
        "confidence",
        "class_probabilities",
        "gradcam_overlay",
        "gradcam_heatmap"
    ];

    const missingFields = requiredFields.filter(
        field => data[field] === undefined || data[field] === null
    );

    if (missingFields.length > 0) {

        throw new Error(
            `API response is missing: ${missingFields.join(", ")}.`
        );

    }

    if (
        typeof data.predicted_class !== "string" ||
        typeof data.gradcam_overlay !== "string" ||
        typeof data.gradcam_heatmap !== "string" ||
        typeof data.class_probabilities !== "object"
    ) {

        throw new Error("The API returned an unexpected response format.");

    }

    if (
        !data.gradcam_overlay.startsWith("data:image/png;base64,") ||
        !data.gradcam_heatmap.startsWith("data:image/png;base64,")
    ) {

        throw new Error("The API returned invalid visualization images.");

    }

}


/* --------------------------------------------------
   API REQUEST
-------------------------------------------------- */

async function analyzeImage() {

    if (!selectedFile || isAnalyzing) {
        return;
    }

    isAnalyzing = true;

    showLoading();

    analyzeButton.disabled = true;
    analyzeButtonText.textContent = "Analyzing...";

    const formData = new FormData();

    formData.append("file", selectedFile);

    try {

        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json().catch(() => null);

        if (!response.ok) {

            throw new Error(
                data?.detail || "The server could not process the image."
            );

        }

        if (!data) {
            throw new Error("The server returned an invalid response.");
        }

        validatePredictionResponse(data);

        currentResult = data;

        viewerOriginal.src = previewUrl;
        viewerOverlay.src = data.gradcam_overlay;
        viewerHeatmap.src = data.gradcam_heatmap;

        zoomOriginal.src = previewUrl;
        zoomOverlay.src = data.gradcam_overlay;
        zoomHeatmap.src = data.gradcam_heatmap;

        await Promise.all([
            viewerOriginal.decode(),
            viewerOverlay.decode(),
            viewerHeatmap.decode()
        ]);

        opacitySlider.value = 100;
        opacityValue.textContent = "100%";

        displayResults(data);

    } catch (error) {

        currentResult = null;

        setAnalysisError(error.message);

    } finally {

        isAnalyzing = false;

        analyzeButton.disabled = !selectedFile;

        analyzeButtonText.textContent = "Analyze image";

    }

}


/* --------------------------------------------------
   OVERLAY INTENSITY
-------------------------------------------------- */

opacitySlider.addEventListener("input", () => {

    const opacity = Number(opacitySlider.value);

    viewerOverlay.style.opacity = opacity / 100;

    zoomOverlay.style.opacity = opacity / 100;

    opacityValue.textContent = `${opacity}%`;

});


/* --------------------------------------------------
   IMAGE ZOOM
-------------------------------------------------- */

function openImageDialog() {

    if (!currentResult) {
        return;
    }

    const titles = {
        original: "Original scan",
        overlay: "Grad-CAM overlay",
        heatmap: "Grad-CAM heatmap"
    };

    dialogTitle.textContent = titles[currentView];

    zoomOriginal.classList.add("hidden");
    zoomOverlay.classList.add("hidden");
    zoomHeatmap.classList.add("hidden");


    if (currentView === "original") {

        zoomOriginal.classList.remove("hidden");

    }


    if (currentView === "overlay") {

        zoomOriginal.classList.remove("hidden");
        zoomOverlay.classList.remove("hidden");

        zoomOverlay.style.opacity =
            Number(opacitySlider.value) / 100;

    }


    if (currentView === "heatmap") {

        zoomHeatmap.classList.remove("hidden");

    }

    imageDialog.showModal();

}


/* --------------------------------------------------
   DOWNLOAD CURRENT VIEW
-------------------------------------------------- */

function downloadCurrentView() {

    if (!currentResult || !selectedFile) {
        return;
    }

    let imageUrl;
    let filename;

    if (currentView === "original") {

        imageUrl = previewUrl;

        filename =
            "original_scan" + getFileExtension(selectedFile.name);

    } else if (currentView === "overlay") {

        imageUrl = currentResult.gradcam_overlay;

        filename = "gradcam_overlay.png";

    } else {

        imageUrl = currentResult.gradcam_heatmap;

        filename = "gradcam_heatmap.png";

    }

    const link = document.createElement("a");

    link.href = imageUrl;
    link.download = filename;

    document.body.appendChild(link);

    link.click();

    link.remove();

}


/* --------------------------------------------------
   EVENT LISTENERS
-------------------------------------------------- */

// File input is opened by its associated Browse files label.

fileInput.addEventListener("change", (event) => {

    selectFile(event.target.files[0]);

    fileInput.value = "";

});


// Clicking the dropzone outside its label opens the picker.

dropzone.addEventListener("click", (event) => {

    if (
        event.target.closest("label") ||
        event.target.closest("button") ||
        selectedFile ||
        isAnalyzing
    ) {
        return;
    }

    fileInput.click();

});


// Drag and drop

dropzone.addEventListener("dragover", (event) => {

    event.preventDefault();

    dropzone.classList.add("dragging");

});


dropzone.addEventListener("dragleave", (event) => {

    if (!dropzone.contains(event.relatedTarget)) {

        dropzone.classList.remove("dragging");

    }

});


dropzone.addEventListener("drop", (event) => {

    event.preventDefault();

    dropzone.classList.remove("dragging");

    selectFile(event.dataTransfer.files[0]);

});


// Remove image

removeButton.addEventListener("click", removeFile);


// Analyze

analyzeButton.addEventListener("click", analyzeImage);


// Start a new analysis

newAnalysisButton.addEventListener("click", resetApplication);


// Visualization tabs

viewTabs.forEach((tab) => {

    tab.addEventListener("click", () => {

        setViewerMode(tab.dataset.view);

    });

});


// Download

downloadButton.addEventListener("click", downloadCurrentView);


// Zoom

zoomButton.addEventListener("click", openImageDialog);


// Close dialog

closeImageDialog.addEventListener("click", () => {

    imageDialog.close();

});


imageDialog.addEventListener("click", (event) => {

    if (event.target === imageDialog) {

        imageDialog.close();

    }

});


// Backend health on page load

checkBackendHealth();


// Release preview URL when leaving page

window.addEventListener("beforeunload", () => {

    if (previewUrl) {

        URL.revokeObjectURL(previewUrl);

    }

});

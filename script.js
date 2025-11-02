// --- Dynamically Import Modules ---
// This is the same as the 'import' in React, but for plain JS from a CDN
const tf = await import('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs/+esm');
const mobilenet = await import('https://cdn.jsdelivr.net/npm/@tensorflow-models/mobilenet/+esm');

// --- Database of images ---
const DB_IMAGES = [
    'https://placehold.co/300x300/E74C3C/FFFFFF?text=Red+Object',
    'https://placehold.co/300x300/3498DB/FFFFFF?text=Blue+Sky',
    'https://placehold.co/300x300/2ECC71/FFFFFF?text=Green+Grass',
    'https://placehold.co/300x300/F1C40F/000000?text=Yellow+Sun',
    'https://placehold.co/300x300/9B59B6/FFFFFF?text=Purple+Flower',
    'https://placehold.co/300x300/E67E22/FFFFFF?text=Orange+Fruit',
    'https://placehold.co/300x300/111111/FFFFFF?text=Dark+Night',
    'https://placehold.co/300x300/ECF0F1/000000?text=White+Snow',
    'https://placehold.co/300x300/1ABC9C/FFFFFF?text=Turquoise+Water',
    'https://placehold.co/300x300/F39C12/FFFFFF?text=Amber+Stone',
    'https://placehold.co/300x300/C0392B/FFFFFF?text=Deep+Red',
    'https://placehold.co/300x300/2980B9/FFFFFF?text=Deep+Blue',
];

// --- State Variables ---
let model = null;
let dbFeatures = [];
let queryFeature = null;
let isLoading = true;

// --- DOM Elements ---
const statusText = document.getElementById('status-text');
const statusLoader = document.getElementById('status-icon-loader');
const statusReady = document.getElementById('status-icon-ready');

const queryPlaceholder = document.getElementById('query-placeholder');
const queryPreview = document.getElementById('query-preview');
const uploadInput = document.getElementById('upload-input');
const searchButton = document.getElementById('search-button');

const dbLoader = document.getElementById('db-loader');
const dbContainer = document.getElementById('db-container');

const resultsSection = document.getElementById('results-section');
const resultsContainer = document.getElementById('results-container');

// --- Helper: Update Status Bar ---
function updateStatus(message, showLoader = false) {
    statusText.textContent = message;
    if (showLoader) {
        statusLoader.classList.remove('hidden');
        statusReady.classList.add('hidden');
    } else {
        statusLoader.classList.add('hidden');
        statusReady.classList.remove('hidden');
    }
    isLoading = showLoader;
    searchButton.disabled = isLoading || !queryFeature;
}

// --- Helper: Calculate Euclidean Distance ---
const euclideanDistance = (vecA, vecB) => {
    let sum = 0;
    for (let i = 0; i < vecA.length; i++) {
        sum += (vecA[i] - vecB[i]) * (vecA[i] - vecB[i]);
    }
    return Math.sqrt(sum);
};

// --- Core: Get Image Embedding (Feature Vector) ---
const getEmbedding = (imageUrl) => {
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.crossOrigin = 'anonymous';
        img.src = imageUrl;
        
        img.onload = async () => {
            try {
                // Pre-process the image for the model
                const tensor = tf.browser.fromPixels(img)
                    .resizeNearestNeighbor([224, 224]) // MobileNet input size
                    .toFloat()
                    .expandDims();
                
                // Get the "embedding" (the feature vector)
                const embedding = model.infer(tensor, true);
                
                // Get the raw data from the tensor
                const vector = await embedding.data();
                
                // Clean up memory
                tensor.dispose();
                embedding.dispose();
                
                resolve(vector);
            } catch (err) {
                reject(err);
            }
        };
        
        img.onerror = (err) => {
            reject(new Error(`Failed to load image: ${imageUrl}`));
        };
    });
};

// --- Event Handler: Image Upload ---
uploadInput.addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (file) {
        const imageUrl = URL.createObjectURL(file);
        queryPreview.src = imageUrl;
        queryPreview.classList.remove('hidden');
        queryPlaceholder.classList.add('hidden');
        
        resultsSection.classList.add('hidden');
        resultsContainer.innerHTML = '';
        
        updateStatus('Processing query image...', true);
        
        try {
            queryFeature = await getEmbedding(imageUrl);
            updateStatus('Image processed. Click Search.', false);
        } catch (err) {
            console.error('Error processing query image:', err);
            updateStatus('Error processing query image.', false);
        }
    }
});

// --- Event Handler: DB Image Click ---
function handleDbImageClick(url, feature) {
    queryPreview.src = url;
    queryPreview.classList.remove('hidden');
    queryPlaceholder.classList.add('hidden');

    resultsSection.classList.add('hidden');
    resultsContainer.innerHTML = '';
    
    queryFeature = feature;
    updateStatus('Image processed. Click Search.', false);
}

// --- Event Handler: Search Button ---
searchButton.addEventListener('click', () => {
    if (!queryFeature || dbFeatures.length === 0) {
        updateStatus('Please upload an image first.', false);
        return;
    }

    updateStatus('Searching...', true);

    // Compare query vector to all database vectors
    const allDistances = dbFeatures.map(db => {
        const distance = euclideanDistance(queryFeature, db.feature);
        return { url: db.url, distance };
    });

    // Sort by distance (closest first)
    allDistances.sort((a, b) => a.distance - b.distance);
    
    renderResults(allDistances);
    updateStatus('Search complete.', false);
});

// --- Render Function: Database ---
function renderDatabase() {
    dbContainer.innerHTML = '';
    for (const item of dbFeatures) {
        const img = document.createElement('img');
        img.src = item.url;
        img.alt = "Database";
        img.className = "object-cover w-full h-24 rounded-md cursor-pointer border-2 border-transparent hover:border-blue-500 hover:opacity-80 transition-all";
        img.crossOrigin = "anonymous";
        img.addEventListener('click', () => handleDbImageClick(item.url, item.feature));
        dbContainer.appendChild(img);
    }
    dbLoader.classList.add('hidden');
    dbContainer.classList.remove('hidden');
}

// --- Render Function: Results ---
function renderResults(results) {
    resultsContainer.innerHTML = '';
    if (results.length > 0) {
        resultsSection.classList.remove('hidden');
    } else {
        resultsSection.classList.add('hidden');
        return;
    }

    results.forEach(item => {
        const card = document.createElement('div');
        card.className = 'flex flex-col items-center border border-gray-200 rounded-lg p-2 shadow-sm result-item';
        
        const img = document.createElement('img');
        img.src = item.url;
        img.alt = "Result";
        img.className = "object-cover w-full h-32 rounded-md";
        img.crossOrigin = "anonymous";

        const span = document.createElement('span');
        span.className = "text-xs font-mono text-gray-600 mt-2";
        span.textContent = `Dist: ${item.distance.toFixed(4)}`;
        
        card.appendChild(img);
        card.appendChild(span);
        resultsContainer.appendChild(card);
    });
}

// --- Main Initialization Function ---
async function main() {
    try {
        // 1. Load Model
        updateStatus('Loading TensorFlow.js...', true);
        await tf.ready();
        updateStatus('Loading MobileNet Model...', true);
        model = await mobilenet.load({ version: 2, alpha: 1.0 });

        // 2. Pre-compute DB Features
        updateStatus('Model loaded. Pre-processing database...', true);
        const features = [];
        for (const url of DB_IMAGES) {
            try {
                const feature = await getEmbedding(url);
                features.push({ url, feature });
            } catch (err)
                {
                console.error('Error processing DB image:', url, err);
            }
        }
        dbFeatures = features;
        
        // 3. Render DB
        renderDatabase();
        updateStatus('Ready. Upload an image to search.', false);

    } catch (err) {
        console.error('Error during initialization:', err);
        updateStatus('Error loading AI models. Please refresh.', false);
    }
}

// Start the application
main();

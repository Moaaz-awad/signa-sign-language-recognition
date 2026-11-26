/**
 * Alphabet Mode - Letter-by-letter recognition for spelling (A-Z)
 * Works in both Dashboard Live Detection and Creator Mode
 */

let alphabetModeEnabled = false;
let currentAlphabetBuffer = [];
let lastEmittedWord = null;

// Translations for letter names
const ALPHABET_NAMES = {
    'A': { en: 'A', ar: 'ا' },
    'B': { en: 'B', ar: 'ب' },
    'C': { en: 'C', ar: 'ج' },
    'D': { en: 'D', ar: 'د' },
    'E': { en: 'E', ar: 'هـ' },
    'F': { en: 'F', ar: 'ف' },
    'G': { en: 'G', ar: 'غ' },
    'H': { en: 'H', ar: 'ح' },
    'I': { en: 'I', ar: 'ي' },
    'J': { en: 'J', ar: 'ج' },
    'K': { en: 'K', ar: 'ك' },
    'L': { en: 'L', ar: 'ل' },
    'M': { en: 'M', ar: 'م' },
    'N': { en: 'N', ar: 'ن' },
    'O': { en: 'O', ar: 'و' },
    'P': { en: 'P', ar: 'ب' },
    'Q': { en: 'Q', ar: 'ق' },
    'R': { en: 'R', ar: 'ر' },
    'S': { en: 'S', ar: 'س' },
    'T': { en: 'T', ar: 'ت' },
    'U': { en: 'U', ar: 'ي' },
    'V': { en: 'V', ar: 'ف' },
    'W': { en: 'W', ar: 'و' },
    'X': { en: 'X', ar: 'س' },
    'Y': { en: 'Y', ar: 'ي' },
    'Z': { en: 'Z', ar: 'ز' },
    'SPACE': { en: 'Space', ar: 'مسافة' }
};

function initializeAlphabetMode() {
    const btn = document.getElementById('alphabetModeToggle');
    if (btn) {
        btn.addEventListener('click', toggleAlphabetMode);
    }
    
    const clearBtn = document.getElementById('clearAlphabetBtn');
    if (clearBtn) {
        clearBtn.addEventListener('click', clearAlphabetBuffer);
    }
    
    // Also init in creator mode
    const creatorBtn = document.getElementById('creatorAlphabetModeToggle');
    if (creatorBtn) {
        creatorBtn.addEventListener('click', toggleAlphabetModeCreator);
    }
}

async function toggleAlphabetMode() {
    try {
        const response = await fetch('/api/toggle-alphabet-mode', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                enable: null  // Toggle mode
            })
        });
        
        const result = await response.json();
        if (result.success) {
            alphabetModeEnabled = result.alphabet_mode_enabled;
            updateAlphabetModeUI();
            console.log(`Alphabet Mode: ${alphabetModeEnabled ? 'ENABLED' : 'DISABLED'}`);
        }
    } catch (error) {
        console.error('Error toggling alphabet mode:', error);
    }
}

async function toggleAlphabetModeCreator() {
    // Same as toggleAlphabetMode but for creator mode
    await toggleAlphabetMode();
}

function updateAlphabetModeUI() {
    const btn = document.getElementById('alphabetModeToggle');
    const creatorBtn = document.getElementById('creatorAlphabetModeToggle');
    const bufferDiv = document.getElementById('alphabetBuffer');
    
    if (alphabetModeEnabled) {
        if (btn) {
            btn.classList.remove('alphabet-mode-off');
            btn.classList.add('alphabet-mode-on');
            btn.innerHTML = '<i class="fa-solid fa-keyboard"></i> <span>Alphabet Mode: ON</span>';
        }
        if (creatorBtn) {
            creatorBtn.classList.remove('alphabet-mode-off');
            creatorBtn.classList.add('alphabet-mode-on');
            creatorBtn.innerHTML = '<i class="fa-solid fa-keyboard"></i> <span>Alphabet Mode: ON</span>';
        }
        if (bufferDiv) {
            bufferDiv.style.display = 'block';
        }
    } else {
        if (btn) {
            btn.classList.remove('alphabet-mode-on');
            btn.classList.add('alphabet-mode-off');
            btn.innerHTML = '<i class="fa-solid fa-keyboard"></i> <span>Alphabet Mode: OFF</span>';
        }
        if (creatorBtn) {
            creatorBtn.classList.remove('alphabet-mode-on');
            creatorBtn.classList.add('alphabet-mode-off');
            creatorBtn.innerHTML = '<i class="fa-solid fa-keyboard"></i> <span>Alphabet Mode: OFF</span>';
        }
        if (bufferDiv) {
            bufferDiv.style.display = 'none';
        }
    }
}

function updateAlphabetBufferDisplay() {
    const display = document.getElementById('bufferDisplay');
    if (!display) return;
    
    if (currentAlphabetBuffer.length === 0) {
        display.textContent = '(empty)';
        display.className = 'buffer-display empty';
    } else {
        display.textContent = currentAlphabetBuffer.join(' ');
        display.className = 'buffer-display filled';
    }
}

async function clearAlphabetBuffer() {
    try {
        const response = await fetch('/api/clear-alphabet-buffer', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            }
        });
        
        const result = await response.json();
        if (result.success) {
            currentAlphabetBuffer = [];
            updateAlphabetBufferDisplay();
            console.log('Alphabet buffer cleared');
        }
    } catch (error) {
        console.error('Error clearing alphabet buffer:', error);
    }
}

function handleAlphabetDetection(detectionResult) {
    if (!alphabetModeEnabled) return;
    
    const gesture = detectionResult.gesture;
    const buffer = detectionResult.buffer || [];
    const word = detectionResult.word || '';
    const shouldSpeak = detectionResult.should_speak || false;
    
    currentAlphabetBuffer = buffer;
    updateAlphabetBufferDisplay();
    
    // Update current sign display
    const currentSignDiv = document.getElementById('currentSign');
    if (currentSignDiv) {
        const signText = currentSignDiv.querySelector('.sign-text');
        if (signText) {
            if (gesture === 'NO HAND' || gesture === 'LOW CONFIDENCE' || gesture === 'WAITING') {
                signText.textContent = gesture.replace(/_/g, ' ');
                signText.dataset.rawSign = gesture;
            } else {
                const lang = window.getCurrentLanguage ? window.getCurrentLanguage() : (localStorage.getItem('siteLanguage') || 'en');
                const displayName = ALPHABET_NAMES[gesture] ? ALPHABET_NAMES[gesture][lang] || gesture : gesture;
                signText.textContent = displayName;
                signText.dataset.rawSign = gesture;
            }
        }
    }
    
    // Update confidence
    const confidenceDiv = document.getElementById('confidence');
    if (confidenceDiv) {
        const confidence = detectionResult.confidence || 0;
        confidenceDiv.textContent = Math.round(confidence * 100) + '%';
    }
    
    // If a word was completed (SPACE sign), speak it
    if (shouldSpeak && word) {
        speakWord(word);
        lastEmittedWord = word;
    }
}

function speakWord(word) {
    if (!word || word.length === 0) return;
    
    const lang = window.getCurrentLanguage ? window.getCurrentLanguage() : (localStorage.getItem('siteLanguage') || 'en');
    
    // Get voice selector value if available
    const voiceSelect = document.getElementById('voiceSelect');
    const selectedLang = voiceSelect ? voiceSelect.value : lang;
    
    if ('speechSynthesis' in window) {
        window.speechSynthesis.cancel();
        
        const utterance = new SpeechSynthesisUtterance(word);
        
        // Language mapping
        const langMap = {
            'en': 'en-US',
            'ar': 'ar-SA',
            'fr': 'fr-FR',
            'es': 'es-ES'
        };
        
        utterance.lang = langMap[selectedLang] || 'en-US';
        utterance.rate = 0.9;
        utterance.pitch = 1.0;
        
        window.speechSynthesis.speak(utterance);
        console.log(`Spoke word: "${word}"`);
    }
}

function syncAlphabetModeState() {
    // Sync alphabet mode state from backend
    fetch('/api/get-alphabet-mode')
        .then(response => response.json())
        .then(result => {
            if (result.success) {
                alphabetModeEnabled = result.alphabet_mode_enabled;
                currentAlphabetBuffer = result.buffer || [];
                updateAlphabetModeUI();
                updateAlphabetBufferDisplay();
            }
        })
        .catch(error => console.error('Error syncing alphabet mode:', error));
}

// Initialize when DOM is ready
document.addEventListener('DOMContentLoaded', function() {
    initializeAlphabetMode();
    syncAlphabetModeState();
});

/**
 * Real-time Gesture Detection with Text-to-Speech
 * Captures video frames and sends them to backend for recognition
 */

let video = null;
let canvas = null;
let canvasCtx = null;
let isDetectionActive = false;
let detectionInterval = null;
let autoSpeak = true;
let lastHandledGesture = null;
let lastSpeakableGesture = null;

const SYSTEM_GESTURES = new Set(['NO HAND', 'NO SIGN', 'WAITING', 'LOW CONFIDENCE']);

// Translations for sign names (used for history and current sign display)
const SIGN_TRANSLATIONS = {
    'HELLO': { en: 'Hello', ar: 'مرحبا', fr: 'Bonjour', es: 'Hola' },
    'GOODBYE': { en: 'Goodbye', ar: 'مع السلامة', fr: 'Au revoir', es: 'Adiós' },
    'THANK_YOU': { en: 'Thank you', ar: 'شكرا', fr: 'Merci', es: 'Gracias' },
    'GOOD': { en: 'Good', ar: 'جيد', fr: 'Bien', es: 'Bien' },
    'BAD': { en: 'Bad', ar: 'سيء', fr: 'Mauvais', es: 'Malo' },
    'LOVE': { en: 'Love', ar: 'حب', fr: 'Amour', es: 'Amor' },
    'WAIT': { en: 'Wait', ar: 'انتظر', fr: 'Attends', es: 'Espera' },
    'SORRY': { en: 'Sorry', ar: 'آسف', fr: 'Désolé', es: 'Lo siento' },
    'PLEASE': { en: 'Please', ar: 'من فضلك', fr: "S'il vous plaît", es: 'Por favor' },
    'HELP': { en: 'Help', ar: 'مساعدة', fr: 'Aide', es: 'Ayuda' },
    'WATER': { en: 'Water', ar: 'ماء', fr: 'Eau', es: 'Agua' },
    'FOOD': { en: 'Food', ar: 'طعام', fr: 'Nourriture', es: 'Comida' },
    'SLEEP': { en: 'Sleep', ar: 'نوم', fr: 'Dormir', es: 'Dormir' },
    'BATHROOM': { en: 'Bathroom', ar: 'حمام', fr: 'Toilettes', es: 'Baño' },
    'PAIN': { en: 'Pain', ar: 'ألم', fr: 'Douleur', es: 'Dolor' },
    'I': { en: 'I', ar: 'أنا', fr: 'Je', es: 'Yo' },
    'NEED': { en: 'Need', ar: 'أحتاج', fr: 'Besoin', es: 'Necesito' }
};

function isActionableGesture(gesture) {
    return gesture && !SYSTEM_GESTURES.has(gesture);
}

function setSpeakButtonState(enabled) {
    const speakBtn = document.getElementById('speakBtn');
    if (speakBtn) {
        speakBtn.disabled = !enabled;
    }
}

function updateAutoSpeakButton() {
    const btn = document.getElementById('autoSpeakToggle');
    if (!btn) return;

    btn.classList.remove('auto-speak-on', 'auto-speak-off');

    const lang = (window.getCurrentLanguage && typeof window.getCurrentLanguage === 'function') ? window.getCurrentLanguage() : (localStorage.getItem('siteLanguage') || 'en');
    const langData = (window.translations && window.translations[lang]) ? window.translations[lang] : null;

    const stateText = langData ? `${langData['auto-speak'] || 'Auto Speak'}: ${langData[autoSpeak ? 'on' : 'off'] || (autoSpeak ? 'ON' : 'OFF')}` : (autoSpeak ? 'Auto Speech: ON' : 'Auto Speech: OFF');

    if (autoSpeak) {
        btn.innerHTML = `<i class="fa-solid fa-volume-high auto-speak-icon" aria-hidden="true"></i><span>${stateText}</span>`;
        btn.classList.add('auto-speak-on');
    } else {
        btn.innerHTML = `<i class="fa-solid fa-volume-xmark auto-speak-icon" aria-hidden="true"></i><span>${stateText}</span>`;
        btn.classList.add('auto-speak-off');
    }
}

function getDetectionStatusLabel(gesture, confidence) {
    if (!isDetectionActive) return 'Stopped';
    if (gesture === 'NO HAND') return 'No Hand';
    if (gesture === 'LOW CONFIDENCE' || confidence < 0.8) return 'Low Confidence';
    if (gesture === 'WAITING') return 'Waiting';
    if (gesture === 'NO SIGN') return 'No Sign';
    return 'Detecting';
}

function getSiteLanguage() {
    return (window.getCurrentLanguage && typeof window.getCurrentLanguage === 'function') ? window.getCurrentLanguage() : (localStorage.getItem('siteLanguage') || 'en');
}

function translateSign(gesture, lang) {
    if (!gesture) return '';
    const normalized = String(gesture).trim();
    const language = lang || getSiteLanguage();
    if (SIGN_TRANSLATIONS[normalized] && SIGN_TRANSLATIONS[normalized][language]) {
        return SIGN_TRANSLATIONS[normalized][language];
    }
    return normalized.replace(/_/g, ' ');
}

// Initialize on page load
document.addEventListener('DOMContentLoaded', function() {
    video = document.getElementById('video');
    canvas = document.getElementById('canvas');
    if (canvas) {
        canvasCtx = canvas.getContext('2d');
    }
    
    const startBtn = document.getElementById('startBtn');
    const stopBtn = document.getElementById('stopBtn');
    const clearBtn = document.getElementById('clearBtn');
    const autoSpeakBtn = document.getElementById('autoSpeakToggle');
    const speakBtn = document.getElementById('speakBtn');
    
    if (startBtn) startBtn.addEventListener('click', startDetection);
    if (stopBtn) stopBtn.addEventListener('click', stopDetection);
    if (clearBtn) clearBtn.addEventListener('click', clearHistory);
    if (autoSpeakBtn) autoSpeakBtn.addEventListener('click', toggleAutoSpeak);
    if (speakBtn) speakBtn.addEventListener('click', speakLastSign);
    updateAutoSpeakButton();
    
    // Preload voices for speech synthesis
    if ('speechSynthesis' in window) {
        window.speechSynthesis.getVoices();
        window.speechSynthesis.onvoiceschanged = function() {
            window.speechSynthesis.getVoices();
        };
    }
    
    // Load initial sign history
    loadSignHistory();
});

// Start detection
async function startDetection() {
    try {
        console.log("Starting detection...");
        
        // Request camera access with support for camera selection
        const videoConstraints = window.getCameraConstraints 
            ? window.getCameraConstraints() 
            : {
                facingMode: 'user',
                width: { ideal: 640 },
                height: { ideal: 480 }
            };
        
        const stream = await navigator.mediaDevices.getUserMedia({
            video: videoConstraints
        });
        
        video.srcObject = stream;
        isDetectionActive = true;
        lastHandledGesture = null;
        
        // Update UI
        document.getElementById('startBtn').disabled = true;
        document.getElementById('stopBtn').disabled = false;
        
        // Update camera badge and bottom bar
        const cameraBadge = document.querySelector('.camera-badge');
        const badgeText = document.querySelector('.badge-text');
        const cameraBottomBar = document.querySelector('.camera-bottom-bar');
        const liveDot = document.querySelector('.live-dot');
        
        if (cameraBadge) {
            cameraBadge.classList.remove('offline');
        }
        if (badgeText) {
            badgeText.textContent = 'LIVE';
        }
        if (liveDot) {
            liveDot.style.background = '#22c55e';
        }
        if (cameraBottomBar) {
            cameraBottomBar.style.display = 'flex';
        }
        
        // Start detection loop
        detectionInterval = setInterval(captureAndDetect, 500); // Every 500ms
        
        console.log("Detection started!");
    } catch (error) {
        console.error('Error accessing camera:', error);
        alert('Could not access camera. Please check permissions.');
    }
}

// Stop detection
function stopDetection() {
    console.log("Stopping detection...");
    
    isDetectionActive = false;
    lastHandledGesture = null;
    
    if (detectionInterval) {
        clearInterval(detectionInterval);
        detectionInterval = null;
    }
    
    if (video.srcObject) {
        video.srcObject.getTracks().forEach(track => track.stop());
    }
    
    // Update UI
    document.getElementById('startBtn').disabled = false;
    document.getElementById('stopBtn').disabled = true;
    
    // Update camera badge and bottom bar
    const cameraBadge = document.querySelector('.camera-badge');
    const badgeText = document.querySelector('.badge-text');
    const cameraBottomBar = document.querySelector('.camera-bottom-bar');
    const liveDot = document.querySelector('.live-dot');
    
    if (cameraBadge) {
        cameraBadge.classList.add('offline');
    }
    if (badgeText) {
        badgeText.textContent = 'OFFLINE';
    }
    if (liveDot) {
        liveDot.style.background = '#dc3545';
    }
    if (cameraBottomBar) {
        cameraBottomBar.style.display = 'none';
    }
    
    console.log("Detection stopped!");
}

// Capture frame from video and send for detection
async function captureAndDetect() {
    if (!isDetectionActive || !video || !canvas) return;
    
    try {
        // Draw current video frame to canvas
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        
        if (canvas.width === 0 || canvas.height === 0) return;
        
        canvasCtx.drawImage(video, 0, 0, canvas.width, canvas.height);
        
        // Get image data as base64
        const imageData = canvas.toDataURL('image/png');
        
        // Send to backend for detection
        const response = await fetch('/api/detect', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                image: imageData
            })
        });
        
        const result = await response.json();
        
        if (result.success) {
            const gesture = result.gesture;
            const confidence = result.confidence;
            
            // Handle Alphabet Mode if enabled
            if (typeof alphabetModeEnabled !== 'undefined' && alphabetModeEnabled) {
                handleAlphabetDetection(result);
            } else {
                // Normal gesture detection
                // Update current sign display
                updateCurrentSign(gesture, confidence);
                
                const changedFromLast = gesture !== lastHandledGesture;

                // Only process a sign if it changed and it's not a system status.
                if (changedFromLast && isActionableGesture(gesture) && autoSpeak && confidence > 0.7) {
                    speakGesture(gesture);
                }
                
                // Save only actionable changed signs.
                if (changedFromLast && isActionableGesture(gesture) && confidence > 0.6) {
                    lastSpeakableGesture = gesture;
                    setSpeakButtonState(true);
                    await saveSign(gesture, confidence);
                }

                if (changedFromLast) {
                    lastHandledGesture = gesture;
                }
            }
        }
    } catch (error) {
        console.error('Error during detection:', error);
    }
}

// Update current sign display
function updateCurrentSign(gesture, confidence) {
    const currentSignEl = document.getElementById('currentSign');
    const confidenceEl = document.getElementById('confidence');
    
    if (currentSignEl && confidenceEl) {
        const signText = currentSignEl.querySelector('.sign-text');
        if (signText) {
            // store raw sign in dataset so we can re-translate on language change
            signText.dataset.rawSign = gesture || '';
            signText.textContent = isActionableGesture(gesture) ? translateSign(gesture) : gesture;
        }
        
        const confPercent = Math.round(confidence * 100);
        confidenceEl.textContent = confPercent + '%';
    }
}

// نطق الكلمة
function speakGesture(gesture) {
    // قاموس الترجمات للأربع لغات
    const translations = {
        'HELLO': { en: 'Hello', ar: 'مرحبا', fr: 'Bonjour', es: 'Hola' },
        'GOODBYE': { en: 'Goodbye', ar: 'مع السلامة', fr: 'Au revoir', es: 'Adiós' },
        'THANK_YOU': { en: 'Thank you', ar: 'شكرا', fr: 'Merci', es: 'Gracias' },
        'GOOD': { en: 'Good', ar: 'جيد', fr: 'Bien', es: 'Bien' },
        'BAD': { en: 'Bad', ar: 'سيء', fr: 'Mauvais', es: 'Malo' },
        'LOVE': { en: 'Love', ar: 'حب', fr: 'Amour', es: 'Amor' },
        'WAIT': { en: 'Wait', ar: 'انتظر', fr: 'Attends', es: 'Espera' },
        'SORRY': { en: 'Sorry', ar: 'آسف', fr: 'Désolé', es: 'Lo siento' },
        'PLEASE': { en: 'Please', ar: 'من فضلك', fr: "S'il vous plaît", es: 'Por favor' },
        'HELP': { en: 'Help', ar: 'مساعدة', fr: 'Aide', es: 'Ayuda' },
        'WATER': { en: 'Water', ar: 'ماء', fr: 'Eau', es: 'Agua' },
        'FOOD': { en: 'Food', ar: 'طعام', fr: 'Nourriture', es: 'Comida' },
        'SLEEP': { en: 'Sleep', ar: 'نوم', fr: 'Dormir', es: 'Dormir' },
        'BATHROOM': { en: 'Bathroom', ar: 'حمام', fr: 'Toilettes', es: 'Baño' },
        'PAIN': { en: 'Pain', ar: 'ألم', fr: 'Douleur', es: 'Dolor' },
        'I': { en: 'I', ar: 'أنا', fr: 'Je', es: 'Yo' },
        'NEED': { en: 'Need', ar: 'أحتاج', fr: 'Besoin', es: 'Necesito' }
    };

    const langToLocale = {
        en: 'en-US',
        ar: 'ar-SA',
        fr: 'fr-FR',
        es: 'es-ES'
    };
    
    // احصل على اللغة المختارة (افتراضي: إنجليزي)
    const langSelect = document.getElementById('voiceSelect');
    const selectedLang = langSelect ? langSelect.value : 'en';
    const normalizedLang = (selectedLang === 'en' || selectedLang === 'ar' || selectedLang === 'fr' || selectedLang === 'es') ? selectedLang : 'en';
    
    // احصل على النص المراد نطقه
    const textToSpeak = translations[gesture] && translations[gesture][normalizedLang]
        ? translations[gesture][normalizedLang]
        : gesture.replace(/_/g, ' ');
    
    // استخدم Web Speech API
    if ('speechSynthesis' in window) {
        // ألغي أي كلام جاري
        window.speechSynthesis.cancel();
        
        const utterance = new SpeechSynthesisUtterance(textToSpeak);
        utterance.lang = langToLocale[normalizedLang];
        utterance.rate = 0.9;
        utterance.pitch = 1;
        utterance.volume = 1;

        // اختار صوت مطابق للغة المختارة إن وجد
        const voices = window.speechSynthesis.getVoices();
        let selectedVoice = null;
        
        // حاول إيجاد صوت مطابق تماماً للغة
        selectedVoice = voices.find((voice) =>
            voice.lang && voice.lang.toLowerCase().startsWith(normalizedLang)
        );
        
        // إذا لم تجد، استخدم أول صوت متاح
        if (!selectedVoice && voices.length > 0) {
            selectedVoice = voices[0];
        }
        
        if (selectedVoice) {
            utterance.voice = selectedVoice;
        }
        
        console.log(`Speaking: "${textToSpeak}" in ${normalizedLang} (${utterance.lang})`);
        window.speechSynthesis.speak(utterance);
    }
}

function speakLastSign() {
    let gestureToSpeak = lastSpeakableGesture;

    if (!gestureToSpeak) {
        const signTextEl = document.querySelector('#currentSign .sign-text');
        const currentGesture = signTextEl ? signTextEl.textContent.trim() : '';
        if (isActionableGesture(currentGesture)) {
            gestureToSpeak = currentGesture;
        }
    }

    if (!gestureToSpeak) {
        console.log('No actionable sign available to speak.');
        return;
    }

    speakGesture(gestureToSpeak);
}

// Save detected sign
async function saveSign(gesture, confidence) {
    try {
        const response = await fetch('/api/save-sign', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                sign: gesture,
                confidence: confidence
            })
        });
        
        const result = await response.json();
        if (result.success) {
            console.log('Sign saved:', gesture);
            loadSignHistory();
        }
    } catch (error) {
        console.error('Error saving sign:', error);
    }
}

// Load and display sign history
async function loadSignHistory() {
    try {
        const response = await fetch('/api/get-signs');
        const result = await response.json();
        
        const historyList = document.getElementById('historyList');
        if (!historyList) return;
        
        const signs = result.signs || [];
        
        const latestSpeakableSign = [...signs].reverse().find((item) => isActionableGesture(item.sign));
        if (latestSpeakableSign) {
            lastSpeakableGesture = latestSpeakableSign.sign;
            setSpeakButtonState(true);
        } else {
            lastSpeakableGesture = null;
            setSpeakButtonState(false);
        }
        
        if (signs.length === 0) {
            historyList.innerHTML = '<p>No signs detected yet</p>';
            return;
        }
        
        // Display last 10 signs in reverse order
        const recentSigns = signs.slice(-10).reverse();
        if (!recentSigns || recentSigns.length === 0) {
            const noSignsText = (window.translations && window.translations[getSiteLanguage()] && window.translations[getSiteLanguage()]['no-signs']) ? window.translations[getSiteLanguage()]['no-signs'] : 'No signs detected yet';
            historyList.innerHTML = `<p>${noSignsText}</p>`;
        } else {
            historyList.innerHTML = recentSigns.map((item, index) => {
                const confPercent = Math.round(item.confidence);
                const translated = translateSign(item.sign, getSiteLanguage());
                return `
                <div class="history-item">
                    <span class="sign-name" data-raw-sign="${item.sign}">${translated}</span>
                    <span class="sign-conf">${confPercent}%</span>
                </div>
            `;
            }).join('');
        }
    } catch (error) {
        console.error('Error loading history:', error);
    }
}

// Clear history
async function clearHistory() {
    if (!confirm('Clear all sign history?')) return;
    
    try {
        const response = await fetch('/api/clear-signs', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            }
        });
        
        const result = await response.json();
        if (result.success) {
            loadSignHistory();
            lastHandledGesture = null;
            lastSpeakableGesture = null;
            setSpeakButtonState(false);
            console.log('History cleared');
        }
    } catch (error) {
        console.error('Error clearing history:', error);
    }
}

// Refresh history every 2 seconds while detecting
setInterval(() => {
    if (isDetectionActive) {
        loadSignHistory();
    }
}, 2000);

// Toggle auto-speak
function toggleAutoSpeak() {
    autoSpeak = !autoSpeak;
    updateAutoSpeakButton();
    console.log('Auto speech:', autoSpeak ? 'ON' : 'OFF');
}

// Re-apply translations when site language changes
window.addEventListener('siteLanguageChanged', (e) => {
    try {
        updateAutoSpeakButton();
        loadSignHistory();
        // re-translate current sign if present
        const signText = document.querySelector('#currentSign .sign-text');
        if (signText) {
            const raw = signText.dataset.rawSign || signText.textContent;
            signText.textContent = isActionableGesture(raw) ? translateSign(raw, e.detail || getSiteLanguage()) : raw;
        }
    } catch (err) {
        console.error('Error handling siteLanguageChanged in detection.js', err);
    }
});

import {
    GUIDE_POSES,
    BISINDO_WORD_GUIDES,
    ALL_LETTERS,
    ALL_WORDS,
    HAND_CONNECTIONS,
    PALM_INDICES,
    state,
    resetMotionRecordingState
} from './config.js';

let onModeChangeHook = null;
export function registerModeChangeHook(fn) {
    onModeChangeHook = fn;
}

// Audio feedback cues and Indonesian TTS (Web Speech API)
let audioCtx = null;
export function playLockTick() {
    try {
        const AudioContextClass = window.AudioContext || window.webkitAudioContext;
        if (!AudioContextClass) return;
        if (!audioCtx) audioCtx = new AudioContextClass();
        if (audioCtx.state === 'suspended') audioCtx.resume();
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(660, audioCtx.currentTime);
        gain.gain.setValueAtTime(0.05, audioCtx.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.06);
        osc.connect(gain);
        gain.connect(audioCtx.destination);
        osc.start();
        osc.stop(audioCtx.currentTime + 0.06);
    } catch (e) { }
}

export function playModeSwitchSound(toAlphabet) {
    try {
        const AudioContextClass = window.AudioContext || window.webkitAudioContext;
        if (!AudioContextClass) return;
        if (!audioCtx) audioCtx = new AudioContextClass();
        if (audioCtx.state === 'suspended') audioCtx.resume();
        const nowT = audioCtx.currentTime;
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.type = 'sine';
        const f1 = toAlphabet ? 520 : 680;
        const f2 = toAlphabet ? 780 : 500;
        osc.frequency.setValueAtTime(f1, nowT);
        osc.frequency.setValueAtTime(f2, nowT + 0.065);
        gain.gain.setValueAtTime(0.08, nowT);
        gain.gain.exponentialRampToValueAtTime(0.001, nowT + 0.14);
        osc.connect(gain);
        gain.connect(audioCtx.destination);
        osc.start(nowT);
        osc.stop(nowT + 0.145);
    } catch (e) { }
}

export function playSpaceSnapSound() {
    try {
        const AudioContextClass = window.AudioContext || window.webkitAudioContext;
        if (!AudioContextClass) return;
        if (!audioCtx) audioCtx = new AudioContextClass();
        if (audioCtx.state === 'suspended') audioCtx.resume();

        const nowT = audioCtx.currentTime;
        const bufferSize = Math.floor(audioCtx.sampleRate * 0.045);
        const noiseBuffer = audioCtx.createBuffer(1, bufferSize, audioCtx.sampleRate);
        const output = noiseBuffer.getChannelData(0);
        for (let i = 0; i < bufferSize; i++) {
            output[i] = (Math.random() * 2 - 1) * Math.exp(-i / (bufferSize * 0.22));
        }
        const whiteNoise = audioCtx.createBufferSource();
        whiteNoise.buffer = noiseBuffer;

        const filter = audioCtx.createBiquadFilter();
        filter.type = 'bandpass';
        filter.frequency.setValueAtTime(2200, nowT);
        filter.Q.setValueAtTime(3.2, nowT);

        const noiseGain = audioCtx.createGain();
        noiseGain.gain.setValueAtTime(0.28, nowT);
        noiseGain.gain.exponentialRampToValueAtTime(0.001, nowT + 0.042);

        whiteNoise.connect(filter);
        filter.connect(noiseGain);
        noiseGain.connect(audioCtx.destination);
        whiteNoise.start(nowT);
        whiteNoise.stop(nowT + 0.045);

        const snapOsc = audioCtx.createOscillator();
        const snapGain = audioCtx.createGain();
        snapOsc.type = 'triangle';
        snapOsc.frequency.setValueAtTime(1850, nowT);
        snapOsc.frequency.exponentialRampToValueAtTime(520, nowT + 0.038);
        snapGain.gain.setValueAtTime(0.18, nowT);
        snapGain.gain.exponentialRampToValueAtTime(0.001, nowT + 0.04);

        snapOsc.connect(snapGain);
        snapGain.connect(audioCtx.destination);
        snapOsc.start(nowT);
        snapOsc.stop(nowT + 0.042);
    } catch (e) { }
}

let cachedVoices = [];
export function loadVoices() {
    if (!('speechSynthesis' in window)) return;
    cachedVoices = window.speechSynthesis.getVoices() || [];
}
if ('speechSynthesis' in window) {
    loadVoices();
    if (typeof window.speechSynthesis.onvoiceschanged !== 'undefined') {
        window.speechSynthesis.onvoiceschanged = loadVoices;
    }
}

export function prepareNaturalIndonesianText(rawText) {
    if (!rawText) return '';
    return rawText
        .replace(/([A-Za-z])-([A-Za-z])/g, '$1$2')
        .replace(/([A-Za-z])-([A-Za-z])/g, '$1$2')
        .toLowerCase()
        .trim();
}

export function speakNaturalWordOrSentence(rawText) {
    const naturalText = prepareNaturalIndonesianText(rawText);
    if (!naturalText) return;

    const indicator = document.getElementById('lastSpokenIndicator');
    if (indicator) {
        indicator.textContent = `Suara: "${naturalText}"`;
    }

    if (!('speechSynthesis' in window)) return;
    try {
        window.speechSynthesis.cancel();
        if (!cachedVoices.length) {
            cachedVoices = window.speechSynthesis.getVoices() || [];
        }

        const idVoice =
            cachedVoices.find(v => v.lang && v.lang.toLowerCase().replace('_', '-').startsWith('id')) ||
            cachedVoices.find(v => v.name && v.name.toLowerCase().includes('indonesia')) ||
            cachedVoices.find(v => v.lang && v.lang.toLowerCase().replace('_', '-').startsWith('ms'));

        let spokenString = naturalText;
        if (!idVoice && cachedVoices.length > 0) {
            spokenString = naturalText
                .replace(/aa/g, 'a-a')
                .replace(/ii/g, 'i-i')
                .replace(/uu/g, 'u-u')
                .replace(/sy/g, 'sh')
                .replace(/c(?=[aiueo])/g, 'ch');
        }

        const utter = new SpeechSynthesisUtterance(spokenString);
        utter.lang = idVoice ? idVoice.lang : 'id-ID';
        if (idVoice) utter.voice = idVoice;
        utter.rate = 0.94;
        utter.pitch = 1.0;
        window.speechSynthesis.speak(utter);
    } catch (err) { }
}

// Visual guide renderers (SIBI alphabet & BISINDO vocabulary)
export function renderHandGuideCanvas(canvas, letter) {
    const data = GUIDE_POSES[letter];
    if (!data || !canvas) return;
    const gCtx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    gCtx.clearRect(0, 0, w, h);

    const allPts = [...data.pts];
    if (data.motion) {
        data.motion.forEach(pt => allPts.push(pt));
    }

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const [x, y] of allPts) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
    }

    const span = Math.max(maxX - minX, maxY - minY, 0.65);
    const pad = w * 0.17;
    const scale = (w - 2 * pad) / span;
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;

    const toPx = (pt) => ({
        x: w / 2 + (pt[0] - cx) * scale,
        y: h / 2 + (pt[1] - cy) * scale
    });

    const pts = data.pts.map(toPx);
    const isDynamic = data.type === 'dinamis';
    const silColor = isDynamic ? 'rgba(217, 119, 6, 0.18)' : 'rgba(16, 185, 129, 0.20)';
    const jointColor = isDynamic ? '#d97706' : '#059669';

    gCtx.fillStyle = silColor;
    gCtx.beginPath();
    PALM_INDICES.forEach((idx, i) => {
        if (i === 0) gCtx.moveTo(pts[idx].x, pts[idx].y);
        else gCtx.lineTo(pts[idx].x, pts[idx].y);
    });
    gCtx.closePath();
    gCtx.fill();

    gCtx.strokeStyle = silColor;
    gCtx.lineWidth = Math.max(7, w * 0.058);
    gCtx.lineCap = 'round';
    gCtx.lineJoin = 'round';
    for (const [s, e] of HAND_CONNECTIONS) {
        gCtx.beginPath();
        gCtx.moveTo(pts[s].x, pts[s].y);
        gCtx.lineTo(pts[e].x, pts[e].y);
        gCtx.stroke();
    }

    gCtx.strokeStyle = '#1e293b';
    gCtx.lineWidth = Math.max(1.6, w * 0.014);
    for (const [s, e] of HAND_CONNECTIONS) {
        gCtx.beginPath();
        gCtx.moveTo(pts[s].x, pts[s].y);
        gCtx.lineTo(pts[e].x, pts[e].y);
        gCtx.stroke();
    }

    for (let i = 0; i < pts.length; i++) {
        const isTipOrWrist = (i === 0 || i === 4 || i === 8 || i === 12 || i === 16 || i === 20);
        const rad = isTipOrWrist ? Math.max(2.8, w * 0.023) : Math.max(1.9, w * 0.015);
        gCtx.beginPath();
        gCtx.arc(pts[i].x, pts[i].y, rad, 0, Math.PI * 2);
        gCtx.fillStyle = (data.activeTip === i) ? '#dc2626' : jointColor;
        gCtx.fill();
        gCtx.strokeStyle = '#ffffff';
        gCtx.lineWidth = 1;
        gCtx.stroke();
    }

    if (data.motion && data.motion.length >= 2) {
        const mPts = data.motion.map(toPx);
        gCtx.save();
        gCtx.strokeStyle = '#dc2626';
        gCtx.lineWidth = Math.max(2.0, w * 0.017);
        gCtx.setLineDash([4, 3]);
        gCtx.beginPath();
        mPts.forEach((p, idx) => {
            if (idx === 0) gCtx.moveTo(p.x, p.y);
            else gCtx.lineTo(p.x, p.y);
        });
        gCtx.stroke();
        gCtx.setLineDash([]);

        const pEnd = mPts[mPts.length - 1];
        const pPrev = mPts[mPts.length - 2];
        const angle = Math.atan2(pEnd.y - pPrev.y, pEnd.x - pPrev.x);
        const headLen = Math.max(6, w * 0.05);
        gCtx.fillStyle = '#dc2626';
        gCtx.beginPath();
        gCtx.moveTo(pEnd.x, pEnd.y);
        gCtx.lineTo(
            pEnd.x - headLen * Math.cos(angle - Math.PI / 6),
            pEnd.y - headLen * Math.sin(angle - Math.PI / 6)
        );
        gCtx.lineTo(
            pEnd.x - headLen * Math.cos(angle + Math.PI / 6),
            pEnd.y - headLen * Math.sin(angle + Math.PI / 6)
        );
        gCtx.closePath();
        gCtx.fill();
        gCtx.restore();
    }
}

// Draw 1- or 2-hand skeleton preview from a word prototype
export function renderWordMotionCanvas(canvas, wordName) {
    const info = BISINDO_WORD_GUIDES[wordName];
    if (!info || !canvas) return;
    const gCtx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    gCtx.clearRect(0, 0, w, h);

    const proto = info.proto378 || [];
    const is2H = info.hands >= 2;

    function drawProtoHand(offsetBase, cx, cy, scalePx, colorHex) {
        const pts = [];
        for (let i = 0; i < 21; i++) {
            const rx = i === 0 ? 0 : proto[offsetBase + i * 3];
            const ry = i === 0 ? 0 : proto[offsetBase + i * 3 + 1];
            pts.push({
                x: cx + rx * scalePx,
                y: cy + ry * scalePx
            });
        }
        gCtx.strokeStyle = colorHex;
        gCtx.lineWidth = 2.0;
        gCtx.lineCap = 'round';
        for (const [s, e] of HAND_CONNECTIONS) {
            gCtx.beginPath();
            gCtx.moveTo(pts[s].x, pts[s].y);
            gCtx.lineTo(pts[e].x, pts[e].y);
            gCtx.stroke();
        }
        for (let i = 0; i < 21; i++) {
            gCtx.beginPath();
            gCtx.arc(pts[i].x, pts[i].y, i === 0 ? 3.2 : 2.0, 0, Math.PI * 2);
            gCtx.fillStyle = i === 0 ? '#0f172a' : colorHex;
            gCtx.fill();
        }
    }

    if (is2H) {
        drawProtoHand(0, w * 0.30, h * 0.64, w * 0.25, '#059669');
        drawProtoHand(63, w * 0.70, h * 0.64, w * 0.25, '#0284c7');
    } else {
        drawProtoHand(0, w * 0.50, h * 0.66, w * 0.32, '#0284c7');
    }

    gCtx.fillStyle = '#475569';
    gCtx.font = '600 10px Inter, sans-serif';
    gCtx.textAlign = 'center';
    gCtx.fillText(`${info.hands} Tangan (Paket ${info.pkg})`, w / 2, h - 7);
}

export function setActiveGuideLetter(letter) {
    if (!GUIDE_POSES[letter]) return;
    state.activeGuideLetter = letter;
    const info = GUIDE_POSES[letter];

    const selectEl = document.getElementById('selectGuideLetter');
    if (selectEl && selectEl.value !== letter) selectEl.value = letter;

    document.getElementById('activeGuideLetterTitle').textContent = `Huruf SIBI: ${letter}`;
    const badgeEl = document.getElementById('activeGuideTypeBadge');
    badgeEl.textContent = info.type === 'dinamis' ? 'SIBI Gerak' : 'SIBI Statis';
    badgeEl.className = info.type === 'dinamis'
        ? 'px-2 py-0.5 rounded text-[10px] font-semibold bg-amber-50 text-amber-800 border border-amber-200 shrink-0'
        : 'px-2 py-0.5 rounded text-[10px] font-semibold bg-emerald-50 text-emerald-800 border border-emerald-200 shrink-0';

    document.getElementById('activeGuideDesc').textContent = info.desc;
    renderHandGuideCanvas(document.getElementById('activeGuideCanvas'), letter);
}

export function setActiveGuideWord(wordName) {
    if (!BISINDO_WORD_GUIDES[wordName]) return;
    state.activeGuideWord = wordName;
    const info = BISINDO_WORD_GUIDES[wordName];

    const selectW = document.getElementById('selectGuideWord');
    if (selectW && selectW.value !== wordName) selectW.value = wordName;

    document.getElementById('activeGuideLetterTitle').textContent = `Kata: ${wordName}`;
    const badgeEl = document.getElementById('activeGuideTypeBadge');
    badgeEl.textContent = `${info.hands} Tangan • Paket ${info.pkg}`;
    badgeEl.className = info.hands >= 2
        ? 'px-2 py-0.5 rounded text-[10px] font-semibold bg-sky-50 text-sky-800 border border-sky-200 shrink-0'
        : 'px-2 py-0.5 rounded text-[10px] font-semibold bg-emerald-50 text-emerald-800 border border-emerald-200 shrink-0';

    document.getElementById('activeGuideDesc').textContent = info.desc;
    renderWordMotionCanvas(document.getElementById('activeGuideCanvas'), wordName);
}

export function buildGuideGrid() {
    const grid = document.getElementById('guideGrid');
    const selectEl = document.getElementById('selectGuideLetter');
    grid.innerHTML = '';
    selectEl.innerHTML = '';

    ALL_LETTERS.forEach(letter => {
        const info = GUIDE_POSES[letter];
        const isDyn = info.type === 'dinamis';

        const opt = document.createElement('option');
        opt.value = letter;
        opt.textContent = `Huruf ${letter}`;
        selectEl.appendChild(opt);

        const card = document.createElement('button');
        card.type = 'button';
        card.dataset.letter = letter;
        card.className = 'guide-card-item text-left bg-slate-50/70 hover:bg-white border border-slate-200 rounded-xl p-2.5 transition flex flex-col items-center hover:shadow-sm';

        const topRow = document.createElement('div');
        topRow.className = 'flex items-center justify-between w-full mb-1';
        topRow.innerHTML = `
  <span class="w-6 h-6 rounded-md bg-slate-900 text-white text-xs font-bold flex items-center justify-center">${letter}</span>
  <span class="px-1.5 py-0.5 rounded text-[9px] font-semibold ${isDyn ? 'bg-amber-50 text-amber-800 border border-amber-200' : 'bg-emerald-50 text-emerald-800 border border-emerald-200'}">${isDyn ? 'Gerak' : 'Statis'}</span>
`;

        const canvasWrap = document.createElement('div');
        canvasWrap.className = 'w-full aspect-square bg-white rounded-lg border border-slate-100 flex items-center justify-center overflow-hidden';
        const c = document.createElement('canvas');
        c.width = 110;
        c.height = 110;
        c.className = 'w-full h-full';
        canvasWrap.appendChild(c);

        card.appendChild(topRow);
        card.appendChild(canvasWrap);

        card.addEventListener('click', () => {
            setActiveGuideLetter(letter);
        });

        grid.appendChild(card);
        renderHandGuideCanvas(c, letter);
    });
}

export function buildWordGuideGrid() {
    const grid = document.getElementById('wordGuideGrid');
    const selectW = document.getElementById('selectGuideWord');
    grid.innerHTML = '';
    selectW.innerHTML = '';

    ALL_WORDS.forEach(wordName => {
        const info = BISINDO_WORD_GUIDES[wordName];
        const opt = document.createElement('option');
        opt.value = wordName;
        opt.textContent = `${wordName} (${info.hands} Tangan)`;
        selectW.appendChild(opt);

        const matchCat =
            state.selectedWordCategory === 'ALL' ||
            (state.selectedWordCategory === 'PKG_1' && info.pkg === 1) ||
            (state.selectedWordCategory === 'PKG_2' && info.pkg === 2) ||
            (state.selectedWordCategory === 'PKG_3' && info.pkg === 3) ||
            (state.selectedWordCategory === 'PKG_4' && info.pkg === 4) ||
            info.cat === state.selectedWordCategory;

        if (!matchCat) return;

        const card = document.createElement('button');
        card.type = 'button';
        card.dataset.word = wordName;
        card.className = 'word-card-item text-left bg-slate-50/70 hover:bg-white border border-slate-200 rounded-xl p-3.5 transition flex flex-col justify-between hover:shadow-sm';

        card.innerHTML = `
  <div class="w-full">
    <div class="flex items-center justify-between gap-2 mb-1.5">
      <span class="text-sm font-semibold text-slate-900">${wordName}</span>
      <span class="px-2 py-0.5 rounded text-[10px] font-semibold ${info.hands >= 2 ? 'bg-sky-50 text-sky-800 border border-sky-200' : 'bg-emerald-50 text-emerald-800 border border-emerald-200'} shrink-0">${info.hands} Tangan</span>
    </div>
    <p class="text-xs text-slate-600 leading-relaxed text-justify">${info.desc}</p>
  </div>
  <div class="pt-2 mt-2 border-t border-slate-200/60 flex items-center justify-between w-full text-[11px] text-slate-500">
    <span>${info.cat} &bull; Paket ${info.pkg}</span>
    <span class="font-normal text-slate-500">Auto-Spasi</span>
  </div>
`;

        card.addEventListener('click', () => {
            setActiveGuideWord(wordName);
        });

        grid.appendChild(card);
    });
}

export function renderActiveScopeWordsList() {
    const listEl = document.getElementById('activeScopeWordsList');
    const subtitleEl = document.getElementById('activeScopeSubtitle');
    const badgeEl = document.getElementById('activeScopeCountBadge');
    const selectScopeEl = document.getElementById('selectWordScope');
    if (!listEl) return;

    if (selectScopeEl && subtitleEl) {
        subtitleEl.textContent = selectScopeEl.options[selectScopeEl.selectedIndex].text;
    }

    const activeWords = ALL_WORDS.filter(wordName => {
        const pkg = BISINDO_WORD_GUIDES[wordName].pkg;
        if (state.activeWordScope === 'PKG_1') return pkg === 1;
        if (state.activeWordScope === 'PKG_2') return pkg === 2;
        if (state.activeWordScope === 'PKG_12') return pkg === 1 || pkg === 2;
        if (state.activeWordScope === 'PKG_3') return pkg === 3;
        if (state.activeWordScope === 'PKG_4') return pkg === 4;
        return true;
    });

    if (badgeEl) {
        badgeEl.textContent = `${activeWords.length} Kata`;
    }

    listEl.innerHTML = '';
    activeWords.forEach((wordName, idx) => {
        const info = BISINDO_WORD_GUIDES[wordName];
        const isSelected = state.activeGuideWord === wordName;
        const item = document.createElement('button');
        item.type = 'button';
        item.className = isSelected
            ? 'w-full text-left px-2.5 py-1.5 rounded-lg bg-slate-900 text-white border border-slate-900 transition flex items-center justify-between'
            : 'w-full text-left px-2.5 py-1.5 rounded-lg bg-slate-50 hover:bg-slate-100 text-slate-800 border border-slate-200/80 transition flex items-center justify-between';

        const handBadgeClass = isSelected
            ? 'bg-slate-800 text-emerald-300 border border-slate-700'
            : (info.hands >= 2 ? 'bg-sky-50 text-sky-800 border border-sky-200' : 'bg-emerald-50 text-emerald-800 border border-emerald-200');

        item.innerHTML = `
  <div class="flex items-center justify-between gap-1.5 w-full">
    <span class="text-xs font-medium truncate">${idx + 1}. ${wordName}</span>
    <span class="px-1.5 py-0.5 rounded text-[9px] font-normal ${handBadgeClass} shrink-0">${info.hands}T</span>
  </div>
`;

        item.addEventListener('click', () => {
            setActiveGuideWord(wordName);
            renderActiveScopeWordsList();
        });

        listEl.appendChild(item);
    });
}

// Sentence builder (auto-space for BISINDO words, manual space for SIBI spelling)
export function formatDisplayWord(wordRaw) {
    if (!wordRaw) return '';
    return wordRaw
        .trim()
        .split(/\s+/)
        .map(w => w ? (w.charAt(0).toUpperCase() + w.slice(1).toLowerCase()) : '')
        .join(' ');
}

export function updateSentenceView() {
    const box = document.getElementById('translatedTextBox');
    const breakdownEl = document.getElementById('activeWordBreakdown');
    const countEl = document.getElementById('wordCountInfo');

    const displayWords = state.completedWords.map(formatDisplayWord);
    if (state.currentWord) {
        displayWords.push(formatDisplayWord(state.currentWord));
    }

    const fullDisplay = displayWords.join(' ');
    if (!fullDisplay) {
        box.innerHTML = '<span class="text-sm font-normal text-slate-400">Kalimat hasil terjemahan gerakan maupun ejaan alfabet akan tampil di sini...</span>';
        breakdownEl.textContent = '-';
        countEl.textContent = '0 kata';
        return;
    }

    box.textContent = fullDisplay;
    if (state.currentWord) {
        const lettersJoined = state.currentWord.split('').join(' · ');
        breakdownEl.textContent = `Ejaan Alfabet: ${lettersJoined} → "${formatDisplayWord(state.currentWord)}" (Spasi manual)`;
    } else {
        const lastW = state.completedWords[state.completedWords.length - 1] || '';
        const lastType = state.completedWordTypes[state.completedWordTypes.length - 1] || '';
        breakdownEl.textContent = lastW
            ? (lastType === 'motion_word'
                ? `Kata Gerakan "${formatDisplayWord(lastW)}" (+ Otomatis Spasi)`
                : `Kata Ejaan "${formatDisplayWord(lastW)}" selesai`)
            : '-';
    }

    countEl.textContent = `${displayWords.length} kata`;
}

export function appendLetterToCurrentWord(letter) {
    state.currentWord += letter;
    playLockTick();
    updateSentenceView();
}

export function appendMotionWordWithAutoSpace(wordPhrase) {
    if (!wordPhrase) return;
    if (state.currentWord) {
        state.completedWords.push(state.currentWord);
        state.completedWordTypes.push('alphabet');
        state.currentWord = '';
    }
    state.completedWords.push(wordPhrase);
    state.completedWordTypes.push('motion_word');
    state.currentWord = '';

    playSpaceSnapSound();
    updateSentenceView();

    const formatted = formatDisplayWord(wordPhrase);
    const indicator = document.getElementById('lastSpokenIndicator');
    if (indicator) {
        indicator.textContent = `Auto-Spasi: "${formatted}"`;
    }

    if (state.autoSpeakWord) {
        speakNaturalWordOrSentence(wordPhrase);
    }
}

export function triggerSpaceWithSnap() {
    playSpaceSnapSound();
    if (state.currentWord) {
        const finishedWord = formatDisplayWord(state.currentWord);
        state.completedWords.push(state.currentWord);
        state.completedWordTypes.push('alphabet');
        state.currentWord = '';
        updateSentenceView();
        const indicator = document.getElementById('lastSpokenIndicator');
        if (indicator) {
            indicator.textContent = `Spasi: "${finishedWord}"`;
        }
        return finishedWord;
    } else {
        updateSentenceView();
        return '';
    }
}

export function triggerSpeakOrRepeat() {
    if (state.currentWord) {
        state.completedWords.push(state.currentWord);
        state.completedWordTypes.push('alphabet');
        state.currentWord = '';
        updateSentenceView();
    }
    if (state.completedWords.length === 0) {
        showNotice('Belum ada kata di kotak kalimat untuk diucapkan.');
        return '';
    }
    const fullSentence = state.completedWords.join(' ');
    speakNaturalWordOrSentence(fullSentence);
    return fullSentence;
}

export function applyModeSelection(newMode) {
    // Keep Hybrid mode locked while under refinement
    const effectiveMode = newMode === 'hybrid' ? (state.appMode === 'alphabet' ? 'alphabet' : 'motion') : newMode;
    state.appMode = effectiveMode;
    resetMotionRecordingState();
    state.candidateLetter = null;

    const modes = [
        { id: 'btnModeAlphabet', key: 'alphabet', label: 'Mode 1: Fokus Alfabet (SIBI A–Z)' },
        { id: 'btnModeMotion', key: 'motion', label: 'Mode 2: Fokus Gerakan (2-Fase)' }
    ];

    modes.forEach(m => {
        const btn = document.getElementById(m.id);
        const dot = btn.querySelector('span:first-child');
        if (m.key === effectiveMode) {
            btn.className = 'mode-tab-btn px-4 py-2.5 rounded-xl text-xs sm:text-sm font-semibold bg-slate-900 text-white shadow-sm transition flex items-center justify-center gap-2';
            dot.className = 'w-2 h-2 rounded-full bg-emerald-400';
            document.getElementById('handStatusBadge').textContent = m.label;
        } else {
            btn.className = 'mode-tab-btn px-4 py-2.5 rounded-xl text-xs sm:text-sm font-semibold bg-slate-100/80 hover:bg-slate-200/80 text-slate-700 transition flex items-center justify-center gap-2';
            dot.className = 'w-2 h-2 rounded-full bg-slate-400';
        }
    });

    if (onModeChangeHook) {
        onModeChangeHook(effectiveMode);
    }
}

export function toggleMotionAlphabetModeViaCamera() {
    const targetMode = state.appMode === 'alphabet' ? 'motion' : 'alphabet';
    applyModeSelection(targetMode);
    playModeSwitchSound(targetMode === 'alphabet');

    if (targetMode === 'alphabet') {
        setActiveGuideLetter(state.activeGuideLetter);
        document.getElementById('tabPanelAlphabet').classList.remove('hidden');
        document.getElementById('tabPanelWords').classList.add('hidden');
        document.getElementById('btnTabAlphabet').className = 'px-4 py-2 rounded-xl text-xs font-semibold bg-slate-900 text-white transition';
        document.getElementById('btnTabWords').className = 'px-4 py-2 rounded-xl text-xs font-semibold bg-slate-100 hover:bg-slate-200 text-slate-700 transition';
        showNotice('Shortcut Kamera: Berpindah ke Mode 1 — Fokus Alfabet SIBI (A–Z). Tombol atas ikut diperbarui!');
    } else {
        setActiveGuideWord(state.activeGuideWord);
        document.getElementById('tabPanelWords').classList.remove('hidden');
        document.getElementById('tabPanelAlphabet').classList.add('hidden');
        document.getElementById('btnTabWords').className = 'px-4 py-2 rounded-xl text-xs font-semibold bg-slate-900 text-white transition';
        document.getElementById('btnTabAlphabet').className = 'px-4 py-2 rounded-xl text-xs font-semibold bg-slate-100 hover:bg-slate-200 text-slate-700 transition';
        showNotice('Shortcut Kamera: Berpindah ke Mode 2 — Fokus Gerakan Kata BISINDO. Tombol atas ikut diperbarui!');
    }
    return targetMode;
}

// Toast status notice helper
let noticeTimer = null;
export function showNotice(message) {
    const el = document.getElementById('statusNotice');
    document.getElementById('statusNoticeText').textContent = message;
    el.classList.remove('hidden');
    if (noticeTimer) clearTimeout(noticeTimer);
    noticeTimer = setTimeout(() => {
        el.classList.add('hidden');
    }, 3800);
}

import { state, resetMotionRecordingState } from './config.js';
import { loadAllModels } from './modelLoader.js';
import { initCameraElements, startCamera, stopCamera } from './cameraMediaPipe.js';
import {
    buildGuideGrid,
    buildWordGuideGrid,
    setActiveGuideLetter,
    setActiveGuideWord,
    renderActiveScopeWordsList,
    applyModeSelection,
    triggerSpeakOrRepeat,
    triggerSpaceWithSnap,
    updateSentenceView,
    showNotice
} from './uiSpeech.js';

window.addEventListener('DOMContentLoaded', async () => {
    initCameraElements();

    document.getElementById('btnToggleManual').addEventListener('click', () => {
        document.getElementById('manualBanner').classList.toggle('hidden');
    });
    document.getElementById('btnCloseManual').addEventListener('click', () => {
        document.getElementById('manualBanner').classList.add('hidden');
    });

    document.getElementById('btnModeAlphabet').addEventListener('click', () => {
        applyModeSelection('alphabet');
        setActiveGuideLetter(state.activeGuideLetter);
        showNotice('Fokus Alfabet SIBI (A–Z) aktif: Murni mendeteksi objek 1 tangan dengan spasi manual.');
    });

    document.getElementById('btnModeMotion').addEventListener('click', () => {
        applyModeSelection('motion');
        setActiveGuideWord(state.activeGuideWord);
        showNotice('Fokus Gerakan BISINDO (2-Fase) aktif: Merekam gerakan saat bergerak (Biru) dan baru mengeluarkan kata saat tangan berhenti sejenak di akhir gerakan (Hijau).');
    });

    const hybridInfoPopover = document.getElementById('hybridInfoPopover');
    const btnHybridInfo = document.getElementById('btnHybridInfo');

    function setHybridInfoOpen(isOpen) {
        if (!hybridInfoPopover || !btnHybridInfo) return;
        hybridInfoPopover.classList.toggle('hidden', !isOpen);
        btnHybridInfo.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
    }

    document.getElementById('btnModeHybrid').addEventListener('click', (e) => {
        e.stopPropagation();
        setHybridInfoOpen(true);
        showNotice('Mode Campuran (Hybrid) sedang dalam tahap perbaikan. Mode 1 (Alfabet SIBI) dan Mode 2 (Gerakan BISINDO) sudah berjalan dengan baik.');
    });

    if (btnHybridInfo && hybridInfoPopover) {
        btnHybridInfo.addEventListener('click', (e) => {
            e.stopPropagation();
            const willOpen = hybridInfoPopover.classList.contains('hidden');
            setHybridInfoOpen(willOpen);
        });
        hybridInfoPopover.addEventListener('click', (e) => {
            e.stopPropagation();
        });
        document.addEventListener('click', () => {
            setHybridInfoOpen(false);
        });
    }

    document.getElementById('selectWordScope').addEventListener('change', (e) => {
        state.activeWordScope = e.target.value;
        resetMotionRecordingState();
        renderActiveScopeWordsList();
        const label = e.target.options[e.target.selectedIndex].text;
        showNotice(`Cakupan deteksi kata diatur ke: ${label}`);
    });

    document.getElementById('selectGuideLetter').addEventListener('change', (e) => {
        setActiveGuideLetter(e.target.value);
    });
    document.getElementById('selectGuideWord').addEventListener('change', (e) => {
        setActiveGuideWord(e.target.value);
    });

    document.getElementById('btnTabAlphabet').addEventListener('click', () => {
        document.getElementById('tabPanelAlphabet').classList.remove('hidden');
        document.getElementById('tabPanelWords').classList.add('hidden');
        document.getElementById('btnTabAlphabet').className = 'px-4 py-2 rounded-xl text-xs font-semibold bg-slate-900 text-white transition';
        document.getElementById('btnTabWords').className = 'px-4 py-2 rounded-xl text-xs font-semibold bg-slate-100 hover:bg-slate-200 text-slate-700 transition';
    });

    document.getElementById('btnTabWords').addEventListener('click', () => {
        document.getElementById('tabPanelWords').classList.remove('hidden');
        document.getElementById('tabPanelAlphabet').classList.add('hidden');
        document.getElementById('btnTabWords').className = 'px-4 py-2 rounded-xl text-xs font-semibold bg-slate-900 text-white transition';
        document.getElementById('btnTabAlphabet').className = 'px-4 py-2 rounded-xl text-xs font-semibold bg-slate-100 hover:bg-slate-200 text-slate-700 transition';
    });

    document.querySelectorAll('.word-cat-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            state.selectedWordCategory = btn.dataset.cat || 'ALL';
            document.querySelectorAll('.word-cat-btn').forEach(b => {
                b.className = (b === btn)
                    ? 'word-cat-btn px-3 py-1 rounded-lg font-semibold bg-slate-900 text-white'
                    : 'word-cat-btn px-3 py-1 rounded-lg font-medium bg-white text-slate-700 border border-slate-200 hover:bg-slate-100';
            });
            const pkgSel = document.getElementById('selectGuidePackageFilter');
            if (pkgSel) {
                pkgSel.className = 'px-2.5 py-1 rounded-lg border border-slate-300 text-xs font-medium bg-white text-slate-700 cursor-pointer';
            }
            buildWordGuideGrid();
        });
    });

    const guidePkgSelect = document.getElementById('selectGuidePackageFilter');
    if (guidePkgSelect) {
        guidePkgSelect.addEventListener('change', (e) => {
            state.selectedWordCategory = e.target.value;
            document.querySelectorAll('.word-cat-btn').forEach(b => {
                b.className = 'word-cat-btn px-3 py-1 rounded-lg font-medium bg-white text-slate-700 border border-slate-200 hover:bg-slate-100';
            });
            guidePkgSelect.className = 'px-2.5 py-1 rounded-lg border border-slate-900 text-xs font-medium bg-slate-900 text-white cursor-pointer';
            buildWordGuideGrid();
        });
    }

    document.getElementById('btnToggleCamera').addEventListener('click', () => {
        if (state.cameraRunning) stopCamera();
        else startCamera();
    });

    document.getElementById('btnStartOverlay').addEventListener('click', () => {
        startCamera();
    });

    document.getElementById('btnMirror').addEventListener('click', (e) => {
        state.mirror = !state.mirror;
        e.currentTarget.textContent = `Cermin: ${state.mirror ? 'Aktif' : 'Nonaktif'}`;
    });

    document.getElementById('btnSpeakSentence').addEventListener('click', () => {
        triggerSpeakOrRepeat();
    });

    document.getElementById('btnFinishWord').addEventListener('click', () => {
        triggerSpaceWithSnap();
    });

    document.getElementById('btnBackspace').addEventListener('click', () => {
        if (state.currentWord.length > 0) {
            state.currentWord = state.currentWord.slice(0, -1);
        } else if (state.completedWords.length > 0) {
            const lastW = state.completedWords.pop();
            const lastType = state.completedWordTypes.pop();
            if (lastType === 'alphabet' && lastW.length > 1) {
                state.currentWord = lastW.slice(0, -1);
            }
        }
        updateSentenceView();
    });

    document.getElementById('btnClear').addEventListener('click', () => {
        state.completedWords = [];
        state.completedWordTypes = [];
        state.currentWord = '';
        updateSentenceView();
        document.getElementById('lastSpokenIndicator').textContent = 'Siap';
    });

    document.getElementById('holdDurationInput').addEventListener('input', (e) => {
        state.holdTargetSec = parseFloat(e.target.value);
        document.getElementById('holdDurationValue').textContent = `${state.holdTargetSec.toFixed(1)} dtk`;
    });

    document.getElementById('motionSettleInput').addEventListener('input', (e) => {
        state.motionSettleTargetSec = parseFloat(e.target.value);
        document.getElementById('motionSettleValue').textContent = `${state.motionSettleTargetSec.toFixed(2)} dtk`;
    });

    document.getElementById('autoSpeakWordCheckbox').addEventListener('change', (e) => {
        state.autoSpeakWord = e.target.checked;
    });

    const loaded = await loadAllModels();
    if (!loaded) return;

    buildGuideGrid();
    buildWordGuideGrid();
    setActiveGuideWord('Apa');
    renderActiveScopeWordsList();
    applyModeSelection('motion');
});

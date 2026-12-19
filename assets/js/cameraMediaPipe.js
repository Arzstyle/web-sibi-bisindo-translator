import {
    HAND_CONNECTIONS,
    SPACE_CORNER_ZONE,
    MODE_SWITCH_ZONE,
    VOICE_CORNER_ZONE,
    state,
    modelsReady,
    modelLoadError,
    resetMotionRecordingState
} from './config.js';
import { classifyStaticSIBI, detectDynamicJorZ } from './sibiEngine.js';
import {
    extractFrameFeatures126,
    evaluateCompleteMotionGesture,
    computeHandMotionVelocity
} from './bisindoEngine.js';
import {
    formatDisplayWord,
    appendLetterToCurrentWord,
    appendMotionWordWithAutoSpace,
    triggerSpaceWithSnap,
    triggerSpeakOrRepeat,
    toggleMotionAlphabetModeViaCamera,
    showNotice,
    registerModeChangeHook
} from './uiSpeech.js';

// Camera stream, MediaPipe Hands pipeline, HUD overlays, and frame dispatcher
let videoEl = null;
let canvasEl = null;
let ctx = null;
let handsDetector = null;
let rafId = null;

export function initCameraElements() {
    videoEl = document.getElementById('webcamVideo');
    canvasEl = document.getElementById('visionCanvas');
    ctx = canvasEl ? canvasEl.getContext('2d') : null;
}

registerModeChangeHook((newMode) => {
    if (handsDetector) {
        handsDetector.setOptions({
            maxNumHands: newMode === 'alphabet' ? 1 : 2,
            modelComplexity: 1,
            minDetectionConfidence: 0.62,
            minTrackingConfidence: 0.58
        });
    }
});

export function drawHandLandmarks(points, trailPoints, strokeColor = '#10b981') {
    if (trailPoints && trailPoints.length >= 2) {
        ctx.save();
        ctx.strokeStyle = '#f59e0b';
        ctx.lineWidth = 4;
        ctx.lineCap = 'round';
        ctx.beginPath();
        trailPoints.forEach((pt, idx) => {
            const px = pt.x * canvasEl.width;
            const py = pt.y * canvasEl.height;
            if (idx === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
        });
        ctx.stroke();
        ctx.restore();
    }

    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 2.8;
    ctx.lineCap = 'round';

    for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
        ctx.beginPath();
        ctx.moveTo(points[startIdx].x, points[startIdx].y);
        ctx.lineTo(points[endIdx].x, points[endIdx].y);
        ctx.stroke();
    }

    for (let i = 0; i < points.length; i++) {
        ctx.beginPath();
        ctx.arc(points[i].x, points[i].y, i === 0 ? 5 : 3.6, 0, Math.PI * 2);
        ctx.fillStyle = '#dc2626';
        ctx.fill();
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.1;
        ctx.stroke();
    }
}

export function drawMotionFocusOverlay(handsList, trailL, trailR, isSettlingPhase) {
    const w = canvasEl.width;
    const h = canvasEl.height;

    function drawSmoothTrail(trail, colorHex) {
        if (!trail || trail.length < 2) return;
        ctx.save();
        ctx.strokeStyle = colorHex;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        for (let i = 1; i < trail.length; i++) {
            const alpha = 0.25 + 0.75 * (i / trail.length);
            ctx.globalAlpha = alpha;
            ctx.lineWidth = 2.5 + 5.5 * (i / trail.length);
            ctx.beginPath();
            ctx.moveTo(trail[i - 1].x * w, trail[i - 1].y * h);
            ctx.lineTo(trail[i].x * w, trail[i].y * h);
            ctx.stroke();
        }
        ctx.restore();
    }

    drawSmoothTrail(trailL, '#10b981');
    drawSmoothTrail(trailR, '#38bdf8');

    handsList.slice(0, 2).forEach((hand, idx) => {
        const pts2D = hand.map(p => ({ x: p.x * w, y: p.y * h }));
        const col = isSettlingPhase ? '#10b981' : (idx === 0 ? '#38bdf8' : '#818cf8');

        ctx.save();
        ctx.strokeStyle = col;
        ctx.lineWidth = 2.2;
        ctx.globalAlpha = 0.85;
        for (const [s, e] of HAND_CONNECTIONS) {
            ctx.beginPath();
            ctx.moveTo(pts2D[s].x, pts2D[s].y);
            ctx.lineTo(pts2D[e].x, pts2D[e].y);
            ctx.stroke();
        }
        ctx.restore();
    });
}

export function getFingertipInSpaceCorner(lms) {
    if (!lms || lms.length < 21) return null;
    const tipIndices = [8, 12, 4, 16, 20];
    for (const idx of tipIndices) {
        const pt = lms[idx];
        if (pt.x <= SPACE_CORNER_ZONE.xMax && pt.y <= SPACE_CORNER_ZONE.yMax) {
            return { index: idx, x: pt.x, y: pt.y };
        }
    }
    return null;
}

export function getFingertipInModeSwitchZone(lms) {
    if (!lms || lms.length < 21) return null;
    const tipIndices = [8, 12, 4];
    for (const idx of tipIndices) {
        const pt = lms[idx];
        if (pt.x >= MODE_SWITCH_ZONE.xMin && pt.x <= MODE_SWITCH_ZONE.xMax && pt.y <= MODE_SWITCH_ZONE.yMax) {
            return { index: idx, x: pt.x, y: pt.y };
        }
    }
    return null;
}

export function getFingertipInVoiceCorner(lms) {
    if (!lms || lms.length < 21) return null;
    const tipIndices = [8, 12, 4, 16, 20];
    for (const idx of tipIndices) {
        const pt = lms[idx];
        if (pt.x >= VOICE_CORNER_ZONE.xMin && pt.y <= VOICE_CORNER_ZONE.yMax) {
            return { index: idx, x: pt.x, y: pt.y };
        }
    }
    return null;
}

export function drawShortcutHUD(spaceCornerPct, voiceCornerPct, nowMs, modeSwitchPct = 0) {
    const w = canvasEl.width;
    const h = canvasEl.height;
    const pad = 6;
    const boxH = Math.round(SPACE_CORNER_ZONE.yMax * h) - pad * 2;

    ctx.save();

    // Top-left: Space shortcut
    const sBoxX = pad;
    const sBoxY = pad;
    const sBoxW = Math.round(SPACE_CORNER_ZONE.xMax * w) - pad * 2;
    const isSpaceActive = spaceCornerPct > 0;
    ctx.fillStyle = isSpaceActive ? 'rgba(5, 150, 105, 0.88)' : 'rgba(15, 23, 42, 0.58)';
    ctx.strokeStyle = isSpaceActive ? '#34d399' : 'rgba(255, 255, 255, 0.32)';
    ctx.lineWidth = isSpaceActive ? 2.0 : 1.1;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(sBoxX, sBoxY, sBoxW, boxH, 8);
    else ctx.rect(sBoxX, sBoxY, sBoxW, boxH);
    ctx.fill();
    ctx.stroke();

    if (spaceCornerPct > 0) {
        const fillW = Math.round((sBoxW - 10) * (spaceCornerPct / 100));
        ctx.fillStyle = '#34d399';
        ctx.fillRect(sBoxX + 5, sBoxY + boxH - 6, fillW, 3.5);
    }
    ctx.fillStyle = '#ffffff';
    ctx.font = '600 12px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(
        spaceCornerPct > 0 ? `Spasi ${spaceCornerPct}%` : 'Spasi',
        sBoxX + sBoxW / 2,
        sBoxY + boxH / 2 - (isSpaceActive ? 2 : 0)
    );

    // Top-center: Mode switch shortcut
    const mBoxX = Math.round(MODE_SWITCH_ZONE.xMin * w);
    const mBoxY = pad;
    const mBoxW = Math.round((MODE_SWITCH_ZONE.xMax - MODE_SWITCH_ZONE.xMin) * w);
    const isModeActive = modeSwitchPct > 0;
    const isCurrentlyAlphabet = state.appMode === 'alphabet';
    ctx.fillStyle = isModeActive
        ? 'rgba(124, 58, 237, 0.90)'
        : (isCurrentlyAlphabet ? 'rgba(6, 95, 70, 0.72)' : 'rgba(30, 58, 138, 0.72)');
    ctx.strokeStyle = isModeActive ? '#c4b5fd' : (isCurrentlyAlphabet ? '#34d399' : '#38bdf8');
    ctx.lineWidth = isModeActive ? 2.0 : 1.2;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(mBoxX, mBoxY, mBoxW, boxH, 8);
    else ctx.rect(mBoxX, mBoxY, mBoxW, boxH);
    ctx.fill();
    ctx.stroke();

    if (modeSwitchPct > 0) {
        const fillW = Math.round((mBoxW - 10) * (modeSwitchPct / 100));
        ctx.fillStyle = '#c4b5fd';
        ctx.fillRect(mBoxX + 5, mBoxY + boxH - 6, fillW, 3.5);
    }
    ctx.fillStyle = '#ffffff';
    ctx.font = isModeActive ? '600 10.5px Inter, sans-serif' : '600 11.5px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(
        modeSwitchPct > 0
            ? (isCurrentlyAlphabet ? `Mode Gerak BISINDO (${modeSwitchPct}%)` : `Mode Alfabet SIBI (${modeSwitchPct}%)`)
            : (isCurrentlyAlphabet ? 'Mode Alfabet SIBI' : 'Mode Gerak BISINDO'),
        mBoxX + mBoxW / 2,
        mBoxY + boxH / 2 - (isModeActive ? 2 : 0)
    );

    // Top-right: Speak shortcut
    const vX = Math.round(VOICE_CORNER_ZONE.xMin * w);
    const vBoxX = vX + pad;
    const vBoxY = pad;
    const vBoxW = (w - vX) - pad * 2;
    const isVoiceActive = voiceCornerPct > 0;
    ctx.fillStyle = isVoiceActive ? 'rgba(2, 132, 199, 0.88)' : 'rgba(15, 23, 42, 0.58)';
    ctx.strokeStyle = isVoiceActive ? '#38bdf8' : 'rgba(255, 255, 255, 0.32)';
    ctx.lineWidth = isVoiceActive ? 2.0 : 1.1;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(vBoxX, vBoxY, vBoxW, boxH, 8);
    else ctx.rect(vBoxX, vBoxY, vBoxW, boxH);
    ctx.fill();
    ctx.stroke();

    if (voiceCornerPct > 0) {
        const fillW = Math.round((vBoxW - 10) * (voiceCornerPct / 100));
        ctx.fillStyle = '#38bdf8';
        ctx.fillRect(vBoxX + 5, vBoxY + boxH - 6, fillW, 3.5);
    }
    ctx.fillStyle = '#ffffff';
    ctx.font = '600 12px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(
        voiceCornerPct > 0 ? `Suara ${voiceCornerPct}%` : 'Suara',
        vBoxX + vBoxW / 2,
        vBoxY + boxH / 2 - (isVoiceActive ? 2 : 0)
    );

    ctx.textBaseline = 'alphabetic';

    if (nowMs - state.lastShortcutFlashMs < 1200 && state.lastShortcutLabel) {
        const pillW = 280;
        const pillH = 28;
        const pillX = Math.round((w - pillW) / 2);
        const pillY = boxH + pad * 2 + 4;
        ctx.fillStyle = 'rgba(15, 23, 42, 0.92)';
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        if (ctx.roundRect) ctx.roundRect(pillX, pillY, pillW, pillH, 7);
        else ctx.rect(pillX, pillY, pillW, pillH);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 10.5px Inter, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(state.lastShortcutLabel, pillX + pillW / 2, pillY + 18);
    }

    ctx.restore();
}

export function onVisionResults(results) {
    if (!state.cameraRunning) return;

    ctx.save();
    ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
    if (state.mirror) {
        ctx.translate(canvasEl.width, 0);
        ctx.scale(-1, 1);
    }
    ctx.drawImage(results.image, 0, 0, canvasEl.width, canvasEl.height);
    ctx.restore();

    const now = performance.now();
    const rawHandsUnfiltered = results.multiHandLandmarks || [];
    // Geometric anti-face filter to reject false detections on facial contours
    const rawHands = rawHandsUnfiltered.filter((h, idx) => {
        if (!h || h.length < 21) return false;
        let minX = 1, maxX = 0, minY = 1, maxY = 0;
        for (let i = 0; i < 21; i++) {
            if (h[i].x < minX) minX = h[i].x;
            if (h[i].x > maxX) maxX = h[i].x;
            if (h[i].y < minY) minY = h[i].y;
            if (h[i].y > maxY) maxY = h[i].y;
        }
        const spanW = maxX - minX;
        const spanH = maxY - minY;
        const boxSpan = Math.max(spanW, spanH);
        const palmLen = Math.hypot(h[9].x - h[0].x, h[9].y - h[0].y);
        // Reject out-of-range hand bounding boxes or tiny palm spans
        if (boxSpan < 0.055 || boxSpan > 0.68 || palmLen < 0.032) return false;
        // Reject small secondary hand detections inside the central-upper face zone
        const cx = 0.5 * (minX + maxX);
        const cy = 0.5 * (minY + maxY);
        if (idx >= 1 && cx > 0.34 && cx < 0.66 && cy > 0.12 && cy < 0.44 && boxSpan < 0.13) {
            return false;
        }
        return true;
    });

    if (now - state.lastSmoothMs > 300) {
        state.smoothedHands = [null, null];
    }
    state.lastSmoothMs = now;

    let currentHands = rawHands.map((h, hIdx) => {
        const rawMapped = h.map(pt => ({
            x: state.mirror ? 1.0 - pt.x : pt.x,
            y: pt.y,
            z: pt.z || 0
        }));
        const slot = hIdx < 2 ? hIdx : 0;
        const prev = state.smoothedHands[slot];
        if (!prev || prev.length !== 21) {
            state.smoothedHands[slot] = rawMapped;
            return rawMapped;
        }
        const stabilized = rawMapped.map((pt, i) => {
            const dx = pt.x - prev[i].x;
            const dy = pt.y - prev[i].y;
            const dz = pt.z - prev[i].z;
            const dist = Math.hypot(dx, dy);
            const alpha = Math.min(0.88, Math.max(0.24, (dist - 0.003) / 0.042));
            return {
                x: prev[i].x + alpha * dx,
                y: prev[i].y + alpha * dy,
                z: prev[i].z + alpha * dz
            };
        });
        state.smoothedHands[slot] = stabilized;
        return stabilized;
    });

    if (currentHands.length > 0) {
        if (now - state.lastHandDetectedMs > 450) {
            state.handEntryStartMs = now;
        }
        state.lastHandDetectedMs = now;
        state.lastValidHands = currentHands;
        state.lastValidHandsMs = now;
    } else if (state.isRecordingMotion && (now - state.lastValidHandsMs <= 320) && state.lastValidHands.length > 0) {
        currentHands = state.lastValidHands;
    }

    if (currentHands.length > 0) {
        // 1. Check top-bar touch shortcuts (Space, Mode Switch, Speak)
        let spaceTouch = null;
        let modeTouch = null;
        let voiceTouch = null;
        for (const hLms of currentHands) {
            if (!spaceTouch) spaceTouch = getFingertipInSpaceCorner(hLms);
            if (!modeTouch) modeTouch = getFingertipInModeSwitchZone(hLms);
            if (!voiceTouch) voiceTouch = getFingertipInVoiceCorner(hLms);
        }

        if (modeTouch) {
            currentHands.forEach((hLms, idx) => {
                const pts2D = hLms.map(p => ({ x: p.x * canvasEl.width, y: p.y * canvasEl.height }));
                drawHandLandmarks(pts2D, [], idx === 0 ? '#a855f7' : '#38bdf8');
            });
            resetMotionRecordingState();
            state.candidateLetter = null;
            state.candidateStartMs = now;
            state.spaceCornerTouchStartMs = 0;
            state.voiceCornerTouchStartMs = 0;

            if (now > state.shortcutCooldownMs) {
                if (state.modeCornerTouchStartMs === 0) state.modeCornerTouchStartMs = now;
                const touchMs = now - state.modeCornerTouchStartMs;
                const pct = Math.min(100, Math.round((touchMs / 400) * 100));
                drawShortcutHUD(0, 0, now, pct);

                const nextModeName = state.appMode === 'alphabet' ? 'GERAK' : 'ALFABET';
                document.getElementById('detectedLetterBox').textContent = nextModeName;
                document.getElementById('detectedSourceBadge').textContent = 'Shortcut Tengah Atas';
                document.getElementById('holdProgressBar').className = 'h-full bg-purple-600 transition-all duration-75';
                document.getElementById('holdProgressBar').style.width = `${pct}%`;
                document.getElementById('holdPercentLabel').textContent = `${pct}%`;
                document.getElementById('holdStatusLabel').textContent =
                    `Menyentuh Kotak Tengah Atas... Pindah ke Mode ${state.appMode === 'alphabet' ? 'Fokus Gerakan BISINDO' : 'Fokus Alfabet SIBI'}`;

                if (touchMs >= 400) {
                    const switchedTo = toggleMotionAlphabetModeViaCamera();
                    state.shortcutCooldownMs = now + 1150;
                    state.modeCornerTouchStartMs = 0;
                    state.lastShortcutLabel = switchedTo === 'alphabet'
                        ? 'MODE AKTIF: FOKUS ALFABET SIBI'
                        : 'MODE AKTIF: FOKUS GERAKAN BISINDO';
                    state.lastShortcutFlashMs = now;
                    document.getElementById('holdProgressBar').style.width = '100%';
                    document.getElementById('holdPercentLabel').textContent = 'Berpindah!';
                }
            } else {
                drawShortcutHUD(0, 0, now, 100);
            }
            return;
        } else {
            state.modeCornerTouchStartMs = 0;
        }

        if (spaceTouch) {
            currentHands.forEach((hLms, idx) => {
                const pts2D = hLms.map(p => ({ x: p.x * canvasEl.width, y: p.y * canvasEl.height }));
                drawHandLandmarks(pts2D, [], idx === 0 ? '#10b981' : '#38bdf8');
            });
            resetMotionRecordingState();
            state.candidateLetter = null;
            state.candidateStartMs = now;
            state.voiceCornerTouchStartMs = 0;

            if (now > state.shortcutCooldownMs) {
                if (state.spaceCornerTouchStartMs === 0) state.spaceCornerTouchStartMs = now;
                const touchMs = now - state.spaceCornerTouchStartMs;
                const pct = Math.min(100, Math.round((touchMs / 400) * 100));
                drawShortcutHUD(pct, 0, now);

                document.getElementById('detectedLetterBox').textContent = 'SPASI';
                document.getElementById('detectedSourceBadge').textContent = 'Shortcut Kiri Atas';
                document.getElementById('holdProgressBar').style.width = `${pct}%`;
                document.getElementById('holdPercentLabel').textContent = `${pct}%`;
                document.getElementById('holdStatusLabel').textContent = 'Menyentuh Sudut Kiri Atas... Spasi (Bunyi Jentik)';

                if (touchMs >= 400) {
                    const finishedWord = triggerSpaceWithSnap();
                    state.shortcutCooldownMs = now + 1100;
                    state.spaceCornerTouchStartMs = 0;
                    state.lastShortcutLabel = finishedWord ? `SPASI: "${finishedWord}"` : 'SPASI (Jentik)';
                    state.lastShortcutFlashMs = now;
                    document.getElementById('holdProgressBar').style.width = '100%';
                    document.getElementById('holdPercentLabel').textContent = 'Jentik!';
                }
            } else {
                drawShortcutHUD(100, 0, now);
            }
            return;
        } else {
            state.spaceCornerTouchStartMs = 0;
        }

        if (voiceTouch) {
            currentHands.forEach((hLms, idx) => {
                const pts2D = hLms.map(p => ({ x: p.x * canvasEl.width, y: p.y * canvasEl.height }));
                drawHandLandmarks(pts2D, [], idx === 0 ? '#10b981' : '#38bdf8');
            });
            resetMotionRecordingState();
            state.candidateLetter = null;
            state.candidateStartMs = now;

            if (now > state.shortcutCooldownMs) {
                if (state.voiceCornerTouchStartMs === 0) state.voiceCornerTouchStartMs = now;
                const touchMs = now - state.voiceCornerTouchStartMs;
                const pct = Math.min(100, Math.round((touchMs / 400) * 100));
                drawShortcutHUD(0, pct, now);

                document.getElementById('detectedLetterBox').textContent = 'SUARA';
                document.getElementById('detectedSourceBadge').textContent = 'Shortcut Kanan Atas';
                document.getElementById('holdProgressBar').style.width = `${pct}%`;
                document.getElementById('holdPercentLabel').textContent = `${pct}%`;
                document.getElementById('holdStatusLabel').textContent = 'Menyentuh Sudut Kanan Atas... Mengucapkan Kalimat';

                if (touchMs >= 400) {
                    const spokenSentence = triggerSpeakOrRepeat();
                    state.shortcutCooldownMs = now + 1200;
                    state.voiceCornerTouchStartMs = 0;
                    state.lastShortcutLabel = spokenSentence ? `SUARA: "${formatDisplayWord(spokenSentence)}"` : 'SUARA';
                    state.lastShortcutFlashMs = now;
                    document.getElementById('holdProgressBar').style.width = '100%';
                    document.getElementById('holdPercentLabel').textContent = 'Dibaca!';
                }
            } else {
                drawShortcutHUD(0, 100, now);
            }
            return;
        } else {
            state.voiceCornerTouchStartMs = 0;
        }

        drawShortcutHUD(0, 0, now);

        const rawVel = computeHandMotionVelocity(currentHands, state.prevHandsForVelocity);
        state.prevHandsForVelocity = currentHands;
        state.smoothedVelocity = 0.50 * state.smoothedVelocity + 0.50 * rawVel;

        const velBadge = document.getElementById('motionEnergyBadge');
        if (state.smoothedVelocity >= state.motionStartThreshold) {
            velBadge.textContent = 'Fase 1: Sedang Bergerak';
            velBadge.className = 'px-2.5 py-0.5 rounded-md text-[11px] font-semibold bg-sky-100 text-sky-900 border border-sky-200';
        } else {
            velBadge.textContent = 'Status: Stabil / Diam';
            velBadge.className = 'px-2.5 py-0.5 rounded-md text-[11px] font-medium bg-slate-100 text-slate-600 border border-slate-200';
        }

        const shouldRunMotionEngine =
            state.appMode === 'motion' ||
            (state.appMode === 'hybrid' && (currentHands.length >= 2 || state.isRecordingMotion));

        // 2. BISINDO 2-phase motion engine (record movement -> settle -> lock word)
        if (shouldRunMotionEngine) {
            state.candidateLetter = null;
            state.jArmed = false;
            state.zArmed = false;

            const sortedH = [...currentHands].sort((a, b) => a[0].x - b[0].x);
            if (sortedH[0]) {
                state.wristTrailLeft.push({
                    x: (sortedH[0][0].x + sortedH[0][9].x) / 2,
                    y: (sortedH[0][0].y + sortedH[0][9].y) / 2,
                    t: now
                });
            }
            if (sortedH[1]) {
                state.wristTrailRight.push({
                    x: (sortedH[1][0].x + sortedH[1][9].x) / 2,
                    y: (sortedH[1][0].y + sortedH[1][9].y) / 2,
                    t: now
                });
            }
            state.wristTrailLeft = state.wristTrailLeft.filter(p => now - p.t <= 1200);
            state.wristTrailRight = state.wristTrailRight.filter(p => now - p.t <= 1200);

            const isSettling = state.isRecordingMotion && (state.smoothedVelocity < state.motionSettleThreshold);
            drawMotionFocusOverlay(sortedH, state.wristTrailLeft, state.wristTrailRight, isSettling);

            // Cooldown after locking a word (1.4s)
            if (now - state.lastWordLockMs < 1400) {
                const lastW = state.completedWords[state.completedWords.length - 1] || '';
                document.getElementById('holdProgressBar').className = 'h-full bg-emerald-600 transition-all duration-75';
                document.getElementById('holdProgressBar').style.width = '100%';
                document.getElementById('holdPercentLabel').textContent = 'Terkunci';
                document.getElementById('holdStatusLabel').textContent =
                    `Kata "${formatDisplayWord(lastW)}" selesai (+ Otomatis Spasi). Jeda tenang sebelum gerakan berikutnya...`;
                resetMotionRecordingState();
                return;
            }

            // Ignore initial 200ms after hand enters frame
            if (now - state.handEntryStartMs < 200) {
                document.getElementById('holdProgressBar').style.width = '0%';
                document.getElementById('holdPercentLabel').textContent = 'Siap';
                document.getElementById('holdStatusLabel').textContent = 'Menstabilkan posisi awal tangan di kamera...';
                return;
            }

            // Idle phase: wait for active motion to begin
            if (!state.isRecordingMotion) {
                if (state.smoothedVelocity >= state.motionStartThreshold) {
                    state.isRecordingMotion = true;
                    state.motionStartMs = now;
                    state.lastActiveMotionMs = now;
                    state.motionFrames = [];
                    state.totalPathDisplacement = 0;
                    state.recentWordPredictions = [];
                } else {
                    document.getElementById('detectedSourceBadge').textContent = 'Siap Merekam Gerak';
                    document.getElementById('detectedSourceBadge').className = 'px-2 py-0.5 rounded-md text-[10px] font-semibold bg-slate-100 text-slate-700';
                    document.getElementById('detectionModeLabel').textContent = 'Mulailah peragaan gerakan kata sampai selesai';
                    document.getElementById('holdProgressBar').style.width = '0%';
                    document.getElementById('holdPercentLabel').textContent = 'Siap';
                    document.getElementById('holdStatusLabel').textContent =
                        'Tangan terdeteksi stabil. Gerakkan tangan Anda untuk mulai merekam pola kata BISINDO...';
                    return;
                }
            }

            const fMotionNorm = extractFrameFeatures126(currentHands, false, true);
            const fMotionFlip = extractFrameFeatures126(currentHands, true, true);
            const fPoseNorm = extractFrameFeatures126(currentHands, false, false);
            const fPoseFlip = extractFrameFeatures126(currentHands, true, false);
            const frameObj = {
                fMotionNorm,
                fMotionFlip,
                fPoseNorm,
                fPoseFlip,
                handCount: currentHands.length,
                t: now
            };

            // Record active motion frames; hold output until hands settle
            if (state.smoothedVelocity >= state.motionSettleThreshold) {
                state.lastActiveMotionMs = now;
                state.totalPathDisplacement += state.smoothedVelocity;
                // Merge brief pause frames back into trajectory (e.g. compound signs)
                if (state.settledEndFrames.length > 0) {
                    state.motionFrames.push(...state.settledEndFrames.slice(0, 2));
                    state.settledEndFrames = [];
                }
                state.motionFrames.push(frameObj);
                // Cap buffer at 180 frames (~6s) for multi-step signs
                if (state.motionFrames.length > 180) {
                    state.motionFrames.shift();
                }
            } else {
                // Capture up to 6 settled frames for stable end-pose evaluation
                state.settledEndFrames.push(frameObj);
                if (state.settledEndFrames.length > 6) {
                    state.settledEndFrames.shift();
                }
            }

            const settleElapsedSec = (now - state.lastActiveMotionMs) / 1000.0;
            const minActiveFrames = 4;

            // Discard brief jitter below minimum frame threshold
            if (state.motionFrames.length < minActiveFrames && settleElapsedSec >= 0.45) {
                resetMotionRecordingState();
                document.getElementById('holdProgressBar').style.width = '0%';
                document.getElementById('holdPercentLabel').textContent = '0%';
                document.getElementById('holdStatusLabel').textContent = 'Gerakan terlalu singkat, silakan peragakan gerakan kata secara utuh.';
                return;
            }

            if (state.motionFrames.length >= 3) {
                const fullTrajectoryFrames = state.settledEndFrames.length > 0
                    ? state.motionFrames.concat(state.settledEndFrames)
                    : state.motionFrames;
                const evalRes = evaluateCompleteMotionGesture(fullTrajectoryFrames);
                const confPct = Math.round(evalRes.confidence * 100);

                document.getElementById('detectedLetterBox').textContent = evalRes.word;
                document.getElementById('confidenceLabel').textContent = `Keyakinan pola gerak: ${confPct}%`;

                // Phase 1 (Blue): actively recording motion
                if (settleElapsedSec < 0.12) {
                    const recPct = Math.min(72, Math.round((state.motionFrames.length / 16) * 72));
                    document.getElementById('detectedSourceBadge').textContent = 'Fase 1: Merekam Gerak';
                    document.getElementById('detectedSourceBadge').className = 'px-2 py-0.5 rounded-md text-[10px] font-semibold bg-sky-100 text-sky-900';
                    document.getElementById('detectionModeLabel').textContent =
                        `Memahami gerakan (${state.motionFrames.length} frame) — Selesaikan gerakan lalu tahan sebentar`;
                    document.getElementById('holdProgressBar').className = 'h-full bg-sky-500 transition-all duration-75';
                    document.getElementById('holdProgressBar').style.width = `${recPct}%`;
                    document.getElementById('holdPercentLabel').textContent = 'Merekam...';
                    document.getElementById('holdStatusLabel').textContent =
                        `Fase 1/2: Memahami pola gerakan "${evalRes.word}"... Teruskan sampai gerakan selesai (output menunggu Anda berhenti).`;
                    return;
                }

                // Phase 2 (Green): holding end pose until settle target is reached
                if (state.motionFrames.length >= minActiveFrames && state.totalPathDisplacement >= 0.075) {
                    const settleRatio = Math.min(1.0, settleElapsedSec / state.motionSettleTargetSec);
                    const totalPct = Math.min(100, Math.round(72 + settleRatio * 28));

                    document.getElementById('detectedSourceBadge').textContent = 'Fase 2: Verifikasi Akhir';
                    document.getElementById('detectedSourceBadge').className = 'px-2 py-0.5 rounded-md text-[10px] font-semibold bg-emerald-100 text-emerald-900';
                    document.getElementById('detectionModeLabel').textContent =
                        `Menahan posisi akhir gerakan (${settleElapsedSec.toFixed(2)} / ${state.motionSettleTargetSec.toFixed(2)} dtk)`;
                    document.getElementById('holdProgressBar').className = 'h-full bg-emerald-600 transition-all duration-75';
                    document.getElementById('holdProgressBar').style.width = `${totalPct}%`;
                    document.getElementById('holdPercentLabel').textContent = `${totalPct}%`;
                    document.getElementById('holdStatusLabel').textContent =
                        `Fase 2/2: Gerakan selesai — Mengunci kata "${evalRes.word}" (${totalPct}%)...`;

                    if (settleElapsedSec >= state.motionSettleTargetSec) {
                        appendMotionWordWithAutoSpace(evalRes.word);
                        state.lastWordLockMs = now;
                        state.lastShortcutLabel = `KATA: "${evalRes.word}" (+ Spasi)`;
                        state.lastShortcutFlashMs = now;
                        resetMotionRecordingState();
                        state.wristTrailLeft = [];
                        state.wristTrailRight = [];
                        document.getElementById('holdProgressBar').style.width = '100%';
                        document.getElementById('holdPercentLabel').textContent = '100%';
                        document.getElementById('holdStatusLabel').textContent =
                            `Kata "${evalRes.word}" berhasil dikunci setelah gerakan selesai (+ Otomatis Spasi)!`;
                        return;
                    }
                }
            } else {
                document.getElementById('holdProgressBar').className = 'h-full bg-sky-500 transition-all duration-75';
                document.getElementById('holdProgressBar').style.width = '18%';
                document.getElementById('holdPercentLabel').textContent = 'Mulai...';
                document.getElementById('holdStatusLabel').textContent = 'Mendeteksi awal gerakan... Teruskan peragaan kata sampai selesai.';
            }
            return;
        }

        // 3. SIBI single-hand alphabet engine (static A-Y & dynamic J/Z)
        const lms = currentHands[0];
        const pred = classifyStaticSIBI(lms);

        const dynRes = (now > state.dynamicLockCooldownMs) ? detectDynamicJorZ(lms, now, pred.letter) : null;
        const activeTrail = (dynRes && dynRes.status === 'moving' && dynRes.trail) ? dynRes.trail : [];

        const pts2D = lms.map(p => ({
            x: p.x * canvasEl.width,
            y: p.y * canvasEl.height
        }));
        drawHandLandmarks(pts2D, activeTrail);

        if (dynRes && dynRes.status === 'locked') {
            state.dynamicLockCooldownMs = now + 1400;
            state.candidateLetter = null;
            state.candidateStartMs = now;
            state.lastLockMs = now;
            appendLetterToCurrentWord(dynRes.letter);
            document.getElementById('detectedLetterBox').textContent = dynRes.letter;
            document.getElementById('detectedSourceBadge').textContent = 'SIBI Gerak (J/Z)';
            document.getElementById('detectedSourceBadge').className = 'px-2 py-0.5 rounded-md text-[10px] font-semibold bg-amber-100 text-amber-900';
            document.getElementById('confidenceLabel').textContent = `Tingkat keyakinan: ${Math.round(dynRes.confidence * 100)}%`;
            document.getElementById('detectionModeLabel').textContent = `Huruf dinamis ${dynRes.letter} berhasil dikunci`;
            document.getElementById('holdProgressBar').className = 'h-full bg-emerald-600 transition-all duration-75';
            document.getElementById('holdProgressBar').style.width = '100%';
            document.getElementById('holdPercentLabel').textContent = '100%';
            document.getElementById('holdStatusLabel').textContent = `Huruf "${dynRes.letter}" ditambahkan ke ejaan aktif`;
            return;
        }

        if (dynRes && dynRes.status === 'moving') {
            state.candidateStartMs = now;
            document.getElementById('detectedLetterBox').textContent = dynRes.letter;
            document.getElementById('detectedSourceBadge').textContent = 'Lintasan J/Z';
            document.getElementById('detectedSourceBadge').className = 'px-2 py-0.5 rounded-md text-[10px] font-semibold bg-amber-100 text-amber-900';
            document.getElementById('confidenceLabel').textContent = `Melacak gerakan (${dynRes.progress}%)`;
            document.getElementById('detectionModeLabel').textContent = `Mendeteksi huruf dinamis ${dynRes.letter}`;
            document.getElementById('holdProgressBar').className = 'h-full bg-amber-500 transition-all duration-75';
            document.getElementById('holdProgressBar').style.width = `${dynRes.progress}%`;
            document.getElementById('holdPercentLabel').textContent = `${dynRes.progress}%`;
            document.getElementById('holdStatusLabel').textContent =
                dynRes.letter === 'J'
                    ? 'Mendeteksi ayunan lengkung huruf J...'
                    : 'Mendeteksi gerakan zig-zag huruf Z...';
            return;
        }

        state.recentLetterVotes.push(pred.letter);
        if (state.recentLetterVotes.length > 5) state.recentLetterVotes.shift();
        const lCounts = {};
        let stableLetter = pred.letter;
        let maxLC = 0;
        for (const l of state.recentLetterVotes) {
            lCounts[l] = (lCounts[l] || 0) + 1;
            if (lCounts[l] > maxLC) {
                maxLC = lCounts[l];
                stableLetter = l;
            }
        }

        const confPercent = Math.round(pred.confidence * 100);
        document.getElementById('detectedLetterBox').textContent = stableLetter;
        document.getElementById('detectedSourceBadge').textContent = 'Alfabet SIBI';
        document.getElementById('detectedSourceBadge').className = 'px-2 py-0.5 rounded-md text-[10px] font-semibold bg-emerald-100 text-emerald-900';
        document.getElementById('confidenceLabel').textContent = `Tingkat keyakinan: ${confPercent}%`;
        document.getElementById('detectionModeLabel').textContent =
            state.appMode === 'hybrid'
                ? '1 Tangan: Ejaan Alfabet SIBI (Pilih Mode 2 untuk Gerakan 1/2 Tangan)'
                : 'Fokus Alfabet SIBI (1 Tangan A–Z)';

        if (now - state.lastLockMs < 750) {
            document.getElementById('holdProgressBar').className = 'h-full bg-emerald-600 transition-all duration-75';
            document.getElementById('holdProgressBar').style.width = '100%';
            document.getElementById('holdPercentLabel').textContent = 'Terkunci';
            document.getElementById('holdStatusLabel').textContent =
                `Huruf "${state.currentWord.slice(-1)}" masuk! Tahan untuk huruf ganda atau sentuh Sudut Kiri Atas untuk Spasi.`;
            state.candidateStartMs = now;
            return;
        }

        if (pred.confidence >= state.confidenceThreshold) {
            if (state.candidateLetter !== stableLetter) {
                if (!state.candidateLetter) {
                    state.candidateLetter = stableLetter;
                    state.candidateStartMs = now;
                    state.candidateMismatchStartMs = 0;
                } else {
                    if (state.candidateMismatchStartMs === 0) {
                        state.candidateMismatchStartMs = now;
                    } else if (now - state.candidateMismatchStartMs >= 150) {
                        state.candidateLetter = stableLetter;
                        state.candidateStartMs = now;
                        state.candidateMismatchStartMs = 0;
                    }
                }
            } else {
                state.candidateMismatchStartMs = 0;
                const elapsedSec = (now - state.candidateStartMs) / 1000.0;
                const pct = Math.min(100, Math.round((elapsedSec / state.holdTargetSec) * 100));
                document.getElementById('holdProgressBar').className = 'h-full bg-emerald-600 transition-all duration-75';
                document.getElementById('holdProgressBar').style.width = `${pct}%`;
                document.getElementById('holdPercentLabel').textContent = `${pct}%`;
                document.getElementById('holdStatusLabel').textContent =
                    `Menahan pose huruf "${stableLetter}" (${elapsedSec.toFixed(1)} / ${state.holdTargetSec.toFixed(1)} dtk)`;

                if (elapsedSec >= state.holdTargetSec) {
                    appendLetterToCurrentWord(stableLetter);
                    state.lastLockMs = now;
                    state.candidateStartMs = now;
                }
            }
        } else {
            document.getElementById('holdProgressBar').style.width = '0%';
            document.getElementById('holdPercentLabel').textContent = '0%';
            document.getElementById('holdStatusLabel').textContent = 'Sesuaikan bentuk jari dengan panduan SIBI...';
        }

    } else {
        drawShortcutHUD(0, 0, now);

        // Commit word if user finishes a full motion and lowers hands out of frame
        if (
            (state.appMode === 'motion' || state.appMode === 'hybrid') &&
            state.isRecordingMotion &&
            state.motionFrames.length >= 8 &&
            state.totalPathDisplacement >= 0.18 &&
            (now - state.lastWordLockMs >= 1400)
        ) {
            const finalPred = evaluateCompleteMotionGesture(state.motionFrames);
            if (finalPred.confidence >= 0.45) {
                appendMotionWordWithAutoSpace(finalPred.word);
                state.lastWordLockMs = now;
                state.lastShortcutLabel = `KATA: "${finalPred.word}" (+ Spasi)`;
                state.lastShortcutFlashMs = now;
            }
        }

        resetMotionRecordingState();
        state.prevHandsForVelocity = null;
        state.smoothedVelocity = 0;
        state.wristTrailLeft = [];
        state.wristTrailRight = [];
        state.pinkyTrail = [];
        state.indexTrail = [];
        state.jArmed = false;
        state.zArmed = false;
        state.poseIAnchorStartMs = 0;
        state.poseDAnchorStartMs = 0;
        state.spaceCornerTouchStartMs = 0;
        state.voiceCornerTouchStartMs = 0;
        state.candidateLetter = null;

        document.getElementById('detectedLetterBox').textContent = '-';
        document.getElementById('detectedSourceBadge').textContent = 'Standby';
        document.getElementById('detectedSourceBadge').className = 'px-2 py-0.5 rounded-md text-[10px] font-semibold bg-slate-100 text-slate-600';
        document.getElementById('confidenceLabel').textContent = 'Tingkat keyakinan: -';
        document.getElementById('detectionModeLabel').textContent = 'Tidak ada tangan di depan kamera';
        document.getElementById('holdProgressBar').style.width = '0%';
        document.getElementById('holdPercentLabel').textContent = '0%';
        document.getElementById('motionEnergyBadge').textContent = 'Status: Diam';
        document.getElementById('motionEnergyBadge').className = 'px-2.5 py-0.5 rounded-md text-[11px] font-medium bg-slate-100 text-slate-600 border border-slate-200';

        if (state.currentWord.length > 0) {
            document.getElementById('holdStatusLabel').textContent =
                `Ejaan aktif "${formatDisplayWord(state.currentWord)}" — Sentuh Sudut Kiri Atas untuk Spasi atau Sudut Kanan Atas untuk Suara.`;
        } else {
            document.getElementById('holdStatusLabel').textContent = 'Menunggu peragaan isyarat di depan kamera...';
        }
    }
}

export async function startCamera() {
    if (!modelsReady) {
        const msg = modelLoadError
            ? 'Model belum berhasil dimuat. Jalankan aplikasi lewat local server (misal: python -m http.server 8000), bukan langsung via file://.'
            : 'Bobot model SIBI & BISINDO masih sedang dimuat. Silakan tunggu sebentar lalu coba lagi.';
        showNotice(msg);
        return;
    }
    if (!videoEl || !canvasEl || !ctx) {
        initCameraElements();
    }
    try {
        document.getElementById('camStatusText').textContent = 'Memuat komponen kamera...';
        if (!handsDetector) {
            if (typeof Hands === 'undefined') {
                throw new Error('Komponen detektor belum termuat.');
            }
            handsDetector = new Hands({
                locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands@0.4.1675469240/${file}`
            });
            handsDetector.setOptions({
                maxNumHands: state.appMode === 'alphabet' ? 1 : 2,
                modelComplexity: 1,
                minDetectionConfidence: 0.62,
                minTrackingConfidence: 0.58
            });
            handsDetector.onResults(onVisionResults);
        }

        const stream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 640 }, height: { ideal: 400 }, facingMode: 'user' },
            audio: false
        });

        videoEl.srcObject = stream;
        await videoEl.play();

        state.cameraRunning = true;
        document.getElementById('cameraPlaceholder').classList.add('hidden');
        document.getElementById('camDot').className = 'w-2.5 h-2.5 rounded-full bg-emerald-500';
        document.getElementById('camStatusText').textContent = 'Kamera Aktif';
        document.getElementById('btnToggleCamera').textContent = 'Matikan Kamera';

        const loop = async () => {
            if (!state.cameraRunning) return;
            if (videoEl.readyState >= 2) {
                await handsDetector.send({ image: videoEl });
            }
            rafId = requestAnimationFrame(loop);
        };
        rafId = requestAnimationFrame(loop);
    } catch (err) {
        state.cameraRunning = false;
        document.getElementById('camStatusText').textContent = 'Kamera tidak dapat diakses di pratinjau ini';
        showNotice('Pastikan izin kamera diberikan pada browser Anda untuk memulai deteksi langsung.');
    }
}

export function stopCamera() {
    state.cameraRunning = false;
    if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = null;
    }
    if (videoEl.srcObject) {
        videoEl.srcObject.getTracks().forEach(track => track.stop());
        videoEl.srcObject = null;
    }
    ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
    document.getElementById('cameraPlaceholder').classList.remove('hidden');
    document.getElementById('camDot').className = 'w-2.5 h-2.5 rounded-full bg-slate-400';
    document.getElementById('camStatusText').textContent = 'Kamera belum aktif';
    document.getElementById('btnToggleCamera').textContent = 'Nyalakan Kamera';
    document.getElementById('detectedLetterBox').textContent = '-';
    document.getElementById('confidenceLabel').textContent = 'Tingkat keyakinan: -';
    document.getElementById('detectionModeLabel').textContent = 'Kamera nonaktif';
    document.getElementById('holdProgressBar').style.width = '0%';
    document.getElementById('holdPercentLabel').textContent = '0%';
    document.getElementById('holdStatusLabel').textContent = 'Menunggu kamera diaktifkan...';
}

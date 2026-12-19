import {
    ALL_WORDS,
    TWO_HAND_WORDS_SET,
    DUAL_BISINDO_RAW,
    BISINDO_WORD_GUIDES,
    MOTION_MLP,
    POSE_SEQ_MLP,
    state
} from './config.js';

// Extract 126-D hand features per frame (withScreenPos: true for MOTION_MLP, false for POSE_SEQ_MLP)
export function extractFrameFeatures126(handsLandmarksList, flipX = false, withScreenPos = true) {
    const features = new Float32Array(126);
    if (!handsLandmarksList || handsLandmarksList.length === 0) {
        return features;
    }

    const transformed = handsLandmarksList.map(hand =>
        hand.map(lm => ({
            x: flipX ? (1.0 - lm.x) : lm.x,
            y: lm.y,
            z: lm.z || 0
        }))
    );

    transformed.sort((a, b) => a[0].x - b[0].x);
    const twoHands = transformed.slice(0, 2);

    let baseWrist = null;
    let baseScale = 1.0;

    for (let idx = 0; idx < twoHands.length; idx++) {
        const hand = twoHands[idx];
        const wx = hand[0].x;
        const wy = hand[0].y;
        const wz = hand[0].z;

        const rel = new Float32Array(63);
        let maxNorm = 0;
        for (let i = 0; i < 21; i++) {
            const dx = hand[i].x - wx;
            const dy = hand[i].y - wy;
            const dz = hand[i].z - wz;
            const norm = Math.hypot(dx, dy, dz);
            if (norm > maxNorm) maxNorm = norm;
            rel[i * 3] = dx;
            rel[i * 3 + 1] = dy;
            rel[i * 3 + 2] = dz;
        }

        const scale = maxNorm > 1e-6 ? maxNorm : 1.0;
        for (let j = 0; j < 63; j++) {
            rel[j] /= scale;
        }

        if (idx === 0) {
            baseWrist = { x: wx, y: wy, z: wz };
            baseScale = scale;
            if (withScreenPos) {
                rel[0] = wx - 0.5;
                rel[1] = wy - 0.5;
                rel[2] = 0.0;
            } else {
                rel[0] = 0.0;
                rel[1] = 0.0;
                rel[2] = 0.0;
            }
        } else if (baseWrist) {
            rel[0] = (wx - baseWrist.x) / baseScale;
            rel[1] = (wy - baseWrist.y) / baseScale;
            rel[2] = 0.0;
        }

        features.set(rel, idx * 63);
    }

    return features;
}

export function forwardMLPProbs(mlpObj, vec378) {
    const mean = mlpObj.mean;
    const scale = mlpObj.scale;
    const z = new Float32Array(378);
    for (let i = 0; i < 378; i++) {
        const s = scale[i] !== 0 ? scale[i] : 1.0;
        z[i] = (vec378[i] - mean[i]) / s;
    }

    const h0 = new Float32Array(256);
    const w0 = mlpObj.w0;
    const b0 = mlpObj.b0;
    for (let j = 0; j < 256; j++) {
        let sum = b0[j];
        for (let i = 0; i < 378; i++) {
            sum += z[i] * w0[i * 256 + j];
        }
        h0[j] = sum > 0 ? sum : 0;
    }

    const h1 = new Float32Array(128);
    const w1 = mlpObj.w1;
    const b1 = mlpObj.b1;
    for (let j = 0; j < 128; j++) {
        let sum = b1[j];
        for (let i = 0; i < 256; i++) {
            sum += h0[i] * w1[i * 128 + j];
        }
        h1[j] = sum > 0 ? sum : 0;
    }

    const logits = new Float32Array(40);
    const w2 = mlpObj.w2;
    const b2 = mlpObj.b2;
    let maxLogit = -Infinity;
    for (let j = 0; j < 40; j++) {
        let sum = b2[j];
        for (let i = 0; i < 128; i++) {
            sum += h1[i] * w2[i * 40 + j];
        }
        logits[j] = sum;
        if (sum > maxLogit) maxLogit = sum;
    }

    let sumExp = 0;
    const probs = new Float32Array(40);
    for (let j = 0; j < 40; j++) {
        const e = Math.exp(logits[j] - maxLogit);
        probs[j] = e;
        sumExp += e;
    }
    for (let j = 0; j < 40; j++) {
        probs[j] /= sumExp;
    }
    return probs;
}

// Tri-Modal BISINDO engine: Dual-MLP + waist-rest adapter, 3-phase prototypes, and biomechanical rules
export const SYM_PROTOS_3PHASE = {};
export const REST_START_1H = new Float32Array(126);
export const REST_START_2H = new Float32Array(126);
export const REST_END_1H = new Float32Array(126);
export const REST_END_2H = new Float32Array(126);

export function initSymPrototypesAndRestAnchors() {
    REST_START_1H.fill(0);
    REST_START_2H.fill(0);
    REST_END_1H.fill(0);
    REST_END_2H.fill(0);
    for (const k of Object.keys(SYM_PROTOS_3PHASE)) {
        delete SYM_PROTOS_3PHASE[k];
    }
    let count1H = 0;
    let count2H = 0;
    const rawProtos = DUAL_BISINDO_RAW.sym_protos || {};
    for (let c = 0; c < ALL_WORDS.length; c++) {
        const w = ALL_WORDS[c];
        const v = rawProtos[w];
        if (!v || v.length < 378) continue;
        const fMid = new Float32Array(126);
        const fStart = new Float32Array(126);
        const fEnd = new Float32Array(126);
        for (let i = 0; i < 126; i++) {
            fMid[i] = v[i];
            fStart[i] = v[i] - v[126 + i] * 0.5;
            fEnd[i] = fStart[i] + v[252 + i] * 0.5;
        }
        SYM_PROTOS_3PHASE[w] = { fStart, fMid, fEnd };
        if (TWO_HAND_WORDS_SET.has(w)) {
            count2H++;
            for (let i = 0; i < 126; i++) {
                REST_START_2H[i] += fStart[i];
                REST_END_2H[i] += fEnd[i];
            }
        } else {
            count1H++;
            for (let i = 0; i < 126; i++) {
                REST_START_1H[i] += fStart[i];
                REST_END_1H[i] += fEnd[i];
            }
        }
    }
    if (count1H > 0) {
        for (let i = 0; i < 126; i++) {
            REST_START_1H[i] /= count1H;
            REST_END_1H[i] /= count1H;
        }
    }
    if (count2H > 0) {
        for (let i = 0; i < 126; i++) {
            REST_START_2H[i] /= count2H;
            REST_END_2H[i] /= count2H;
        }
    }
}

export function weightedPoseDist126(uVec, protoVec, is2H) {
    let sumSq = 0;
    // Down-weight wrist position (0..1) for camera height tolerance
    const dx0 = (uVec[0] - protoVec[0]) * 0.30;
    const dy0 = (uVec[1] - protoVec[1]) * 0.35;
    sumSq += dx0 * dx0 + dy0 * dy0;
    // Hand 1 finger joints (3..62)
    for (let i = 3; i < 63; i++) {
        const d = uVec[i] - protoVec[i];
        sumSq += d * d;
    }
    if (is2H) {
        // Down-weight inter-wrist offset (63..64) for hand-span tolerance
        const dx2 = (uVec[63] - protoVec[63]) * 0.25;
        const dy2 = (uVec[64] - protoVec[64]) * 0.35;
        sumSq += dx2 * dx2 + dy2 * dy2;
        for (let i = 66; i < 126; i++) {
            const d = uVec[i] - protoVec[i];
            sumSq += d * d;
        }
    }
    return Math.sqrt(sumSq);
}

export function evaluateCompleteMotionGesture(motionFramesList) {
    const n = motionFramesList.length;
    if (n < 3) return { word: '-', confidence: 0 };

    let twoHandCount = 0;
    let earlyTwoHandCount = 0;
    let lateTwoHandCount = 0;
    const earlyEndIdx = Math.max(1, Math.ceil(n * 0.55));
    const lateStartIdx = Math.floor(n * 0.65);

    for (let i = 0; i < n; i++) {
        if (motionFramesList[i].handCount >= 2) {
            twoHandCount++;
            if (i < earlyEndIdx) earlyTwoHandCount++;
            if (i >= lateStartIdx) lateTwoHandCount++;
        }
    }

    const twoHandRatio = twoHandCount / n;
    const earlyTwoHandRatio = earlyTwoHandCount / earlyEndIdx;
    const lateTwoHandRatio = lateTwoHandCount / Math.max(1, n - lateStartIdx);

    // Classify sequence as two-handed if >= 2 frames or >= 15% duration have 2 hands
    const hasTwoHands = (twoHandCount >= 2) || (twoHandRatio >= 0.15);

    let firstTwoHandIdx = -1;
    for (let i = 0; i < n; i++) {
        if (motionFramesList[i].handCount >= 2) {
            firstTwoHandIdx = i;
            break;
        }
    }

    // Compute wrist and index-tip (landmark 8) trajectory statistics
    let minWristY = 1.0, maxWristY = 0.0;
    let minLateWristY = 1.0, earlyAvgWristY = 0.0;
    let startWristX = motionFramesList[0].fMotionNorm[0] + 0.5;
    let startWristY = motionFramesList[0].fMotionNorm[1] + 0.5;
    let endWristX = motionFramesList[n - 1].fMotionNorm[0] + 0.5;
    let endWristY = motionFramesList[n - 1].fMotionNorm[1] + 0.5;
    let minWristX = 1.0, maxWristX = 0.0;
    let minTip8X = 1.0, maxTip8X = 0.0;
    let xPath = 0, yPath = 0, tip8XPath = 0;
    let xReversals = 0, yReversals = 0, tip8Reversals = 0;
    let prevDxSign = 0, prevDySign = 0, prevTip8DxSign = 0;
    let poseFrameJitterSum = 0;
    let minW2Dx = Infinity, maxW2Dx = 0;
    let minW2Dy = Infinity, maxW2Dy = -Infinity;
    let minPalmOrient = Infinity, maxPalmOrient = -Infinity;

    for (let i = 0; i < n; i++) {
        const fn = motionFramesList[i].fMotionNorm;
        const wx = fn[0] + 0.5;
        const wy = fn[1] + 0.5;
        if (wx < minWristX) minWristX = wx;
        if (wx > maxWristX) maxWristX = wx;
        if (wy < minWristY) minWristY = wy;
        if (wy > maxWristY) maxWristY = wy;

        if (i < earlyEndIdx) earlyAvgWristY += wy / earlyEndIdx;
        if (i >= lateStartIdx && wy < minLateWristY) minLateWristY = wy;

        const tip8ScreenX = wx + fn[8 * 3] * 0.16;
        if (tip8ScreenX < minTip8X) minTip8X = tip8ScreenX;
        if (tip8ScreenX > maxTip8X) maxTip8X = tip8ScreenX;

        const orientX = fn[4 * 3] - fn[20 * 3];
        if (orientX < minPalmOrient) minPalmOrient = orientX;
        if (orientX > maxPalmOrient) maxPalmOrient = orientX;

        if (motionFramesList[i].handCount >= 2) {
            const w2dx = Math.abs(fn[63]);
            const w2dy = fn[64];
            if (w2dx < minW2Dx) minW2Dx = w2dx;
            if (w2dx > maxW2Dx) maxW2Dx = w2dx;
            if (w2dy < minW2Dy) minW2Dy = w2dy;
            if (w2dy > maxW2Dy) maxW2Dy = w2dy;
        }

        if (i > 0) {
            const pFn = motionFramesList[i - 1].fMotionNorm;
            const pWx = pFn[0] + 0.5;
            const pWy = pFn[1] + 0.5;
            const dx = wx - pWx;
            const dy = wy - pWy;
            xPath += Math.abs(dx);
            yPath += Math.abs(dy);
            if (Math.abs(dx) > 0.008) {
                const s = dx > 0 ? 1 : -1;
                if (prevDxSign !== 0 && s !== prevDxSign) xReversals++;
                prevDxSign = s;
            }
            if (Math.abs(dy) > 0.008) {
                const sy = dy > 0 ? 1 : -1;
                if (prevDySign !== 0 && sy !== prevDySign) yReversals++;
                prevDySign = sy;
            }

            const prevTip8ScreenX = pWx + pFn[8 * 3] * 0.16;
            const dTip8X = tip8ScreenX - prevTip8ScreenX;
            tip8XPath += Math.abs(dTip8X);
            if (Math.abs(dTip8X) > 0.009) {
                const st8 = dTip8X > 0 ? 1 : -1;
                if (prevTip8DxSign !== 0 && st8 !== prevTip8DxSign) tip8Reversals++;
                prevTip8DxSign = st8;
            }

            let fDiff = 0;
            for (let j = 3; j < 63; j++) {
                const d = fn[j] - pFn[j];
                fDiff += d * d;
            }
            poseFrameJitterSum += Math.sqrt(fDiff);
        }
    }
    if (!isFinite(minW2Dx)) minW2Dx = 0;
    if (!isFinite(minW2Dy)) { minW2Dy = 0; maxW2Dy = 0; }
    const xSpan = maxWristX - minWristX;
    const ySpan = maxWristY - minWristY;
    const tip8XSpan = Math.max(0, maxTip8X - minTip8X);
    const avgWristY = 0.5 * (minWristY + maxWristY);
    const avgWristX = 0.5 * (minWristX + maxWristX);
    const poseFrameJitter = poseFrameJitterSum / Math.max(1, n - 1);
    const palmFlipSpan = isFinite(maxPalmOrient - minPalmOrient) ? (maxPalmOrient - minPalmOrient) : 0;
    const w2DxSpan = Math.max(0, maxW2Dx - minW2Dx);
    const w2DySpan = Math.max(0, maxW2Dy - minW2Dy);

    const seq10Norm = [];
    const seq10Flip = [];
    const seq10Sym = [];
    const seq10PoseNorm = [];
    const seq10PoseFlip = [];

    for (let k = 0; k < 10; k++) {
        let idx = Math.min(n - 1, Math.round((k * (n - 1)) / 9));
        if (hasTwoHands && k < 3 && firstTwoHandIdx > 0 && firstTwoHandIdx <= 2 && motionFramesList[idx].handCount < 2) {
            idx = firstTwoHandIdx;
        }
        const fr = motionFramesList[idx];
        seq10Norm.push(fr.fMotionNorm);
        seq10Flip.push(fr.fMotionFlip);
        seq10PoseNorm.push(fr.fPoseNorm);
        seq10PoseFlip.push(fr.fPoseFlip);

        const sym = new Float32Array(126);
        for (let f = 0; f < 126; f++) {
            sym[f] = 0.5 * (fr.fMotionNorm[f] + fr.fMotionFlip[f]);
        }
        seq10Sym.push(sym);
    }

    function averagePhases(seq10) {
        const awal = new Float32Array(126);
        const tengah = new Float32Array(126);
        const akhir = new Float32Array(126);
        for (let i = 0; i < 3; i++) {
            for (let f = 0; f < 126; f++) awal[f] += seq10[i][f] / 3.0;
        }
        for (let i = 3; i < 7; i++) {
            for (let f = 0; f < 126; f++) tengah[f] += seq10[i][f] / 4.0;
        }
        for (let i = 7; i < 10; i++) {
            for (let f = 0; f < 126; f++) akhir[f] += seq10[i][f] / 3.0;
        }
        if (!hasTwoHands) {
            for (let f = 63; f < 126; f++) {
                awal[f] = 0; tengah[f] = 0; akhir[f] = 0;
            }
        }
        return { awal, tengah, akhir };
    }

    const phNorm = averagePhases(seq10Norm);
    const phFlip = averagePhases(seq10Flip);
    const phSym = averagePhases(seq10Sym);
    const phPoseNorm = averagePhases(seq10PoseNorm);
    const phPoseFlip = averagePhases(seq10PoseFlip);

    const rStart = hasTwoHands ? REST_START_2H : REST_START_1H;
    const rEnd = hasTwoHands ? REST_END_2H : REST_END_1H;

    // Pillar 1: Dual-MLP with waist-rest entry/exit adapters
    function evalMLPWithAdapters(mPh, pPh) {
        const vRaw = new Float32Array(378);
        const vAdHold = new Float32Array(378);
        const vAdEnd = new Float32Array(378);
        const vPoseRaw = new Float32Array(378);
        const vPoseZero = new Float32Array(378);

        for (let f = 0; f < 126; f++) {
            const act = 0.5 * (mPh.tengah[f] + mPh.akhir[f]);
            vRaw[f] = mPh.tengah[f];
            vRaw[126 + f] = (mPh.tengah[f] - mPh.awal[f]) * 2.0;
            vRaw[252 + f] = (mPh.akhir[f] - mPh.awal[f]) * 2.0;

            vAdHold[f] = act;
            vAdHold[126 + f] = (act - rStart[f]) * 2.0;
            vAdHold[252 + f] = (rEnd[f] - rStart[f]) * 2.0;

            vAdEnd[f] = mPh.tengah[f];
            vAdEnd[126 + f] = (mPh.tengah[f] - rStart[f]) * 2.0;
            vAdEnd[252 + f] = (mPh.akhir[f] - rStart[f]) * 2.0;

            vPoseRaw[f] = pPh.awal[f];
            vPoseRaw[126 + f] = pPh.tengah[f];
            vPoseRaw[252 + f] = pPh.akhir[f];

            vPoseZero[f] = 0.0;
            vPoseZero[126 + f] = pPh.tengah[f];
            vPoseZero[252 + f] = pPh.akhir[f];
        }

        const pM1 = forwardMLPProbs(MOTION_MLP, vRaw);
        const pM2 = forwardMLPProbs(MOTION_MLP, vAdHold);
        const pM3 = forwardMLPProbs(MOTION_MLP, vAdEnd);
        const pP1 = forwardMLPProbs(POSE_SEQ_MLP, vPoseRaw);
        const pP2 = forwardMLPProbs(POSE_SEQ_MLP, vPoseZero);

        const out = new Float32Array(40);
        for (let c = 0; c < 40; c++) {
            const bestM = Math.max(pM1[c], 0.85 * pM2[c], 0.92 * pM3[c]);
            const bestP = Math.max(pP1[c], 0.90 * pP2[c]);
            out[c] = 0.65 * bestM + 0.35 * bestP;
        }
        return out;
    }

    const mlpNorm = evalMLPWithAdapters(phNorm, phPoseNorm);
    const mlpFlip = evalMLPWithAdapters(phFlip, phPoseFlip);
    const mlpSym = evalMLPWithAdapters(phSym, phPoseNorm);

    // Pillar 2: 3-phase symmetrized prototype distance matching
    const protoScores = new Float32Array(40);
    const sAwal = phSym.awal;
    const sTengah = phSym.tengah;
    const sAkhir = phSym.akhir;

    for (let c = 0; c < 40; c++) {
        const w = ALL_WORDS[c];
        const pr = SYM_PROTOS_3PHASE[w];
        if (!pr) continue;
        const isWord2H = TWO_HAND_WORDS_SET.has(w);

        const dStart = weightedPoseDist126(sAwal, pr.fStart, isWord2H);
        const dMid = weightedPoseDist126(sTengah, pr.fMid, isWord2H);
        const dEnd = weightedPoseDist126(sAkhir, pr.fEnd, isWord2H);

        const dFull3Phase = (dStart + dMid + dEnd) / 3.0;
        const dActiveMid = 0.5 * (weightedPoseDist126(sTengah, pr.fMid, isWord2H) + weightedPoseDist126(sAkhir, pr.fMid, isWord2H)) * 1.03;
        let dBest = Math.min(dFull3Phase, dActiveMid);

        if (w === 'Apa' || w === 'Terima Kasih') {
            const dActiveEnd = 0.5 * (weightedPoseDist126(sTengah, pr.fEnd, true) + weightedPoseDist126(sAkhir, pr.fEnd, true));
            const dEndOnly = weightedPoseDist126(sAkhir, pr.fEnd, true);
            dBest = Math.min(dBest, dActiveEnd, dEndOnly * 1.02);
        }
        if (w === 'Apa Kabar' && SYM_PROTOS_3PHASE['Apa']) {
            const dApaStart = Math.min(
                weightedPoseDist126(sAwal, SYM_PROTOS_3PHASE['Apa'].fEnd, true),
                weightedPoseDist126(sAwal, pr.fStart, true),
                weightedPoseDist126(sTengah, SYM_PROTOS_3PHASE['Apa'].fEnd, true)
            );
            const dKabarEnd = weightedPoseDist126(sAkhir, pr.fEnd, true);
            dBest = Math.min(dBest, 0.5 * (dApaStart + dKabarEnd));
        }

        protoScores[c] = Math.exp(-0.68 * dBest);
    }

    // Blend Pillar 1 (MLP) and Pillar 2 (3-phase prototypes)
    const finalScores = new Float32Array(40);
    for (let c = 0; c < 40; c++) {
        const bestMlp = Math.max(mlpNorm[c], mlpFlip[c], mlpSym[c]);
        finalScores[c] = 0.45 * bestMlp + 0.55 * protoScores[c];
    }

    // Finger geometry features for Pillar 3 disambiguation
    const mAwal = phNorm.awal;
    const mTengah = phNorm.tengah;
    const mAkhir = phNorm.akhir;
    const mAct = new Float32Array(126);
    for (let i = 0; i < 126; i++) mAct[i] = 0.5 * (mTengah[i] + mAkhir[i]);

    function checkHandThumbsUp(vec, offset) {
        const t4y = vec[offset + 4 * 3 + 1];
        const t8y = vec[offset + 8 * 3 + 1], t8x = vec[offset + 8 * 3];
        const t12y = vec[offset + 12 * 3 + 1], t12x = vec[offset + 12 * 3];
        const t16y = vec[offset + 16 * 3 + 1];
        const t20y = vec[offset + 20 * 3 + 1];
        const dy4 = t4y - vec[offset + 2 * 3 + 1];
        const dy12 = t12y - vec[offset + 9 * 3 + 1];
        const dy16 = t16y - vec[offset + 13 * 3 + 1];
        const thumbHigh = t4y < -0.32 && dy4 < -0.08;
        const fingersBelowThumb =
            (t8y - t4y) >= 0.16 &&
            (t12y - t4y) >= 0.22 &&
            (t16y - t4y) >= 0.26 &&
            (t20y - t4y) >= 0.28;
        const fingersCurledOrHorizontal =
            (dy12 > -0.18 && dy16 > -0.16) ||
            (Math.abs(t8x) > Math.abs(t8y) * 0.65 && Math.abs(t12x) > Math.abs(t12y) * 0.65);
        return thumbHigh && fingersBelowThumb && fingersCurledOrHorizontal;
    }

    const isThumbsUpH1 = checkHandThumbsUp(mAct, 0) || checkHandThumbsUp(mAkhir, 0) || checkHandThumbsUp(mTengah, 0);
    const isThumbsUpH2 = hasTwoHands && (checkHandThumbsUp(mAct, 63) || checkHandThumbsUp(mAkhir, 63) || checkHandThumbsUp(mTengah, 63));
    const isThumbsUpPose = isThumbsUpH1 || isThumbsUpH2;

    const tip4_y = mAct[4 * 3 + 1], tip4_x = mAct[4 * 3];
    const tip8_y = mAct[8 * 3 + 1], tip8_x = mAct[8 * 3], tip8_z = mAct[8 * 3 + 2];
    const tip12_y = mAct[12 * 3 + 1], tip12_x = mAct[12 * 3], tip12_z = mAct[12 * 3 + 2];
    const tip16_y = mAct[16 * 3 + 1], tip16_x = mAct[16 * 3], tip16_z = mAct[16 * 3 + 2];
    const tip20_y = mAct[20 * 3 + 1];

    const r8_3d = Math.hypot(tip8_x, tip8_y, tip8_z);
    const r12_3d = Math.hypot(tip12_x, tip12_y, tip12_z);
    const r16_3d = Math.hypot(tip16_x, tip16_y, tip16_z);

    const dy_mcp4 = mAct[4 * 3 + 1] - mAct[2 * 3 + 1];
    const dy_mcp8 = mAct[8 * 3 + 1] - mAct[5 * 3 + 1];
    const dy_mcp12 = mAct[12 * 3 + 1] - mAct[9 * 3 + 1];
    const dy_mcp16 = mAct[16 * 3 + 1] - mAct[13 * 3 + 1];
    const dy_mcp20 = mAct[20 * 3 + 1] - mAct[17 * 3 + 1];

    // Horizontal two-hand posture cue for 'Terima Kasih'
    const isHorizontalFingersTK =
        hasTwoHands &&
        !isThumbsUpPose && (
            (Math.abs(mAkhir[8 * 3]) >= 0.42 && Math.abs(mAkhir[12 * 3]) >= 0.40 && Math.abs(mAkhir[12 * 3 + 1]) <= 0.34 && r12_3d >= 0.48) ||
            (Math.abs(tip8_x) >= 0.44 && Math.abs(tip12_x) >= 0.42 && Math.abs(tip12_y) <= 0.32 && r12_3d >= 0.50)
        );

    // Apply active vocabulary package scope and 1-hand vs 2-hand gating
    for (let c = 0; c < 40; c++) {
        const wordName = ALL_WORDS[c];
        const isWord2H = TWO_HAND_WORDS_SET.has(wordName);
        const pkg = BISINDO_WORD_GUIDES[wordName].pkg;

        if (state.activeWordScope === 'PKG_1' && pkg !== 1) {
            finalScores[c] = -1.0;
            continue;
        } else if (state.activeWordScope === 'PKG_2' && pkg !== 2) {
            finalScores[c] = -1.0;
            continue;
        } else if (state.activeWordScope === 'PKG_3' && pkg !== 3) {
            finalScores[c] = -1.0;
            continue;
        } else if (state.activeWordScope === 'PKG_4' && pkg !== 4) {
            finalScores[c] = -1.0;
            continue;
        }

        // Strict 1-hand vs 2-hand class separation
        if (hasTwoHands && !isWord2H) {
            finalScores[c] = -1.0;
            continue;
        } else if (!hasTwoHands && isWord2H) {
            if (wordName === 'Baik' && isThumbsUpPose && avgWristY >= 0.42) {
                // Allow single-hand thumbs-up variant for 'Baik'
            } else {
                finalScores[c] = -1.0;
                continue;
            }
        }
    }

    // Pillar 3A: Two-hand sign disambiguation (Apa, Apa Kabar, Bagaimana, Baik, Terima Kasih)
    if (hasTwoHands) {
        const idxApa = ALL_WORDS.indexOf('Apa');
        const idxApaKabar = ALL_WORDS.indexOf('Apa Kabar');
        const idxBagaimana = ALL_WORDS.indexOf('Bagaimana');
        const idxBaik = ALL_WORDS.indexOf('Baik');
        const idxTerimaKasih = ALL_WORDS.indexOf('Terima Kasih');
        const idxSenang = ALL_WORDS.indexOf('Senang');

        const awal_w2_dx = Math.abs(mAwal[63]);
        const tengah_w2_dx = Math.abs(mTengah[63]);
        const akhir_w2_dx = Math.abs(mAkhir[63]);

        let poseChangeSM = 0, poseChangeME = 0, poseChangeSE = 0;
        let endH2Norm = 0;
        for (let i = 3; i < 63; i++) {
            const d1 = mTengah[i] - mAwal[i];
            const d2 = mAkhir[i] - mTengah[i];
            const d3 = mAkhir[i] - mAwal[i];
            poseChangeSM += d1 * d1;
            poseChangeME += d2 * d2;
            poseChangeSE += d3 * d3;
        }
        for (let i = 63; i < 126; i++) {
            endH2Norm += mAkhir[i] * mAkhir[i];
        }
        poseChangeSM = Math.sqrt(poseChangeSM);
        poseChangeME = Math.sqrt(poseChangeME);
        poseChangeSE = Math.sqrt(poseChangeSE);
        endH2Norm = Math.sqrt(endH2Norm);

        // 'Terima Kasih': hands start together then open horizontally forward/outward
        const isTerimaKasih2H =
            !isThumbsUpPose && (
                isHorizontalFingersTK ||
                (earlyTwoHandRatio < 0.62 && lateTwoHandRatio >= 0.55 && akhir_w2_dx >= 0.95 && akhir_w2_dx <= 2.45) ||
                (minW2Dx < 1.75 && (akhir_w2_dx - minW2Dx) >= 0.18 && lateTwoHandRatio >= 0.60 && xReversals === 0)
            );

        // 'Apa Kabar': two-hand 'Apa' transitioning to raised single hand near head
        const isApaKabarCompound =
            !isThumbsUpPose &&
            !isTerimaKasih2H &&
            earlyTwoHandRatio >= 0.15 && (
                ((lateTwoHandRatio < 0.60 || endH2Norm < 1.15) && minLateWristY < 0.57 && endWristY <= earlyAvgWristY + 0.02) ||
                (Math.abs(mAkhir[64]) >= 1.25 && minWristY < 0.46)
            );

        // 'Bagaimana' vs 'Apa': higher vertical/orientation oscillation
        const isBagaimanaScramble =
            !isApaKabarCompound &&
            !isThumbsUpPose &&
            !isTerimaKasih2H && (
                w2DySpan >= 0.42 ||
                (yReversals >= 1 && poseFrameJitter >= 0.23) ||
                (xReversals >= 1 && palmFlipSpan >= 0.30 && poseChangeSM > 0.85 && poseChangeME > 0.65) ||
                (awal_w2_dx < 1.85 && (maxW2Dx - awal_w2_dx) >= 0.42 && poseChangeME > 0.55)
            );

        const sharedOpen2H = Math.max(
            idxApa >= 0 && finalScores[idxApa] >= 0 ? finalScores[idxApa] : 0,
            idxBagaimana >= 0 && finalScores[idxBagaimana] >= 0 ? finalScores[idxBagaimana] : 0,
            0.74
        );

        if (isThumbsUpPose && idxBaik >= 0 && finalScores[idxBaik] >= 0) {
            finalScores[idxBaik] = Math.max(finalScores[idxBaik], 0.85) + 0.50;
            if (idxApa >= 0 && finalScores[idxApa] >= 0) finalScores[idxApa] *= 0.20;
            if (idxBagaimana >= 0 && finalScores[idxBagaimana] >= 0) finalScores[idxBagaimana] *= 0.15;
            if (idxApaKabar >= 0 && finalScores[idxApaKabar] >= 0) finalScores[idxApaKabar] *= 0.20;
        } else if (isTerimaKasih2H && idxTerimaKasih >= 0 && finalScores[idxTerimaKasih] >= 0) {
            finalScores[idxTerimaKasih] = Math.max(finalScores[idxTerimaKasih], 0.85) + 0.52;
            if (idxApa >= 0 && finalScores[idxApa] >= 0) finalScores[idxApa] *= 0.20;
            if (idxBagaimana >= 0 && finalScores[idxBagaimana] >= 0) finalScores[idxBagaimana] *= 0.20;
            if (idxApaKabar >= 0 && finalScores[idxApaKabar] >= 0) finalScores[idxApaKabar] *= 0.20;
        } else if (isApaKabarCompound && idxApaKabar >= 0 && finalScores[idxApaKabar] >= 0) {
            finalScores[idxApaKabar] = Math.max(finalScores[idxApaKabar], 0.84) + 0.52;
            if (idxApa >= 0 && finalScores[idxApa] >= 0) finalScores[idxApa] *= 0.22;
            if (idxBagaimana >= 0 && finalScores[idxBagaimana] >= 0) finalScores[idxBagaimana] *= 0.15;
        } else if (isBagaimanaScramble && idxBagaimana >= 0 && finalScores[idxBagaimana] >= 0) {
            finalScores[idxBagaimana] = sharedOpen2H + 0.48;
            if (idxApa >= 0 && finalScores[idxApa] >= 0) finalScores[idxApa] *= 0.28;
            if (idxApaKabar >= 0 && finalScores[idxApaKabar] >= 0) finalScores[idxApaKabar] *= 0.20;
        } else if (idxApa >= 0 && finalScores[idxApa] >= 0) {
            if (state.activeWordScope === 'PKG_1' || (finalScores[idxApa] >= (idxSenang >= 0 ? finalScores[idxSenang] - 0.15 : 0))) {
                finalScores[idxApa] = sharedOpen2H + 0.50;
                if (idxApaKabar >= 0 && finalScores[idxApaKabar] >= 0) finalScores[idxApaKabar] *= 0.18;
                if (idxBagaimana >= 0 && finalScores[idxBagaimana] >= 0) finalScores[idxBagaimana] *= 0.20;
            }
        }
    } else {
        // Pillar 3B: One-hand sign disambiguation (Halo, Saya, Kamu, Dimana, Kemana, Baik)
        const idxHalo = ALL_WORDS.indexOf('Halo');
        const idxSaya = ALL_WORDS.indexOf('Saya');
        const idxKamu = ALL_WORDS.indexOf('Kamu');
        const idxDimana = ALL_WORDS.indexOf('Dimana');
        const idxKemana = ALL_WORDS.indexOf('Kemana');
        const idxBaik = ALL_WORDS.indexOf('Baik');
        const idxDia = ALL_WORDS.indexOf('Dia');
        const idxSiapa = ALL_WORDS.indexOf('Siapa');

        // Single index-finger pointing posture ('Kamu', 'Dimana', 'Dia')
        const isIndexOnlyPointing =
            r8_3d >= 0.55 &&
            r12_3d < r8_3d * 0.72 &&
            r16_3d < r8_3d * 0.68 &&
            dy_mcp8 < -0.08 &&
            (tip12_y - tip8_y) > 0.18;

        // Open-palm posture ('Halo', 'Saya', 'Kemana')
        const isOpenPalm1H =
            !isIndexOnlyPointing &&
            !isThumbsUpPose && (
                r12_3d >= r8_3d * 0.72 ||
                (dy_mcp12 < -0.08 && dy_mcp16 < -0.08)
            );

        if (isThumbsUpPose) {
            if (minWristY < 0.48 && idxSiapa >= 0 && finalScores[idxSiapa] >= 0) {
                finalScores[idxSiapa] = Math.max(finalScores[idxSiapa], 0.82) + 0.45;
            } else if (idxBaik >= 0 && finalScores[idxBaik] >= 0) {
                finalScores[idxBaik] = Math.max(finalScores[idxBaik], 0.85) + 0.50;
            }
        } else if (isIndexOnlyPointing) {
            // Distinguish 'Dimana' (side-to-side index wagging) from 'Kamu' (steady forward point)
            const isWaggingDimana =
                tip8_y < -0.50 && (
                    (tip8Reversals >= 1 && tip8XSpan >= 0.042) ||
                    (xReversals >= 1 && xSpan >= 0.040) ||
                    (tip8XPath >= 0.105 && tip8XPath > yPath * 1.25)
                );

            if (isWaggingDimana) {
                if (idxDimana >= 0 && finalScores[idxDimana] >= 0) finalScores[idxDimana] = Math.max(finalScores[idxDimana], 0.80) + 0.48;
                if (idxKamu >= 0 && finalScores[idxKamu] >= 0) finalScores[idxKamu] *= 0.20;
                if (idxDia >= 0 && finalScores[idxDia] >= 0) finalScores[idxDia] *= 0.25;
            } else if (Math.abs(endWristX - 0.5) < 0.22 || mAkhir[8 * 3 + 1] > -0.72 || tip8_z < -0.16) {
                // Steady forward pointing -> 'Kamu'
                if (idxKamu >= 0 && finalScores[idxKamu] >= 0) finalScores[idxKamu] = Math.max(finalScores[idxKamu], 0.80) + 0.48;
                if (idxDimana >= 0 && finalScores[idxDimana] >= 0) finalScores[idxDimana] *= 0.20;
            } else {
                if (idxDia >= 0 && finalScores[idxDia] >= 0) finalScores[idxDia] += 0.38;
                if (idxKamu >= 0 && finalScores[idxKamu] >= 0) finalScores[idxKamu] += 0.28;
            }
        } else if (isOpenPalm1H) {
            // Distinguish 'Saya' (chest center, steady), 'Halo' (high/waving), and 'Kemana' (chest sweep)
            const baseHalo = idxHalo >= 0 && finalScores[idxHalo] >= 0 ? finalScores[idxHalo] : 0;
            const baseSaya = idxSaya >= 0 && finalScores[idxSaya] >= 0 ? finalScores[idxSaya] : 0;
            const baseKemana = idxKemana >= 0 && finalScores[idxKemana] >= 0 ? finalScores[idxKemana] : 0;
            const sharedOpen1H = Math.max(baseHalo, baseSaya, baseKemana, 0.76);

            const isChestCenterSaya =
                endWristY >= 0.47 &&
                Math.abs(endWristX - 0.5) <= 0.21 &&
                tip8Reversals === 0 &&
                xReversals === 0 &&
                xSpan < 0.068 &&
                !(tip4_y < -0.45 && tip4_y <= tip8_y + 0.05 && Math.abs(endWristX - startWristX) >= 0.048);

            const isHighOrWavingHalo =
                !isChestCenterSaya &&
                tip8_y < -0.50 &&
                tip12_y < -0.55 &&
                dy_mcp12 < -0.22 && (
                    minWristY < 0.47 ||
                    Math.abs(endWristX - 0.5) > 0.18 ||
                    tip8Reversals >= 1 ||
                    xReversals >= 1
                ) &&
                !(tip4_y < -0.45 && tip4_y <= tip8_y + 0.08 && avgWristY >= 0.50);

            if (isChestCenterSaya && idxSaya >= 0 && finalScores[idxSaya] >= 0) {
                finalScores[idxSaya] = sharedOpen1H + 0.50;
                if (idxHalo >= 0 && finalScores[idxHalo] >= 0) finalScores[idxHalo] *= 0.15;
                if (idxKemana >= 0 && finalScores[idxKemana] >= 0) finalScores[idxKemana] *= 0.20;
                if (idxDimana >= 0 && finalScores[idxDimana] >= 0) finalScores[idxDimana] *= 0.18;
            } else if (isHighOrWavingHalo && idxHalo >= 0 && finalScores[idxHalo] >= 0) {
                finalScores[idxHalo] = sharedOpen1H + 0.48;
                if (idxSaya >= 0 && finalScores[idxSaya] >= 0) finalScores[idxSaya] *= 0.20;
                if (idxKemana >= 0 && finalScores[idxKemana] >= 0) finalScores[idxKemana] *= 0.22;
                if (idxDimana >= 0 && finalScores[idxDimana] >= 0) finalScores[idxDimana] *= 0.18;
            } else if (idxKemana >= 0 && finalScores[idxKemana] >= 0) {
                finalScores[idxKemana] = sharedOpen1H + 0.48;
                if (idxSaya >= 0 && finalScores[idxSaya] >= 0) finalScores[idxSaya] *= 0.22;
                if (idxHalo >= 0 && finalScores[idxHalo] >= 0) finalScores[idxHalo] *= 0.22;
                if (idxDimana >= 0 && finalScores[idxDimana] >= 0) finalScores[idxDimana] *= 0.18;
            }
        }
    }

    let bestIdx = 0;
    let bestScore = -Infinity;
    for (let c = 0; c < 40; c++) {
        if (finalScores[c] > bestScore) {
            bestScore = finalScores[c];
            bestIdx = c;
        }
    }

    return {
        word: ALL_WORDS[bestIdx],
        confidence: Math.min(0.99, Math.max(0.15, bestScore))
    };
}

export function computeHandMotionVelocity(currentHands, prevHands) {
    if (!currentHands || currentHands.length === 0 || !prevHands || prevHands.length === 0) {
        return 0;
    }
    const currSorted = [...currentHands].sort((a, b) => a[0].x - b[0].x);
    const prevSorted = [...prevHands].sort((a, b) => a[0].x - b[0].x);
    const count = Math.min(currSorted.length, prevSorted.length, 2);

    let totalVel = 0;
    const keyPts = [0, 4, 8, 12, 16, 20];
    for (let h = 0; h < count; h++) {
        const cH = currSorted[h];
        const pH = prevSorted[h];
        let handMove = 0;
        for (const idx of keyPts) {
            handMove += Math.hypot(cH[idx].x - pH[idx].x, cH[idx].y - pH[idx].y);
        }
        totalVel = Math.max(totalVel, handMove / keyPts.length);
    }
    return totalVel;
}

export function evaluateCompleteMotionSequenceCached(frames) {
    const res = evaluateCompleteMotionGesture(frames);
    state.recentWordPredictions.push(res.word);
    if (state.recentWordPredictions.length > 5) state.recentWordPredictions.shift();
    const counts = {};
    let majWord = res.word;
    let maxC = 0;
    for (const w of state.recentWordPredictions) {
        counts[w] = (counts[w] || 0) + 1;
        if (counts[w] > maxC) {
            maxC = counts[w];
            majWord = w;
        }
    }
    return { word: majWord, confidence: res.confidence };
}
